"""Chronological splits & fixed local day-ahead dispatch schedules (Leakage-Free).

Supports two cleanly isolated evaluation structures:
1. Primary Hourly Day-Ahead Dispatch Schedule (`DayAheadDispatchSchedule`):
   - Fixed local wall-clock dispatch time (e.g., 10:00 AM EST/CST on day D-1),
     forecasting all 24 hours (00:00–23:00 local time) of next local calendar day D.
   - Explicitly separates `dispatch_idx` from `load_avail_idx` to respect EIA-930's
     ~1-hour publication delay (with a configurable 2-hour operational buffer).
   - Skips 23h/25h DST transition days cleanly and records exact skipped dates.
   - Supports strict 4-way chronological partitioning:
     `train` -> `val_tune` (hyperparams) -> `val_cal` (Conformal/Newsvendor) -> `test` (2025).
2. Secondary Rolling-Origin CV (`RollingOriginFold`):
   - Multi-fold expanding (large-sample) and sliding (small-sample) splits with
     strict non-overlapping target boundaries (`get_strict_partition_origins`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DayAheadDispatchSchedule:
    """Aligned local day-ahead forecast origins respecting EIA-930 publication lag."""

    target_dates: tuple[str, ...]
    dispatch_indices: np.ndarray        # Row index of D-1 at local_dispatch_hour
    load_avail_indices: np.ndarray      # Latest hourly load row available before dispatch
    target_indices_2d: np.ndarray       # Shape (n_days, 24): indices of day D hours 00..23
    local_dispatch_hour: int
    load_pub_buffer_hours: int
    skipped_dst_or_partial_dates: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.target_dates)


def build_day_ahead_dispatch_schedule(
    df: pd.DataFrame,
    local_dispatch_hour: int = 10,
    load_pub_buffer_hours: int = 2,
    min_history_hours: int = 360,
) -> DayAheadDispatchSchedule:
    """Build fixed-local-time day-ahead dispatch schedule over complete 24-hour local days.

    At `local_dispatch_hour` (e.g., 10:00 local time on day D-1):
      - Row `t` represents energy interval [t, t+1h) and publishes ~1h after hour-end.
      - With `load_pub_buffer_hours = 2`, row `t` is safely available at `t + 1 + 2 = t + 3`.
      - Thus `load_avail_idx = dispatch_idx - (load_pub_buffer_hours + 1)` (07:00 local time).
    """
    utc_dt = pd.to_datetime(df["utc_timestamp"], utc=True)
    if not utc_dt.is_monotonic_increasing or utc_dt.duplicated().any():
        raise ValueError("Hourly dataframe must be strictly monotonic in utc_timestamp.")

    # Map (local_date, local_hour) -> row index for fast O(1) dispatch lookup
    dates_arr = df["local_date"].astype(str).to_numpy()
    hours_arr = df["local_hour"].to_numpy(dtype=int)

    date_to_rows: dict[str, list[int]] = {}
    dispatch_lookup: dict[tuple[str, int], int] = {}
    for idx, (d_str, hr) in enumerate(zip(dates_arr, hours_arr)):
        date_to_rows.setdefault(d_str, []).append(idx)
        # On fall-back DST day an hour appears twice; keep first occurrence for dispatch
        dispatch_lookup.setdefault((d_str, int(hr)), idx)

    unique_dates = sorted(date_to_rows.keys())
    target_dates: list[str] = []
    dispatch_indices: list[int] = []
    load_avail_indices: list[int] = []
    target_rows_2d: list[list[int]] = []
    skipped_dates: list[str] = []

    pub_offset = int(load_pub_buffer_hours) + 1  # +1 because row t covers [t, t+1h)

    for d_str in unique_dates:
        rows = date_to_rows[d_str]
        # Require exact 24 consecutive local hours 0..23 (skips 23h/25h DST transition days & partial edges)
        if len(rows) != 24 or list(hours_arr[rows]) != list(range(24)):
            skipped_dates.append(d_str)
            continue

        prev_day_str = (pd.Timestamp(d_str) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        disp_idx = dispatch_lookup.get((prev_day_str, int(local_dispatch_hour)))
        if disp_idx is None:
            skipped_dates.append(d_str)
            continue

        avail_idx = disp_idx - pub_offset
        if avail_idx < min_history_hours:
            continue

        # Hard temporal invariant: latest available load < dispatch time < first target hour
        assert avail_idx < disp_idx < rows[0], (
            f"Temporal invariant violated on {d_str}: avail={avail_idx}, disp={disp_idx}, target0={rows[0]}"
        )
        target_dates.append(d_str)
        dispatch_indices.append(disp_idx)
        load_avail_indices.append(avail_idx)
        target_rows_2d.append(rows)

    return DayAheadDispatchSchedule(
        target_dates=tuple(target_dates),
        dispatch_indices=np.asarray(dispatch_indices, dtype=int),
        load_avail_indices=np.asarray(load_avail_indices, dtype=int),
        target_indices_2d=np.asarray(target_rows_2d, dtype=int),
        local_dispatch_hour=int(local_dispatch_hour),
        load_pub_buffer_hours=int(load_pub_buffer_hours),
        skipped_dst_or_partial_dates=tuple(skipped_dates),
    )


def slice_schedule_by_date(
    schedule: DayAheadDispatchSchedule,
    start_date: str,
    end_date: str,
) -> DayAheadDispatchSchedule:
    """Slice a DayAheadDispatchSchedule inclusively to target_dates in [start_date, end_date]."""
    mask = np.array([(start_date <= d <= end_date) for d in schedule.target_dates], dtype=bool)
    if not np.any(mask):
        raise ValueError(f"No dispatch days found in [{start_date}, {end_date}].")
    return DayAheadDispatchSchedule(
        target_dates=tuple(d for d, keep in zip(schedule.target_dates, mask) if keep),
        dispatch_indices=schedule.dispatch_indices[mask],
        load_avail_indices=schedule.load_avail_indices[mask],
        target_indices_2d=schedule.target_indices_2d[mask],
        local_dispatch_hour=schedule.local_dispatch_hour,
        load_pub_buffer_hours=schedule.load_pub_buffer_hours,
        skipped_dst_or_partial_dates=schedule.skipped_dst_or_partial_dates,
    )


def filter_schedule_by_complete_columns(
    df: pd.DataFrame,
    schedule: DayAheadDispatchSchedule,
    required_cols: tuple[str, ...],
) -> DayAheadDispatchSchedule:
    """Retain ONLY dispatch days whose 24 target hours are 100% finite across `required_cols`.

    Guarantees apples-to-apples comparisons across all information tiers on identical
    common-availability days without forward-filling missing NWP archive runs.
    """
    n_days = len(schedule)
    keep = np.ones(n_days, dtype=bool)
    for col in required_cols:
        arr = df[col].to_numpy(dtype=float)[schedule.target_indices_2d]
        keep &= np.all(np.isfinite(arr), axis=1)
    if not np.any(keep):
        raise ValueError(f"No complete days remain after filtering on {required_cols}.")
    return DayAheadDispatchSchedule(
        target_dates=tuple(d for d, k in zip(schedule.target_dates, keep) if k),
        dispatch_indices=schedule.dispatch_indices[keep],
        load_avail_indices=schedule.load_avail_indices[keep],
        target_indices_2d=schedule.target_indices_2d[keep],
        local_dispatch_hour=schedule.local_dispatch_hour,
        load_pub_buffer_hours=schedule.load_pub_buffer_hours,
        skipped_dst_or_partial_dates=schedule.skipped_dst_or_partial_dates,
    )


def assert_disjoint_schedules(
    *schedules: DayAheadDispatchSchedule,
    require_targets_before_next_avail: bool = True,
) -> None:
    """Verify strict chronological ordering & zero target/dispatch seam overlap across schedules.

    When `require_targets_before_next_avail=True` (default), enforces the strict
    operational boundary `prev.target_max <= next.load_avail_min < next.dispatch_min`,
    preventing a training split's late-day target hours from overlapping the first
    dispatch cutoff of the subsequent tuning/evaluation split!
    """
    for prev_s, next_s in zip(schedules[:-1], schedules[1:]):
        assert prev_s.target_indices_2d.max() < next_s.target_indices_2d.min(), (
            f"Schedule target overlap: prev max {prev_s.target_indices_2d.max()} "
            f">= next min {next_s.target_indices_2d.min()}"
        )
        if require_targets_before_next_avail:
            assert prev_s.target_indices_2d.max() <= next_s.load_avail_indices.min(), (
                f"Dispatch seam overlap: prev target max ({prev_s.target_indices_2d.max()}) "
                f"> next load_avail min ({next_s.load_avail_indices.min()}). "
                "End the preceding schedule at least 1 day earlier."
            )
        assert set(prev_s.target_dates).isdisjoint(set(next_s.target_dates)), (
            "Overlapping target dates between consecutive partitions!"
        )


@dataclass(frozen=True)
class UnifiedGridSplits:
    """Single source of truth for development (2022–2024) and final (2025) schedules."""

    sub_train: DayAheadDispatchSchedule
    sub_tune: DayAheadDispatchSchedule
    dev_train: DayAheadDispatchSchedule
    dev_eval: DayAheadDispatchSchedule
    cal_eval_2024: DayAheadDispatchSchedule
    final_train_pre2025: DayAheadDispatchSchedule
    final_test_2025: DayAheadDispatchSchedule


def build_unified_grid_splits(
    df: pd.DataFrame,
    cfg: dict[str, object],
) -> UnifiedGridSplits:
    """Construct verified, config-driven development & final schedules for a grid."""
    disp_cfg: dict[str, object] = cfg["dispatch"]  # type: ignore[assignment]
    sched_all = build_day_ahead_dispatch_schedule(
        df,
        local_dispatch_hour=int(disp_cfg["local_dispatch_hour"]),  # type: ignore[arg-type]
        load_pub_buffer_hours=int(disp_cfg["load_publication_buffer_hours"]),  # type: ignore[arg-type]
        min_history_hours=360,
    )
    req_cols = tuple(disp_cfg["common_gfs_required_cols"])  # type: ignore[arg-type]
    sched = filter_schedule_by_complete_columns(df, sched_all, req_cols)

    dev = disp_cfg["development_splits"]  # type: ignore[index]
    fin = disp_cfg["final_verification_splits"]  # type: ignore[index]

    sub_train = slice_schedule_by_date(sched, dev["sub_train_start"], dev["sub_train_end"])  # type: ignore[index]
    sub_tune = slice_schedule_by_date(sched, dev["sub_tune_start"], dev["sub_tune_end"])  # type: ignore[index]
    dev_train = slice_schedule_by_date(sched, dev["dev_train_start"], dev["dev_train_end"])  # type: ignore[index]
    dev_eval = slice_schedule_by_date(sched, dev["dev_eval_start"], dev["dev_eval_end"])  # type: ignore[index]

    cal_eval = slice_schedule_by_date(sched, fin["cal_eval_start"], fin["cal_eval_end"])  # type: ignore[index]
    final_train = slice_schedule_by_date(sched, fin["final_train_start"], fin["final_train_end"])  # type: ignore[index]
    final_test = slice_schedule_by_date(sched, fin["final_test_start"], fin["final_test_end"])  # type: ignore[index]

    assert_disjoint_schedules(sub_train, sub_tune, require_targets_before_next_avail=True)
    assert_disjoint_schedules(dev_train, dev_eval, require_targets_before_next_avail=True)
    assert_disjoint_schedules(dev_train, cal_eval, final_test, require_targets_before_next_avail=True)
    assert_disjoint_schedules(final_train, final_test, require_targets_before_next_avail=True)

    return UnifiedGridSplits(
        sub_train=sub_train,
        sub_tune=sub_tune,
        dev_train=dev_train,
        dev_eval=dev_eval,
        cal_eval_2024=cal_eval,
        final_train_pre2025=final_train,
        final_test_2025=final_test,
    )


@dataclass(frozen=True)
class RollingOriginFold:
    """Immutable specification of a single chronological train/val/test fold."""

    fold_id: int
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int
    origin_timestamp: str
    test_start_timestamp: str
    test_end_timestamp: str
    window_mode: Literal["expanding", "sliding"]

    def __post_init__(self) -> None:
        if not (0 <= self.train_start < self.train_end):
            raise ValueError(f"Invalid train bounds: [{self.train_start}, {self.train_end})")
        if not (self.train_end <= self.val_start < self.val_end):
            raise ValueError(
                f"Chronological violation between train_end={self.train_end} "
                f"and val=[{self.val_start}, {self.val_end})"
            )
        if not (self.val_end <= self.test_start < self.test_end):
            raise ValueError(
                f"Chronological violation between val_end={self.val_end} "
                f"and test=[{self.test_start}, {self.test_end})"
            )

    @property
    def train_slice(self) -> slice:
        return slice(self.train_start, self.train_end)

    @property
    def val_slice(self) -> slice:
        return slice(self.val_start, self.val_end)

    @property
    def test_slice(self) -> slice:
        return slice(self.test_start, self.test_end)

    @property
    def train_val_slice(self) -> slice:
        return slice(self.train_start, self.val_end)


def generate_rolling_origin_folds(
    df: pd.DataFrame,
    time_col: str,
    train_len: int,
    val_len: int,
    test_len: int,
    n_folds: int = 4,
    window_mode: Literal["expanding", "sliding"] = "expanding",
    test_anchor_starts: list[int] | None = None,
    embargo: int = 0,
) -> list[RollingOriginFold]:
    """Generate chronologically valid Rolling-Origin CV folds."""
    if embargo < 0:
        raise ValueError("embargo must be >= 0")

    n = len(df)
    ts = df[time_col].astype(str).to_numpy()
    parsed = pd.to_datetime(df[time_col], utc=False)
    if not parsed.is_monotonic_increasing or parsed.duplicated().any():
        raise ValueError(f"Input time column '{time_col}' must be strictly monotonic without duplicates.")

    if test_anchor_starts is None:
        earliest_test_start = train_len + val_len + 2 * embargo
        latest_test_start = n - test_len
        if earliest_test_start > latest_test_start:
            raise ValueError(
                f"Insufficient history (n={n}) for train_len={train_len}, "
                f"val_len={val_len}, test_len={test_len}, embargo={embargo}."
            )
        if n_folds == 1:
            anchors = [latest_test_start]
        else:
            anchors = np.linspace(earliest_test_start, latest_test_start, n_folds).round().astype(int).tolist()
    else:
        anchors = list(test_anchor_starts)

    folds: list[RollingOriginFold] = []
    for fold_id, test_start in enumerate(anchors):
        test_end = test_start + test_len
        if test_end > n:
            raise ValueError(f"Fold {fold_id}: test_end={test_end} exceeds dataset length n={n}.")

        val_end = test_start - embargo
        val_start = val_end - val_len
        train_end = val_start - embargo

        if window_mode == "expanding":
            train_start = 0
            if (train_end - train_start) < train_len:
                raise ValueError(
                    f"Fold {fold_id}: available expanding train size {train_end} < train_len={train_len}."
                )
        elif window_mode == "sliding":
            train_start = train_end - train_len
            if train_start < 0:
                raise ValueError(
                    f"Fold {fold_id}: sliding train_start={train_start} < 0 (train_len={train_len})."
                )
        else:
            raise ValueError(f"Unsupported window_mode: {window_mode}")

        folds.append(
            RollingOriginFold(
                fold_id=fold_id,
                train_start=int(train_start),
                train_end=int(train_end),
                val_start=int(val_start),
                val_end=int(val_end),
                test_start=int(test_start),
                test_end=int(test_end),
                origin_timestamp=str(ts[val_end - 1]),
                test_start_timestamp=str(ts[test_start]),
                test_end_timestamp=str(ts[test_end - 1]),
                window_mode=window_mode,
            )
        )
    return folds


def get_seasonal_test_anchors(
    df: pd.DataFrame,
    time_col: str,
    target_year: int = 2025,
    anchor_months: tuple[int, ...] = (1, 4, 7, 10),
    day_of_month: int = 15,
) -> list[int]:
    """Find exact integer row indices for 4 seasonal test origins."""
    dt = pd.to_datetime(df[time_col])
    anchors: list[int] = []
    for month in anchor_months:
        target = pd.Timestamp(year=target_year, month=month, day=day_of_month, tz=dt.dt.tz)
        matches = np.where(dt >= target)[0]
        if len(matches) == 0:
            raise ValueError(f"Could not locate anchor date {target} in '{time_col}'.")
        anchors.append(int(matches[0]))
    return anchors


def get_strict_partition_origins(
    partition_start: int,
    partition_end: int,
    max_lag: int,
    horizon_step: int,
    min_history_index: int = 0,
) -> np.ndarray:
    """Return forecast origins whose lags stay >= min_history_index AND targets stay < partition_end."""
    if horizon_step < 1:
        raise ValueError("horizon_step must be >= 1")
    first_origin = max(int(partition_start), int(min_history_index) + int(max_lag))
    last_origin_exclusive = int(partition_end) - int(horizon_step)
    if first_origin >= last_origin_exclusive:
        raise ValueError(
            f"No valid strict origins in [{partition_start}, {partition_end}) "
            f"for max_lag={max_lag}, horizon_step={horizon_step}."
        )
    origins = np.arange(first_origin, last_origin_exclusive, dtype=int)
    assert np.all(origins - max_lag >= min_history_index)
    assert np.all(origins + horizon_step < partition_end)
    return origins


def assert_fold_integrity(df: pd.DataFrame, fold: RollingOriginFold, time_col: str) -> None:
    """Explicit runtime assertion verifying strict temporal isolation of a fold."""
    ts = pd.to_datetime(df[time_col])
    train_ts = ts.iloc[fold.train_slice]
    val_ts = ts.iloc[fold.val_slice]
    test_ts = ts.iloc[fold.test_slice]

    assert train_ts.max() < val_ts.min(), (
        f"Leakage detected: train max ({train_ts.max()}) >= val min ({val_ts.min()})"
    )
    assert val_ts.max() < test_ts.min(), (
        f"Leakage detected: val max ({val_ts.max()}) >= test min ({test_ts.min()})"
    )
    assert set(train_ts).isdisjoint(set(val_ts)), "Train and validation timestamps overlap!"
    assert set(train_ts).isdisjoint(set(test_ts)), "Train and test timestamps overlap!"
    assert set(val_ts).isdisjoint(set(test_ts)), "Validation and test timestamps overlap!"
