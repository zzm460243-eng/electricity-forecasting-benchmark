"""Simplified, strictly causal Similar-Day Forecaster (ISO-NE SOP-inspired operational baseline).

Explicit Epistemic & Scope Statement:
  This module implements a *simplified, fully automated replication* of ISO New England's public
  Similar-Day Forecasting logic (SOP OUTSCH.0040.0010, p. 6). Unlike human system operators—who can
  inspect precipitation, cloud cover, multi-station weather, behind-the-meter solar telemetry, and
  manually override analogous days—this reproducible open-data baseline relies strictly on:
    1. Causal 24-hour archived GFS temperature profile (`fcst_temp_d1_c` for local 00:00..05:00,
       `fcst_temp_d2_c` for local 06:00..23:00; explicitly omitting GFS RH/radiation because
       2022–2023 local GFS RH/radiation fields are 100% missing in Open-Meteo archive);
    2. Deterministic U.S. local calendar day-type (`WEEKDAY`, `SATURDAY`, `SUNDAY`, `HOLIDAY`);
    3. Circular seasonal proximity (day-of-year distance).

Pre-Specified Matching, Weighting & Fallback Rules (ZERO 2024 tuning):
  - Candidate Pool: Expanding causal library of Known Complete Days `d` (`24/24` finite `load_mw`
    and `24/24` finite causal GFS forecast temperatures) strictly satisfying `d <= D - 2` AND
    `max(target_utc_{d,0..23}) <= avail_utc_D` (`dispatch_utc_D - (load_pub_buffer_hours + 1)h`).
  - Distance Metric (pre-specified, in °C-equivalent units):
      dist(D, d) = 0.70 * RMSE(T_D - T_d)
                 + 0.15 * |max(T_D) - max(T_d)|
                 + 0.15 * |min(T_D) - min(T_d)|
                 + 0.02 * circular_doy_diff(D, d)
  - Weights over Top-K (default K = 5, matching ISO-NE SOP max 5 similar days):
      w_i = 1 / (dist_i + 0.5), normalized to sum to 1.
  - Strict Fallback Hierarchy when candidate count < K:
      Tier 1: Exact day-type match (`WEEKDAY`, `SATURDAY`, `SUNDAY`, `HOLIDAY`) within
              `circular_doy_diff <= 45` days.
      Tier 2: Exact day-type match across ALL causal history (no seasonal window limit).
      Tier 3: Pooled day-type fallback (`HOLIDAY -> HOLIDAY + SUNDAY`;
              `SATURDAY/SUNDAY -> SATURDAY + SUNDAY`; `WEEKDAY -> all days`).
      Tier 4: All causal Known Complete Days `<= D - 2` (safety net for very early origins).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.splits.rolling_origin import DayAheadDispatchSchedule


@dataclass(frozen=True)
class _CompleteDayRecord:
    local_date: str
    date_dt: np.datetime64
    max_target_utc: np.datetime64
    day_type: str  # "WEEKDAY", "SATURDAY", "SUNDAY", "HOLIDAY"
    doy: int
    load_24: np.ndarray  # shape (24,)
    temp_24: np.ndarray  # shape (24,)
    temp_max: float
    temp_min: float


def _day_type_label(dow: int, is_holiday: int) -> str:
    if int(is_holiday) == 1:
        return "HOLIDAY"
    if int(dow) == 5:
        return "SATURDAY"
    if int(dow) == 6:
        return "SUNDAY"
    return "WEEKDAY"


def _circular_doy_diff(doy_a: int, doy_b: np.ndarray) -> np.ndarray:
    raw = np.abs(doy_b.astype(float) - float(doy_a))
    return np.minimum(raw, 365.25 - raw)


def _extract_causal_gfs_temp_24(
    df: pd.DataFrame,
    dispatch_idx: int,
    target_indices_24: np.ndarray,
    nwp_delivery_lag_hours: int = 5,
) -> np.ndarray:
    """Extract strictly dispatch-aligned 24h GFS forecast temperature (d1 for lead<=19h, d2 for lead>19h)."""
    max_d1_lead = 24 - int(nwp_delivery_lag_hours)
    lead_h = target_indices_24 - int(dispatch_idx)
    use_d1 = lead_h <= max_d1_lead
    t_d1 = df["fcst_temp_d1_c"].to_numpy(dtype=float)[target_indices_24]
    t_d2 = df["fcst_temp_d2_c"].to_numpy(dtype=float)[target_indices_24]
    return np.where(use_d1, t_d1, t_d2)


class CausalSimilarDayForecaster:
    """Strictly causal, automated simplified replication of ISO-NE Similar-Day Forecasting."""

    def __init__(
        self,
        k_neighbors: int = 5,
        seasonal_window_days: int = 45,
        w_hourly_rmse: float = 0.70,
        w_daily_max: float = 0.15,
        w_daily_min: float = 0.15,
        w_doy_per_day: float = 0.02,
        weight_eps_c: float = 0.50,
        load_pub_buffer_hours: int = 2,
        nwp_delivery_lag_hours: int = 5,
        use_expanding_library: bool = True,
    ) -> None:
        self.k_neighbors = int(k_neighbors)
        self.seasonal_window_days = int(seasonal_window_days)
        self.w_hourly_rmse = float(w_hourly_rmse)
        self.w_daily_max = float(w_daily_max)
        self.w_daily_min = float(w_daily_min)
        self.w_doy_per_day = float(w_doy_per_day)
        self.weight_eps_c = float(weight_eps_c)
        self.load_pub_buffer_hours = int(load_pub_buffer_hours)
        self.nwp_delivery_lag_hours = int(nwp_delivery_lag_hours)
        self.use_expanding_library = bool(use_expanding_library)

        self.library_: list[_CompleteDayRecord] = []
        self.last_diagnostics_: list[dict[str, Any]] = []

    def _build_records_from_schedule(
        self,
        df: pd.DataFrame,
        schedule: DayAheadDispatchSchedule,
    ) -> list[_CompleteDayRecord]:
        utc_arr = pd.to_datetime(df["utc_timestamp"], utc=True).to_numpy(dtype="datetime64[ns]")
        load_arr = df["load_mw"].to_numpy(dtype=float)
        dow_arr = df["local_dayofweek"].to_numpy(dtype=int)
        hol_arr = df["is_holiday"].to_numpy(dtype=int)
        doy_arr = df["local_dayofyear"].to_numpy(dtype=int)

        recs: list[_CompleteDayRecord] = []
        for i in range(len(schedule)):
            t_idx = schedule.target_indices_2d[i]
            disp_idx = int(schedule.dispatch_indices[i])
            y_24 = load_arr[t_idx]
            temp_24 = _extract_causal_gfs_temp_24(
                df, disp_idx, t_idx, nwp_delivery_lag_hours=self.nwp_delivery_lag_hours
            )
            if not (np.all(np.isfinite(y_24)) and np.all(np.isfinite(temp_24))):
                continue
            d_str = str(schedule.target_dates[i])
            recs.append(
                _CompleteDayRecord(
                    local_date=d_str,
                    date_dt=np.datetime64(d_str, "D"),
                    max_target_utc=utc_arr[t_idx].max(),
                    day_type=_day_type_label(int(dow_arr[t_idx[0]]), int(hol_arr[t_idx[0]])),
                    doy=int(doy_arr[t_idx[0]]),
                    load_24=y_24.copy(),
                    temp_24=temp_24.copy(),
                    temp_max=float(np.max(temp_24)),
                    temp_min=float(np.min(temp_24)),
                )
            )
        return recs

    def fit(
        self,
        df: pd.DataFrame,
        train_schedule: DayAheadDispatchSchedule,
    ) -> "CausalSimilarDayForecaster":
        """Index Known Complete Days from the training schedule."""
        self.library_ = self._build_records_from_schedule(df, train_schedule)
        return self

    def predict_schedule(
        self,
        df: pd.DataFrame,
        eval_schedule: DayAheadDispatchSchedule,
        full_causal_schedule: DayAheadDispatchSchedule | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict 24h loads for every day in `eval_schedule` strictly causally (`d <= D-2`, `<= avail_utc_D`).

        If `use_expanding_library=True` and `full_causal_schedule` is supplied (containing both train
        and evaluation days), any Known Complete Day `d <= D - 2` whose 24 hours are published by
        `avail_utc_D` becomes causally eligible as a historical candidate for day `D`.
        """
        if not self.library_:
            raise RuntimeError("CausalSimilarDayForecaster must be fitted before predict_schedule.")

        if self.use_expanding_library and full_causal_schedule is not None:
            pool_recs = self._build_records_from_schedule(df, full_causal_schedule)
        else:
            pool_recs = list(self.library_)

        # Vectorize candidate pool for fast exact distance scoring
        pool_dates = np.asarray([r.local_date for r in pool_recs], dtype=str)
        pool_dt = np.asarray([r.date_dt for r in pool_recs], dtype="datetime64[D]")
        pool_max_utc = np.asarray([r.max_target_utc for r in pool_recs], dtype="datetime64[ns]")
        pool_dtype = np.asarray([r.day_type for r in pool_recs], dtype=str)
        pool_doy = np.asarray([r.doy for r in pool_recs], dtype=int)
        pool_load = np.vstack([r.load_24 for r in pool_recs])  # (M, 24)
        pool_temp = np.vstack([r.temp_24 for r in pool_recs])  # (M, 24)
        pool_tmax = np.asarray([r.temp_max for r in pool_recs], dtype=float)
        pool_tmin = np.asarray([r.temp_min for r in pool_recs], dtype=float)

        utc_arr = pd.to_datetime(df["utc_timestamp"], utc=True).to_numpy(dtype="datetime64[ns]")
        load_arr = df["load_mw"].to_numpy(dtype=float)
        dow_arr = df["local_dayofweek"].to_numpy(dtype=int)
        hol_arr = df["is_holiday"].to_numpy(dtype=int)
        doy_arr = df["local_dayofyear"].to_numpy(dtype=int)

        n_eval = len(eval_schedule)
        preds = np.full((n_eval, 24), np.nan, dtype=float)
        y_true = load_arr[eval_schedule.target_indices_2d].copy()
        diagnostics: list[dict[str, Any]] = []

        pub_delta = np.timedelta64(int(self.load_pub_buffer_hours) + 1, "h")

        for i in range(n_eval):
            t_idx = eval_schedule.target_indices_2d[i]
            disp_idx = int(eval_schedule.dispatch_indices[i])
            d_str = str(eval_schedule.target_dates[i])
            d_dt = np.datetime64(d_str, "D")
            avail_utc = utc_arr[disp_idx] - pub_delta

            temp_24 = _extract_causal_gfs_temp_24(
                df, disp_idx, t_idx, nwp_delivery_lag_hours=self.nwp_delivery_lag_hours
            )
            if not np.all(np.isfinite(temp_24)):
                raise ValueError(f"Missing GFS temperature on target day {d_str} in CausalSimilarDayForecaster.")
            t_max = float(np.max(temp_24))
            t_min = float(np.min(temp_24))
            dtype_D = _day_type_label(int(dow_arr[t_idx[0]]), int(hol_arr[t_idx[0]]))
            doy_D = int(doy_arr[t_idx[0]])

            # Hard causal eligibility: d <= D - 2 AND all 24h target_utc <= avail_utc
            causal_mask = (pool_dt <= (d_dt - np.timedelta64(2, "D"))) & (pool_max_utc <= avail_utc)
            doy_diff = _circular_doy_diff(doy_D, pool_doy)

            # Strict pre-specified 4-tier fallback hierarchy
            m_t1 = causal_mask & (pool_dtype == dtype_D) & (doy_diff <= self.seasonal_window_days)
            if int(np.sum(m_t1)) >= self.k_neighbors:
                cand_mask = m_t1
                tier_used = 1
            else:
                m_t2 = causal_mask & (pool_dtype == dtype_D)
                if int(np.sum(m_t2)) >= self.k_neighbors:
                    cand_mask = m_t2
                    tier_used = 2
                else:
                    if dtype_D == "HOLIDAY":
                        m_t3 = causal_mask & np.isin(pool_dtype, ["HOLIDAY", "SUNDAY"])
                    elif dtype_D in ("SATURDAY", "SUNDAY"):
                        m_t3 = causal_mask & np.isin(pool_dtype, ["SATURDAY", "SUNDAY"])
                    else:
                        m_t3 = causal_mask
                    if int(np.sum(m_t3)) >= self.k_neighbors:
                        cand_mask = m_t3
                        tier_used = 3
                    else:
                        cand_mask = causal_mask
                        tier_used = 4

            cand_idx = np.where(cand_mask)[0]
            if len(cand_idx) == 0:
                raise RuntimeError(f"Zero causal candidate complete days available for {d_str}.")

            # Hard causality assertion
            assert np.all(pool_max_utc[cand_idx] <= avail_utc), "Causality breach in CausalSimilarDayForecaster!"

            rmse_h = np.sqrt(np.mean((pool_temp[cand_idx] - temp_24[None, :]) ** 2, axis=1))
            dist = (
                self.w_hourly_rmse * rmse_h
                + self.w_daily_max * np.abs(pool_tmax[cand_idx] - t_max)
                + self.w_daily_min * np.abs(pool_tmin[cand_idx] - t_min)
                + self.w_doy_per_day * doy_diff[cand_idx]
            )

            k_eff = min(self.k_neighbors, len(cand_idx))
            top_local = np.argsort(dist)[:k_eff]
            chosen_idx = cand_idx[top_local]
            chosen_dist = dist[top_local]

            weights = 1.0 / (chosen_dist + self.weight_eps_c)
            weights = weights / np.sum(weights)
            preds[i] = weights @ pool_load[chosen_idx]

            diagnostics.append(
                {
                    "local_date": d_str,
                    "day_type": dtype_D,
                    "fallback_tier": tier_used,
                    "n_candidates": int(len(cand_idx)),
                    "k_used": int(k_eff),
                    "mean_dist_c": round(float(np.mean(chosen_dist)), 3),
                    "selected_dates": ",".join(pool_dates[chosen_idx].tolist()),
                }
            )

        self.last_diagnostics_ = diagnostics
        return preds, y_true
