"""Hourly prediction persistence, peak-load under/over-forecast audit & error diagnostics.

Supports the self-verifying research loop:
  Generate & save hourly forecasts -> compare against realized load -> inspect peak
  under/over-forecasting and worst-error dates/hours -> diagnose & refine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_forecast, mae
from src.evaluation.statistical_tests import diebold_mariano_test
from src.splits.rolling_origin import DayAheadDispatchSchedule


def _tail_slice_metrics(yt_v: np.ndarray, yp_v: np.ndarray, q: float, prefix: str) -> dict[str, float]:
    thresh = float(np.quantile(yt_v, q))
    mask = yt_v >= thresh
    yt_p, yp_p = yt_v[mask], yp_v[mask]
    under = np.maximum(0.0, yt_p - yp_p)
    over = np.maximum(0.0, yp_p - yt_p)
    return {
        f"{prefix}_threshold_mw": thresh,
        f"n_{prefix}_hours": float(np.sum(mask)),
        f"{prefix}_mae_mw": mae(yt_p, yp_p),
        f"{prefix}_bias_mw": float(np.mean(yp_p - yt_p)),
        f"{prefix}_under_mean_mw": float(np.mean(under)),
        f"{prefix}_over_mean_mw": float(np.mean(over)),
        f"{prefix}_under_rate_pct": float(100.0 * np.mean(yp_p < yt_p)),
        f"{prefix}_over_rate_pct": float(100.0 * np.mean(yp_p > yt_p)),
    }


def evaluate_peak_and_overall(
    y_true_2d: np.ndarray,
    y_pred_2d: np.ndarray,
    y_naive_2d: np.ndarray | None = None,
    insample_naive_mae: float | None = None,
    peak_quantile: float = 0.80,
) -> dict[str, float]:
    """Compute overall accuracy (incl. under/over-forecasting) AND Top-20% / Top-5% / Top-1% tail diagnostics."""
    base = evaluate_forecast(
        y_true=y_true_2d,
        y_pred=y_pred_2d,
        y_naive=y_naive_2d,
        insample_naive_mae=insample_naive_mae,
    )

    yt = np.asarray(y_true_2d, dtype=float).ravel()
    yp = np.asarray(y_pred_2d, dtype=float).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt_v, yp_v = yt[valid], yp[valid]

    all_under = np.maximum(0.0, yt_v - yp_v)
    all_over = np.maximum(0.0, yp_v - yt_v)

    thresh = float(np.quantile(yt_v, peak_quantile))
    is_peak = yt_v >= thresh
    is_offpeak = ~is_peak

    pk20 = _tail_slice_metrics(yt_v, yp_v, peak_quantile, "peak20")
    pk5 = _tail_slice_metrics(yt_v, yp_v, 0.95, "peak5")
    pk1 = _tail_slice_metrics(yt_v, yp_v, 0.99, "peak1")

    base.update(
        {
            "n_valid_hours": float(len(yt_v)),
            "overall_under_mean_mw": float(np.mean(all_under)),
            "overall_over_mean_mw": float(np.mean(all_over)),
            "overall_under_rate_pct": float(100.0 * np.mean(yp_v < yt_v)),
            "overall_over_rate_pct": float(100.0 * np.mean(yp_v > yt_v)),
            "peak_threshold_mw": pk20["peak20_threshold_mw"],
            "n_peak_hours": pk20["n_peak20_hours"],
            "offpeak80_mae_mw": mae(yt_v[is_offpeak], yp_v[is_offpeak]),
        }
    )
    base.update(pk20)
    base.update(pk5)
    base.update(pk1)
    return base


def paired_peak_conditional_test(
    y_true_2d: np.ndarray,
    y_cand_2d: np.ndarray,
    y_ref_2d: np.ndarray,
    peak_quantile: float = 0.80,
    loss_type: str = "under",
    block_size: int = 7,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Aligned peak-hour conditional significance test eliminating non-peak zero-day dilution.

    1. Point estimate `delta_peak_hour_mean_mw` equals `mean(loss_cand[peak_hours]) - mean(loss_ref[peak_hours])`
       EXACTLY matching the conditional `peak20_under_mean_mw` / `peak20_mae_mw` table metrics.
    2. 7-day circular/contiguous calendar-day block bootstrap uses the exact ratio estimator
       `sum_b(diff_sum_d) / sum_b(n_peak_d)` to preserve within-day and multi-day heatwave serial correlation.
    3. Also computes conditional HLN-DM strictly over peak days (`n_peak_d > 0`), reporting `n_peak_days`.
    """
    yt = np.asarray(y_true_2d, dtype=float)
    yc = np.asarray(y_cand_2d, dtype=float)
    yr = np.asarray(y_ref_2d, dtype=float)
    valid = np.isfinite(yt) & np.isfinite(yc) & np.isfinite(yr)
    thresh = float(np.quantile(yt[valid], peak_quantile))
    pmask = valid & (yt >= thresh)

    if loss_type == "under":
        lc = np.where(pmask, np.maximum(0.0, yt - yc), 0.0)
        lr = np.where(pmask, np.maximum(0.0, yt - yr), 0.0)
    elif loss_type == "over":
        lc = np.where(pmask, np.maximum(0.0, yc - yt), 0.0)
        lr = np.where(pmask, np.maximum(0.0, yr - yt), 0.0)
    elif loss_type == "mae":
        lc = np.where(pmask, np.abs(yt - yc), 0.0)
        lr = np.where(pmask, np.abs(yt - yr), 0.0)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    n_d = pmask.sum(axis=1).astype(float)
    sc_d = lc.sum(axis=1)
    sr_d = lr.sum(axis=1)
    diff_sum_d = sc_d - sr_d

    total_peak_hours = float(n_d.sum())
    delta_peak_hour = float(diff_sum_d.sum() / total_peak_hours) if total_peak_hours > 0 else float("nan")

    # 7-day non-circular moving-block bootstrap ratio estimator on calendar days (exact denominator alignment)
    T = len(n_d)
    blk = max(1, min(int(block_size), T))
    n_starts = T - blk + 1
    n_blocks = int(np.ceil(T / blk))
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, n_starts, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:T]
        denom = float(n_d[idx].sum())
        boot_vals[b] = float(diff_sum_d[idx].sum() / denom) if denom > 0 else np.nan

    valid_boot = boot_vals[np.isfinite(boot_vals)]
    ci_low, ci_high = (
        (float(np.quantile(valid_boot, 0.025)), float(np.quantile(valid_boot, 0.975)))
        if len(valid_boot) > 0
        else (float("nan"), float("nan"))
    )
    if len(valid_boot) > 0 and np.isfinite(delta_peak_hour):
        centered = valid_boot - delta_peak_hour
        p_boot = float((np.sum(np.abs(centered) >= abs(delta_peak_hour)) + 1.0) / (len(valid_boot) + 1.0))
    else:
        p_boot = float("nan")

    # Peak-day conditional HLN-DM strictly over days containing >= 1 peak hour
    has_pk = n_d > 0
    n_pk_days = int(np.sum(has_pk))
    dm_res = diebold_mariano_test(
        sc_d[has_pk] / n_d[has_pk],
        sr_d[has_pk] / n_d[has_pk],
        horizon_lag=1,
        hac_max_lag=min(6, max(1, n_pk_days // 5)),
    )

    return {
        "n_peak_hours": total_peak_hours,
        "n_peak_days": float(n_pk_days),
        "delta_peak_hour_mean_mw": delta_peak_hour,
        "boot_ci95_low_mw": ci_low,
        "boot_ci95_high_mw": ci_high,
        "boot_p": min(1.0, p_boot),
        "delta_peak_day_mean_mw": float(dm_res["mean_diff"]),
        "peak_day_hln_dm_stat": float(dm_res["hln_dm_stat"]),
        "peak_day_hln_dm_p": float(dm_res["p_value"]),
    }


def build_hourly_prediction_frame(
    df: pd.DataFrame,
    schedule: DayAheadDispatchSchedule,
    y_pred_2d: np.ndarray,
    grid: str,
    model_id: str,
    info_tier: str,
    nwp_delivery_lag_hours: int = 5,
    peak_quantile: float = 0.80,
) -> pd.DataFrame:
    """Create a complete, human-auditable hourly prediction table aligned to target timestamps."""
    n_days, H = schedule.target_indices_2d.shape
    if y_pred_2d.shape != (n_days, H):
        raise ValueError(f"Expected y_pred_2d shape {(n_days, H)}, got {y_pred_2d.shape}")

    flat_targets = schedule.target_indices_2d.ravel()
    rep_disp = np.repeat(schedule.dispatch_indices, H)
    lead_h = flat_targets - rep_disp

    utc_col = df["utc_timestamp"].to_numpy(dtype=str)
    y_true_flat = df["load_mw"].to_numpy(dtype=float)[flat_targets]
    y_pred_flat = np.asarray(y_pred_2d, dtype=float).ravel()

    # Dispatch-aligned GFS forecast temperature alongside realized ERA5 temperature for error diagnosis
    if "fcst_temp_d1_c" in df.columns and "fcst_temp_d2_c" in df.columns:
        use_d1 = lead_h <= (24 - int(nwp_delivery_lag_hours))
        gfs_temp = np.where(
            use_d1,
            df["fcst_temp_d1_c"].to_numpy(dtype=float)[flat_targets],
            df["fcst_temp_d2_c"].to_numpy(dtype=float)[flat_targets],
        )
    else:
        gfs_temp = np.full(len(flat_targets), np.nan, dtype=float)

    era5_temp = df["temperature_c"].to_numpy(dtype=float)[flat_targets]
    err = y_pred_flat - y_true_flat  # Negative = under-forecast
    abs_err = np.abs(err)

    valid_y = y_true_flat[np.isfinite(y_true_flat)]
    pk_thresh = float(np.quantile(valid_y, peak_quantile)) if len(valid_y) > 0 else float("nan")
    is_peak = np.where(np.isfinite(y_true_flat), (y_true_flat >= pk_thresh).astype(int), 0)

    out = pd.DataFrame(
        {
            "grid": grid,
            "model_id": model_id,
            "info_tier": info_tier,
            "dispatch_utc": utc_col[rep_disp],
            "target_utc": utc_col[flat_targets],
            "local_date": df["local_date"].to_numpy(dtype=str)[flat_targets],
            "local_hour": df["local_hour"].to_numpy(dtype=int)[flat_targets],
            "lead_hours_from_dispatch": lead_h,
            "is_weekend": df["is_weekend"].to_numpy(dtype=int)[flat_targets],
            "is_holiday": df["is_holiday"].to_numpy(dtype=int)[flat_targets],
            "gfs_forecast_temp_c": np.round(gfs_temp, 2),
            "era5_temp_c": np.round(era5_temp, 2),
            "y_true_mw": np.round(y_true_flat, 2),
            "y_pred_mw": np.round(y_pred_flat, 2),
            "signed_error_mw": np.round(err, 2),
            "abs_error_mw": np.round(abs_err, 2),
            "is_top20_peak_hour": is_peak,
        }
    )
    return out


def save_hourly_predictions(
    hourly_pred_df: pd.DataFrame,
    output_dir: Path,
    filename: str,
) -> Path:
    """Persist tidy hourly prediction CSV to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    hourly_pred_df.to_csv(path, index=False)
    return path


def summarize_worst_days(
    hourly_pred_df: pd.DataFrame,
    top_k: int = 10,
) -> pd.DataFrame:
    """Return top-K highest-MAE target dates for concrete error-mechanism diagnosis."""
    valid = hourly_pred_df.dropna(subset=["y_true_mw", "y_pred_mw"])
    daily = (
        valid.groupby(["grid", "model_id", "info_tier", "local_date"], as_index=False)
        .agg(
            daily_mae_mw=("abs_error_mw", "mean"),
            daily_bias_mw=("signed_error_mw", "mean"),
            max_hourly_true_mw=("y_true_mw", "max"),
            pred_at_peak_mw=("y_pred_mw", lambda s: float(s.iloc[int(np.argmax(valid.loc[s.index, "y_true_mw"]))])),
            mean_gfs_temp_c=("gfs_forecast_temp_c", "mean"),
            mean_era5_temp_c=("era5_temp_c", "mean"),
            n_peak20_hours=("is_top20_peak_hour", "sum"),
        )
        .sort_values("daily_mae_mw", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    return daily


def _weighted_median_1d(values: np.ndarray, weights: np.ndarray) -> float:
    """Deterministic weighted median for 1D finite arrays with strictly positive weights."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w) / np.sum(w)
    idx = int(np.searchsorted(cw, 0.5))
    return float(v[min(idx, len(v) - 1)])


def apply_causal_error_correction(
    hourly_pred_df: pd.DataFrame,
    rule: str = "median_28d_complete",
    load_pub_buffer_hours: int = 2,
    static_cal_start: str = "2024-02-01",
    static_cal_end: str = "2024-02-28",
    min_complete_days: int = 28,
    cold_start_fill_zero: bool = False,
    temp_weight_tau_c: float = 4.0,
    exclude_history_dates: set[str] | list[str] | None = None,
) -> pd.DataFrame:
    """Apply strictly causal historical error correction `y_hat_corr = y_hat + c_hat` to saved hourly predictions.

    Rigorous Definition of a 'Known Complete Day' (`*_complete` & `static_feb_1_28` rules):
      A historical date `d` qualifies as a Known Complete Day at target dispatch origin `D`
      (`avail_utc_D = dispatch_utc_D - (load_pub_buffer_hours + 1) hours`, i.e., `D-1 07:00` local)
      if and only if:
        1. `d <= D - 2` calendar days AND ALL 24 target timestamps of day `d` satisfy
           `target_utc_{d, h} <= avail_utc_D`;
        2. Day `d` contains all 24 scheduled local hours `0..23` (non-DST full day); AND
        3. ALL 24 hourly realized residuals `e_{d, h} = y_true_{d, h} - y_pred_{d, h}` are finite
           (`24/24` non-NaN ground-truth `y_true_mw` and `y_pred_mw`). Any day with partial or
           full missing load hours (e.g., sensor gap or 48h outage) is excluded as incomplete so
           all 24 hours of target day `D` draw from the exact same set of complete reference days.

    Supported rules:
      - `none`: zero correction (`c_hat = 0`).
      - `static_feb_1_28`: one-shot static median residual per hour `h` over known complete days
        strictly inside `[static_cal_start, static_cal_end]` (`<= D-2`), frozen without updates.
      - `expanding_all_complete`: expanding median over ALL known complete days `<= D-2`
        (requires `>= min_complete_days` complete days when `cold_start_fill_zero=False`).
      - `median_{14,28,56}d_complete`: rolling median over the most recent `W` known complete days `<= D-2`.
      - `mean_{14,28,56}d_complete`: rolling mean over the most recent `W` known complete days `<= D-2`
        (outlier-robustness comparator against rolling median).
      - `temp_weighted_28d_complete`: S2 causal temperature-similarity-weighted median over the most recent
        `28` known complete days `<= D-2`, with weights `w_d = exp(-|T_fcst_D - T_fcst_d| / temp_weight_tau_c)`
        computed strictly from dispatch-time GFS daily mean temperatures (locked `temp_weight_tau_c = 4.0°C`).
      - `latest_avail_same_hour`: latest 1 finite same-hour error with `target_utc_past <= avail_utc`.
      - `median_{14,28,56}d_avail`: rolling median over the latest `W` finite same-hour errors
        with `target_utc_past <= avail_utc` (hour-wise fallback comparator).

    Optional `exclude_history_dates`: strictly for ex-post sensitivity diagnostics (isolating known
    outage dates such as `2024-07-08..09` from the historical reference pool while leaving the
    evaluated dates completely unchanged).

    Unified Cold-Start Transition Rule (`cold_start_fill_zero=True`, pre-specified for 2025 model switch):
      - `k = 0` known complete days `<= D-2`: `correction_mw = 0.0`, `is_cold_start_uncorrected = 1`,
        `is_warmup_partial_window = 0`, `n_hist_errors_used = 0`.
      - `1 <= k < W` known complete days `<= D-2` (e.g., `1..27` for `W=28`): transitional
        median / mean / temperature-weighted median over all `k` available known complete days,
        `is_cold_start_uncorrected = 0`, `is_warmup_partial_window = 1`, `n_hist_errors_used = k`.
      - `k >= W` known complete days `<= D-2`: full steady-state rolling window of `W` complete days,
        `is_cold_start_uncorrected = 0`, `is_warmup_partial_window = 0`, `n_hist_errors_used = W`.
    """
    valid_rules = {
        "none",
        "static_feb_1_28",
        "expanding_all_complete",
        "latest_avail_same_hour",
        "median_14d_complete",
        "median_28d_complete",
        "median_56d_complete",
        "mean_14d_complete",
        "mean_28d_complete",
        "mean_56d_complete",
        "temp_weighted_28d_complete",
        "median_14d_avail",
        "median_28d_avail",
        "median_56d_avail",
    }
    if rule not in valid_rules:
        raise ValueError(f"Unsupported error-correction rule '{rule}'. Expected one of {sorted(valid_rules)}.")

    df = hourly_pred_df.copy().reset_index(drop=True)
    n = len(df)
    if rule == "none":
        df["correction_mw"] = 0.0
        df["n_hist_errors_used"] = 0
        df["is_cold_start_uncorrected"] = 0
        df["is_warmup_partial_window"] = 0
        df["correction_rule_applied"] = "none"
        df["temp_weight_tau_c"] = np.nan
        return df

    target_utc = pd.to_datetime(df["target_utc"], utc=True).to_numpy(dtype="datetime64[ns]")
    dispatch_utc = pd.to_datetime(df["dispatch_utc"], utc=True).to_numpy(dtype="datetime64[ns]")
    avail_utc = dispatch_utc - np.timedelta64(int(load_pub_buffer_hours) + 1, "h")
    local_dates_str = df["local_date"].astype(str).to_numpy()
    local_hours = df["local_hour"].to_numpy(dtype=int)
    y_true = df["y_true_mw"].to_numpy(dtype=float)
    y_pred = df["y_pred_mw"].to_numpy(dtype=float)
    realized_resid = y_true - y_pred

    corr_arr = np.full(n, np.nan, dtype=float)
    n_used_arr = np.zeros(n, dtype=int)
    cold_arr = np.zeros(n, dtype=int)
    warmup_arr = np.zeros(n, dtype=int)

    is_complete_day_rule = rule in (
        "static_feb_1_28",
        "expanding_all_complete",
        "median_14d_complete",
        "median_28d_complete",
        "median_56d_complete",
        "mean_14d_complete",
        "mean_28d_complete",
        "mean_56d_complete",
        "temp_weighted_28d_complete",
    )
    use_mean = rule.startswith("mean_")
    use_temp_weighted = rule == "temp_weighted_28d_complete"
    excl_set = set(exclude_history_dates) if exclude_history_dates is not None else set()

    if use_temp_weighted:
        if "gfs_forecast_temp_c" not in df.columns:
            raise ValueError("temp_weighted_28d_complete requires dispatch-time 'gfs_forecast_temp_c' column.")
        gfs_temp = df["gfs_forecast_temp_c"].to_numpy(dtype=float)
    else:
        gfs_temp = np.full(n, np.nan, dtype=float)

    if is_complete_day_rule:
        # Build day-level table of strictly complete 24-hour days (24/24 finite residuals)
        unique_dates = sorted(set(local_dates_str.tolist()))
        date_to_rows: dict[str, np.ndarray] = {}
        complete_dates: list[str] = []
        complete_dt: list[np.datetime64] = []
        complete_max_t_utc: list[np.datetime64] = []
        complete_resid_24: list[np.ndarray] = []
        complete_tmean: list[float] = []

        for d_str in unique_dates:
            r_idx = np.where(local_dates_str == d_str)[0]
            hrs = local_hours[r_idx]
            order_h = np.argsort(hrs)
            r_idx = r_idx[order_h]
            date_to_rows[d_str] = r_idx
            if d_str in excl_set:
                continue
            if len(r_idx) == 24 and np.array_equal(local_hours[r_idx], np.arange(24)):
                e_24 = realized_resid[r_idx]
                temp_ok = (not use_temp_weighted) or bool(np.all(np.isfinite(gfs_temp[r_idx])))
                if np.all(np.isfinite(e_24)) and temp_ok:
                    complete_dates.append(d_str)
                    complete_dt.append(np.datetime64(d_str, "D"))
                    complete_max_t_utc.append(target_utc[r_idx].max())
                    complete_resid_24.append(e_24)
                    complete_tmean.append(float(np.mean(gfs_temp[r_idx])) if use_temp_weighted else 0.0)

        comp_dt_arr = np.asarray(complete_dt, dtype="datetime64[D]") if complete_dt else np.empty(0, dtype="datetime64[D]")
        comp_max_utc_arr = np.asarray(complete_max_t_utc, dtype="datetime64[ns]") if complete_max_t_utc else np.empty(0, dtype="datetime64[ns]")
        comp_resid_mat = np.vstack(complete_resid_24) if complete_resid_24 else np.empty((0, 24), dtype=float)
        comp_str_arr = np.asarray(complete_dates, dtype=str)
        comp_tmean_arr = np.asarray(complete_tmean, dtype=float) if complete_tmean else np.empty(0, dtype=float)

        if rule.startswith("median_") or rule.startswith("mean_"):
            req_days = int(rule.split("_")[1].rstrip("d"))
        elif use_temp_weighted:
            req_days = 28
        elif rule == "expanding_all_complete":
            req_days = int(min_complete_days)
        else:
            req_days = 1

        def _compute_offset_vec(sel_idx: np.ndarray, r_idx: np.ndarray) -> np.ndarray:
            if use_temp_weighted:
                t_d = float(np.mean(gfs_temp[r_idx]))
                if not np.isfinite(t_d):
                    raise ValueError("Missing dispatch-time GFS temperature on target day for temp_weighted_28d_complete.")
                w = np.exp(-np.abs(comp_tmean_arr[sel_idx] - t_d) / float(temp_weight_tau_c))
                return np.array([_weighted_median_1d(comp_resid_mat[sel_idx, h], w) for h in range(24)], dtype=float)
            if use_mean:
                return np.mean(comp_resid_mat[sel_idx], axis=0)
            return np.median(comp_resid_mat[sel_idx], axis=0)

        for d_str, r_idx in date_to_rows.items():
            d_dt = np.datetime64(d_str, "D")
            cutoff_d = d_dt - np.timedelta64(2, "D")
            min_av_utc = avail_utc[r_idx].min()
            elig = (comp_dt_arr <= cutoff_d) & (comp_max_utc_arr <= min_av_utc)
            if rule == "static_feb_1_28":
                elig = elig & (comp_str_arr >= static_cal_start) & (comp_str_arr <= static_cal_end)

            elig_idx = np.where(elig)[0]
            k_avail = len(elig_idx)
            if k_avail >= req_days:
                if rule.startswith("median_") or rule.startswith("mean_") or use_temp_weighted:
                    sel = elig_idx[-req_days:]
                else:
                    sel = elig_idx
                assert np.all(comp_max_utc_arr[sel] <= min_av_utc), "Causality breach in complete-day correction!"
                c_vec = _compute_offset_vec(sel, r_idx)
                hrs_present = local_hours[r_idx]
                corr_arr[r_idx] = c_vec[hrs_present]
                n_used_arr[r_idx] = int(len(sel))
            elif cold_start_fill_zero:
                if k_avail == 0:
                    corr_arr[r_idx] = 0.0
                    n_used_arr[r_idx] = 0
                    cold_arr[r_idx] = 1
                else:
                    # Unified transition rule: 1 <= k < req_days uses available k complete days
                    sel = elig_idx
                    assert np.all(comp_max_utc_arr[sel] <= min_av_utc), "Causality breach in transition correction!"
                    c_vec = _compute_offset_vec(sel, r_idx)
                    hrs_present = local_hours[r_idx]
                    corr_arr[r_idx] = c_vec[hrs_present]
                    n_used_arr[r_idx] = int(k_avail)
                    warmup_arr[r_idx] = 1
    else:
        window = 1 if rule == "latest_avail_same_hour" else int(rule.split("_")[1].rstrip("d"))
        for h in range(24):
            idx_h = np.where(local_hours == h)[0]
            order = np.argsort(target_utc[idx_h])
            idx_h = idx_h[order]

            t_h = target_utc[idx_h]
            av_h = avail_utc[idx_h]
            e_h = realized_resid[idx_h]
            fin_h = np.isfinite(e_h)

            for pos in range(len(idx_h)):
                elig_pos = np.where(fin_h & (t_h <= av_h[pos]))[0]
                k_avail = len(elig_pos)
                if k_avail >= window:
                    sel = elig_pos[-window:]
                    assert np.all(t_h[sel] <= av_h[pos]), "Causality breach in hour-wise error correction!"
                    corr_arr[idx_h[pos]] = float(np.median(e_h[sel]))
                    n_used_arr[idx_h[pos]] = int(len(sel))
                elif cold_start_fill_zero:
                    if k_avail == 0:
                        corr_arr[idx_h[pos]] = 0.0
                        n_used_arr[idx_h[pos]] = 0
                        cold_arr[idx_h[pos]] = 1
                    else:
                        sel = elig_pos
                        assert np.all(t_h[sel] <= av_h[pos]), "Causality breach in hour-wise transition correction!"
                        corr_arr[idx_h[pos]] = float(np.median(e_h[sel]))
                        n_used_arr[idx_h[pos]] = int(k_avail)
                        warmup_arr[idx_h[pos]] = 1

    new_pred = y_pred + corr_arr
    new_err = new_pred - y_true
    df["correction_mw"] = np.round(corr_arr, 2)
    df["n_hist_errors_used"] = n_used_arr
    df["is_cold_start_uncorrected"] = cold_arr
    df["is_warmup_partial_window"] = warmup_arr
    df["correction_rule_applied"] = str(rule)
    df["temp_weight_tau_c"] = float(temp_weight_tau_c) if use_temp_weighted else np.nan
    df["y_pred_mw"] = np.round(new_pred, 2)
    df["signed_error_mw"] = np.round(new_err, 2)
    df["abs_error_mw"] = np.round(np.abs(new_err), 2)
    return df


def assert_matched_calibration_residuals(
    frames_by_rule: dict[str, pd.DataFrame],
    cal_start: str = "2024-03-01",
    cal_end: str = "2024-12-30",
    expected_complete_days: int = 303,
    expected_dates: list[str] | tuple[str, ...] | None = None,
    load_pub_buffer_hours: int = 2,
    temp_weight_tau_c: float = 4.0,
    require_rule_provenance: bool = True,
    verify_recomputation_from_none: bool = True,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Verify complete date/hour grid, pairwise distinctness, and rule provenance across calibration rules.

    Returns `{rule: (y_true_2d, y_pred_2d)}` of shape `(expected_complete_days, 24)` strictly within
    `[cal_start, cal_end]`, asserting:
      1. Complete date-hour grid per rule: ZERO duplicate `(local_date, local_hour)` rows, EXACT
         `expected_complete_days` unique dates, and EVERY date contains all 24 distinct local hours
         `0..23` (catches simultaneous duplicate + missing hour even when total row count is unchanged);
      2. Identical sorted `(local_date, local_hour)` grid and `y_true_mw` across all rules;
      3. Pairwise distinct prediction arrays across EVERY pair of distinct rule keys (catches duplicate
         predictions between `median_28d_complete` and `temp_weighted_28d_complete`, not just vs `none`);
      4. Dual-layer rule provenance verification:
         (a) Metadata check on `correction_rule_applied` (and `correction_mw == 0` for `none`);
         (b) Independent mathematical recomputation from the `"none"` base frame via
             `apply_causal_error_correction(...)`, catching swapped `median_28d_complete` vs `S2`
             even if metadata labels were missing or manually overwritten.
    """
    if not frames_by_rule:
        raise ValueError("frames_by_rule must be non-empty.")

    expected_hours_row = np.arange(24, dtype=int)
    expected_rows = int(expected_complete_days) * 24
    expected_dates_sorted = sorted(str(d) for d in expected_dates) if expected_dates is not None else None

    ref_dates: np.ndarray | None = None
    ref_hours: np.ndarray | None = None
    ref_ytrue: np.ndarray | None = None
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cal_sub_by_rule: dict[str, pd.DataFrame] = {}

    for rule_name, fr in frames_by_rule.items():
        raw_sub = fr[(fr["local_date"].astype(str) >= cal_start) & (fr["local_date"].astype(str) <= cal_end)].copy()
        raw_sub["local_date"] = raw_sub["local_date"].astype(str)
        raw_sub["local_hour"] = raw_sub["local_hour"].astype(int)

        # 1a. Reject duplicate (local_date, local_hour) pairs BEFORE checking row counts
        dup_mask = raw_sub.duplicated(subset=["local_date", "local_hour"], keep=False)
        if bool(dup_mask.any()):
            bad_examples = raw_sub.loc[dup_mask, ["local_date", "local_hour"]].head(4).to_dict("records")
            raise AssertionError(
                f"Duplicate (local_date, local_hour) entries detected in rule '{rule_name}': {bad_examples}"
            )

        sub = raw_sub.sort_values(["local_date", "local_hour"]).reset_index(drop=True)
        n_rows = len(sub)
        if n_rows != expected_rows:
            raise AssertionError(
                f"Calibration alignment failed for rule '{rule_name}': expected {expected_rows} rows "
                f"({expected_complete_days} complete days in {cal_start}..{cal_end}), got {n_rows}."
            )

        # 1b. Complete date-hour grid check: exact expected_complete_days unique dates, each with 0..23
        d_arr = sub["local_date"].to_numpy(dtype=str)
        h_arr = sub["local_hour"].to_numpy(dtype=int)
        dates_2d = d_arr.reshape(expected_complete_days, 24)
        hours_2d = h_arr.reshape(expected_complete_days, 24)
        unique_dates = dates_2d[:, 0]
        if len(set(unique_dates.tolist())) != int(expected_complete_days):
            raise AssertionError(
                f"Incomplete date grid for rule '{rule_name}': expected {expected_complete_days} unique dates, "
                f"got {len(set(unique_dates.tolist()))}."
            )
        if not np.all(dates_2d == unique_dates[:, None]):
            raise AssertionError(f"Non-24-hour date block detected in rule '{rule_name}'!")
        if not np.all(hours_2d == expected_hours_row[None, :]):
            raise AssertionError(
                f"Missing or invalid local_hour values detected in rule '{rule_name}'; every date must cover 0..23."
            )
        if expected_dates_sorted is not None and unique_dates.tolist() != expected_dates_sorted:
            raise AssertionError(
                f"Calibration date list mismatch for rule '{rule_name}' against expected_dates."
            )

        yt = sub["y_true_mw"].to_numpy(dtype=float)
        yp = sub["y_pred_mw"].to_numpy(dtype=float)
        if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
            raise AssertionError(
                f"Non-finite calibration residuals detected for rule '{rule_name}' in {cal_start}..{cal_end}!"
            )

        # 4a. Rule provenance metadata check
        if rule_name == "none":
            if "correction_rule_applied" in sub.columns:
                applied_vals = set(sub["correction_rule_applied"].astype(str).unique().tolist())
                if applied_vals != {"none"}:
                    raise AssertionError(
                        f"Rule provenance mismatch for 'none': correction_rule_applied={applied_vals}"
                    )
            if "correction_mw" in sub.columns:
                c_vals = sub["correction_mw"].to_numpy(dtype=float)
                if not np.allclose(c_vals, 0.0, rtol=0, atol=1e-6):
                    raise AssertionError("Non-zero correction_mw found in uncorrected rule 'none'!")
        elif require_rule_provenance:
            if "correction_rule_applied" not in sub.columns:
                raise AssertionError(
                    f"Missing 'correction_rule_applied' provenance column for rule '{rule_name}'!"
                )
            applied_vals = set(sub["correction_rule_applied"].astype(str).unique().tolist())
            if applied_vals != {rule_name}:
                raise AssertionError(
                    f"Rule provenance mismatch for '{rule_name}': frame was generated by {applied_vals}!"
                )
            if rule_name == "temp_weighted_28d_complete" and "temp_weight_tau_c" in sub.columns:
                tau_vals = sub["temp_weight_tau_c"].to_numpy(dtype=float)
                if not (np.all(np.isfinite(tau_vals)) and np.allclose(tau_vals, float(temp_weight_tau_c), rtol=0, atol=1e-6)):
                    raise AssertionError(
                        f"S2 temp_weight_tau_c provenance mismatch: expected {temp_weight_tau_c}, got {np.unique(tau_vals)}."
                    )

        # 2. Cross-rule grid & ground-truth identity
        if ref_dates is None:
            ref_dates, ref_hours, ref_ytrue = d_arr, h_arr, yt
        else:
            if not (np.array_equal(d_arr, ref_dates) and np.array_equal(h_arr, ref_hours)):
                raise AssertionError(f"Calibration date/hour grid mismatch for rule '{rule_name}'!")
            np.testing.assert_allclose(yt, ref_ytrue, rtol=0, atol=1e-6)

        cal_sub_by_rule[rule_name] = sub
        out[rule_name] = (yt.reshape(expected_complete_days, 24), yp.reshape(expected_complete_days, 24))

    # 3. Pairwise distinctness across ALL distinct rule keys (catches median_28d == S2 duplication too!)
    rule_keys = list(out.keys())
    for i in range(len(rule_keys)):
        for j in range(i + 1, len(rule_keys)):
            r_i, r_j = rule_keys[i], rule_keys[j]
            _, yp_i = out[r_i]
            _, yp_j = out[r_j]
            if np.allclose(yp_i, yp_j, rtol=0, atol=1e-6):
                raise AssertionError(
                    f"Duplicate calibration predictions detected across distinct rules '{r_i}' and '{r_j}'!"
                )

    # 4b. Unforgeable mathematical provenance check via independent recomputation from 'none' base frame
    supported_recomp_rules = {
        "static_feb_1_28",
        "expanding_all_complete",
        "latest_avail_same_hour",
        "median_14d_complete",
        "median_28d_complete",
        "median_56d_complete",
        "mean_14d_complete",
        "mean_28d_complete",
        "mean_56d_complete",
        "temp_weighted_28d_complete",
        "median_14d_avail",
        "median_28d_avail",
        "median_56d_avail",
    }
    if verify_recomputation_from_none and "none" in frames_by_rule:
        base_none = frames_by_rule["none"]
        has_req_cols = {"dispatch_utc", "target_utc", "local_date", "local_hour", "y_true_mw", "y_pred_mw"}.issubset(
            set(base_none.columns)
        )
        if has_req_cols:
            for r_name in rule_keys:
                if r_name == "none" or r_name not in supported_recomp_rules:
                    continue
                if r_name == "temp_weighted_28d_complete" and "gfs_forecast_temp_c" not in base_none.columns:
                    continue
                recomp = apply_causal_error_correction(
                    base_none,
                    rule=r_name,
                    load_pub_buffer_hours=load_pub_buffer_hours,
                    temp_weight_tau_c=temp_weight_tau_c,
                )
                recomp_sub = (
                    recomp[
                        (recomp["local_date"].astype(str) >= cal_start)
                        & (recomp["local_date"].astype(str) <= cal_end)
                    ]
                    .sort_values(["local_date", "local_hour"])
                    .reset_index(drop=True)
                )
                if len(recomp_sub) != expected_rows:
                    raise AssertionError(
                        f"Recomputation row mismatch for rule '{r_name}': {len(recomp_sub)} vs {expected_rows}"
                    )
                recomp_yp = recomp_sub["y_pred_mw"].to_numpy(dtype=float)
                supplied_yp = cal_sub_by_rule[r_name]["y_pred_mw"].to_numpy(dtype=float)
                fin_mask = np.isfinite(recomp_yp)
                if np.any(fin_mask):
                    max_diff = float(np.max(np.abs(supplied_yp[fin_mask] - recomp_yp[fin_mask])))
                    if max_diff > 0.05:
                        raise AssertionError(
                            f"Mathematical rule provenance mismatch for '{r_name}': supplied predictions deviate "
                            f"from causal recomputation by max {max_diff:.2f} MW (possible rule swap or stale cache)!"
                        )
    return out


def cross_evaluate_regime_by_load_tails(
    hourly_pred_df: pd.DataFrame,
    date_regime_df: pd.DataFrame,
    regime_cols: tuple[str, ...] = (
        "routine_only",
        "predictable_special",
        "extreme_weather_or_dr",
        "sudden_outage_shock",
    ),
) -> pd.DataFrame:
    """Cross-evaluate multi-label event regimes against ex-post actual load tails (All, Top-20%, Top-5%, Top-1%).

    IMPORTANT: Ex-post actual load quantiles (`q80`, `q95`, `q99`) are computed strictly across finite
    ground-truth hours for post-hoc evaluation stratification ONLY—never as model inputs or dispatch triggers.
    """
    valid = hourly_pred_df.dropna(subset=["y_true_mw", "y_pred_mw"]).copy()
    yt = valid["y_true_mw"].to_numpy(dtype=float)
    q80 = float(np.quantile(yt, 0.80))
    q95 = float(np.quantile(yt, 0.95))
    q99 = float(np.quantile(yt, 0.99))

    merged = valid.merge(date_regime_df[["local_date", *regime_cols]], on="local_date", how="left")
    tail_defs = [
        ("All_Hours", np.ones(len(merged), dtype=bool)),
        ("ExPost_Top20_Peak", merged["y_true_mw"].to_numpy(dtype=float) >= q80),
        ("ExPost_Top5_Peak", merged["y_true_mw"].to_numpy(dtype=float) >= q95),
        ("ExPost_Top1_Peak", merged["y_true_mw"].to_numpy(dtype=float) >= q99),
    ]
    regime_defs = [("Full_Sample", np.ones(len(merged), dtype=bool))] + [
        (rc, merged[rc].fillna(0).to_numpy(dtype=int) == 1) for rc in regime_cols
    ]

    rows: list[dict[str, Any]] = []
    for r_name, r_mask in regime_defs:
        for t_name, t_mask in tail_defs:
            m = r_mask & t_mask
            n_h = int(np.sum(m))
            if n_h == 0:
                continue
            sub = merged[m]
            err = sub["y_pred_mw"].to_numpy(dtype=float) - sub["y_true_mw"].to_numpy(dtype=float)
            rows.append(
                {
                    "event_regime": r_name,
                    "expost_load_tail": t_name,
                    "n_hours": n_h,
                    "n_days": int(sub["local_date"].nunique()),
                    "mae_mw": round(float(np.mean(np.abs(err))), 2),
                    "bias_mw": round(float(np.mean(err)), 2),
                    "under_mean_mw": round(float(np.mean(np.maximum(0.0, -err))), 2),
                    "over_mean_mw": round(float(np.mean(np.maximum(0.0, err))), 2),
                    "under_rate_pct": round(float(100.0 * np.mean(err < 0.0)), 2),
                }
            )
    return pd.DataFrame(rows)


def compute_daily_mae_series(y_true_2d: np.ndarray, y_pred_2d: np.ndarray) -> np.ndarray:
    """Shared canonical daily MAE series over `(n_days, 24)` arrays (NaN when all 24h missing)."""
    yt = np.asarray(y_true_2d, dtype=float)
    yp = np.asarray(y_pred_2d, dtype=float)
    if yt.shape != yp.shape or yt.ndim != 2:
        raise ValueError(f"Expected matching 2D arrays `(n_days, H)`, got {yt.shape} vs {yp.shape}.")
    n_days = yt.shape[0]
    out = np.full(n_days, np.nan, dtype=float)
    for i in range(n_days):
        v = np.isfinite(yt[i]) & np.isfinite(yp[i])
        if np.any(v):
            out[i] = float(np.mean(np.abs(yt[i, v] - yp[i, v])))
    return out


def pivot_hourly_frame_2d(
    frame: pd.DataFrame,
    dates: list[str] | tuple[str, ...],
    hours_per_day: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared canonical `(y_true_2d, y_pred_2d)` pivot over an explicit ordered/set list of dates."""
    date_list = list(dates)
    sub = frame[frame["local_date"].isin(date_list)].sort_values(["local_date", "local_hour"])
    n_d = len(date_list)
    expected_rows = n_d * int(hours_per_day)
    if len(sub) != expected_rows:
        raise AssertionError(
            f"Expected {expected_rows} hourly rows for {n_d} dates, got {len(sub)}."
        )
    yt = sub["y_true_mw"].to_numpy(dtype=float).reshape(n_d, hours_per_day)
    yp = sub["y_pred_mw"].to_numpy(dtype=float).reshape(n_d, hours_per_day)
    return yt, yp
