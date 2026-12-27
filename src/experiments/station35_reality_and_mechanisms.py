"""Station 3.5 Empirical Audit: Reality, Demand-Side Mechanisms, Similar-Day Baseline & Failure Boundaries.

Strictly operates on <= 2024 development data (full-year 2025 load & forecast errors remain 100% SEALED).
Pre-registers 2025 official event dates strictly from external calendar/ISO records without inspecting
any 2025 load values or forecast errors.

Modules:
  A. Training-Window Recency x Ongoing Error Correction Interaction (GFS & Pure ERA5 strictly separated)
  B. Simplified Causal Similar-Day Forecaster (ISO-NE SOP-inspired, zero 2024 tuning)
  C. 2022-2025 Multi-Label Independent Event Taxonomy & Stratified Evaluation (Full Sample always retained)
  D. Three Real-World Mechanism Case Audits (2024-04-08 Eclipse, 2024-01-16 Heather & 2023-09-06 EEA2, 2024-07-08..09 Beryl)
  E. 28-Day Mean vs. Median Outlier Robustness & Exploratory Ex-Ante Conditional Safeguards
  F. Per-Station Spatial Weather Divergence & ERCOT Weather-Zone Historical Load Audit (2024)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "14")

import holidays as us_holidays_lib
import numpy as np
import pandas as pd
import yaml

from src.config import load_config, resolve_project_path
from src.evaluation.hourly_diagnostics import (
    apply_causal_error_correction,
    build_hourly_prediction_frame,
    evaluate_peak_and_overall,
    paired_peak_conditional_test,
    pivot_hourly_frame_2d,
    save_hourly_predictions,
)
from src.evaluation.metrics import compute_insample_seasonal_naive_mae
from src.evaluation.statistical_tests import diebold_mariano_test, paired_block_bootstrap_ci
from src.features.pipeline import (
    AuxWeatherMode,
    LoadHistoryMode,
    WeatherFeatureSpec,
    WeatherInfoMode,
)
from src.models.dhr_arima import HourwiseSARIMAXForecaster
from src.models.gbdt import DirectHistGBForecaster
from src.models.regularized_linear import (
    DirectRegularizedForecaster,
    tune_regularized_forecaster,
)
from src.models.similar_day import CausalSimilarDayForecaster
from src.splits.rolling_origin import (
    DayAheadDispatchSchedule,
    build_day_ahead_dispatch_schedule,
    slice_schedule_by_date,
)

LOCKED_ALPHA = {"ISNE": 0.01, "ERCO": 5.337}
LOCKED_SPEC = {"ISNE": WeatherFeatureSpec.SPLINE, "ERCO": WeatherFeatureSpec.QUADRATIC}
LOCKED_SARIMAX = {
    "ISNE": {"order": (2, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"},
    "ERCO": {"order": (1, 1, 1), "seasonal_order": (0, 0, 0, 7), "trend": "n"},
}
LOCKED_HISTGB = {
    "ISNE": {"loss": "absolute_error", "max_leaf_nodes": 31, "learning_rate": 0.03, "min_samples_leaf": 30, "l2_regularization": 5.0, "max_iter": 250},
    "ERCO": {"loss": "absolute_error", "max_leaf_nodes": 15, "learning_rate": 0.08, "min_samples_leaf": 15, "l2_regularization": 0.5, "max_iter": 150},
}


def _pivot_2d(frame: pd.DataFrame, dates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return pivot_hourly_frame_2d(frame, dates, hours_per_day=24)


def _paired_summary(
    frame_cand: pd.DataFrame,
    frame_ref: pd.DataFrame,
    dates: list[str],
    peak_q: float = 0.80,
) -> dict[str, Any]:
    yt_c, yp_c = _pivot_2d(frame_cand, dates)
    yt_r, yp_r = _pivot_2d(frame_ref, dates)
    np.testing.assert_allclose(yt_c, yt_r, rtol=0, atol=1e-6, equal_nan=True)
    d_mae_c = np.nanmean(np.abs(yp_c - yt_c), axis=1)
    d_mae_r = np.nanmean(np.abs(yp_r - yt_r), axis=1)
    dm = diebold_mariano_test(d_mae_c, d_mae_r, horizon_lag=1, hac_max_lag=6)
    bb = paired_block_bootstrap_ci(d_mae_c, d_mae_r, block_size=7, n_boot=2000, seed=42)
    pk20_u = paired_peak_conditional_test(yt_c, yp_c, yp_r, peak_quantile=peak_q, loss_type="under", block_size=7, n_boot=2000, seed=42)
    pk20_o = paired_peak_conditional_test(yt_c, yp_c, yp_r, peak_quantile=peak_q, loss_type="over", block_size=7, n_boot=2000, seed=42)
    pk5_u = paired_peak_conditional_test(yt_c, yp_c, yp_r, peak_quantile=0.95, loss_type="under", block_size=7, n_boot=2000, seed=42)
    return {
        "delta_mae_mw": round(float(dm["mean_diff"]), 2),
        "mae_ci95_low": round(float(bb["ci_low"]), 2),
        "mae_ci95_high": round(float(bb["ci_high"]), 2),
        "mae_hln_dm_p": round(float(dm["p_value"]), 4),
        "delta_peak20_under_mw": round(float(pk20_u["delta_peak_hour_mean_mw"]), 2),
        "peak20_under_ci95_low": round(float(pk20_u["boot_ci95_low_mw"]), 2),
        "peak20_under_ci95_high": round(float(pk20_u["boot_ci95_high_mw"]), 2),
        "peak20_under_boot_p": round(float(pk20_u["boot_p"]), 4),
        "delta_peak20_over_mw": round(float(pk20_o["delta_peak_hour_mean_mw"]), 2),
        "peak20_over_boot_p": round(float(pk20_o["boot_p"]), 4),
        "delta_peak5_under_mw": round(float(pk5_u["delta_peak_hour_mean_mw"]), 2),
        "peak5_under_boot_p": round(float(pk5_u["boot_p"]), 4),
    }


def _eval_frame_on_dates(
    frame: pd.DataFrame,
    dates: list[str],
    insample_naive_mae: float,
    peak_q: float = 0.80,
) -> dict[str, Any]:
    yt, yp = _pivot_2d(frame, dates)
    m = evaluate_peak_and_overall(yt, yp, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q)
    return {
        "n_days": len(dates),
        "n_valid_hours": int(m["n_valid_hours"]),
        "overall_mae_mw": round(float(m["mae"]), 2),
        "overall_rmse_mw": round(float(m["rmse"]), 2),
        "overall_bias_mw": round(float(m["bias"]), 2),
        "resid_centered_std_mw": round(float(np.nanstd(yp - yt)), 2),
        "overall_over_mean_mw": round(float(m["overall_over_mean_mw"]), 2),
        "peak20_mae_mw": round(float(m["peak20_mae_mw"]), 2),
        "peak20_under_mean_mw": round(float(m["peak20_under_mean_mw"]), 2),
        "peak20_over_mean_mw": round(float(m["peak20_over_mean_mw"]), 2),
        "peak20_under_rate_pct": round(float(m["peak20_under_rate_pct"]), 2),
        "peak5_mae_mw": round(float(m["peak5_mae_mw"]), 2),
        "peak5_under_mean_mw": round(float(m["peak5_under_mean_mw"]), 2),
        "peak1_mae_mw": round(float(m["peak1_mae_mw"]), 2),
        "peak1_under_mean_mw": round(float(m["peak1_under_mean_mw"]), 2),
    }


def _filter_schedule_excluding_dates(
    sched: DayAheadDispatchSchedule,
    exclude_start: str,
    exclude_end: str,
) -> DayAheadDispatchSchedule:
    keep = np.array([(d < exclude_start) or (d > exclude_end) for d in sched.target_dates], dtype=bool)
    return DayAheadDispatchSchedule(
        target_dates=[d for d, k in zip(sched.target_dates, keep) if k],
        dispatch_indices=sched.dispatch_indices[keep],
        load_avail_indices=sched.load_avail_indices[keep],
        target_indices_2d=sched.target_indices_2d[keep],
        local_dispatch_hour=sched.local_dispatch_hour,
        load_pub_buffer_hours=sched.load_pub_buffer_hours,
        skipped_dst_or_partial_dates=sched.skipped_dst_or_partial_dates,
    )


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w) / np.sum(w)
    idx = int(np.searchsorted(cw, 0.5))
    return float(v[min(idx, len(v) - 1)])


def _apply_exploratory_ex_ante_safeguard(
    hourly_pred_df: pd.DataFrame,
    mode: str,
    load_pub_buffer_hours: int = 2,
) -> pd.DataFrame:
    """Strictly causal exploratory ex-ante conditional safeguards (2024 dev diagnostics only).

    Every trigger uses ONLY information known at D-1 10:00 dispatch:
      - GFS forecast daily mean temperature for day D (`gfs_forecast_temp_c`) vs. the 28
        reference complete days' GFS daily mean temperatures (`d <= D-2`);
      - Calendar `is_holiday` for day D.
    """
    df = hourly_pred_df.copy().reset_index(drop=True)
    n = len(df)
    target_utc = pd.to_datetime(df["target_utc"], utc=True).to_numpy(dtype="datetime64[ns]")
    dispatch_utc = pd.to_datetime(df["dispatch_utc"], utc=True).to_numpy(dtype="datetime64[ns]")
    avail_utc = dispatch_utc - np.timedelta64(int(load_pub_buffer_hours) + 1, "h")
    local_dates_str = df["local_date"].astype(str).to_numpy()
    local_hours = df["local_hour"].to_numpy(dtype=int)
    y_true = df["y_true_mw"].to_numpy(dtype=float)
    y_pred = df["y_pred_mw"].to_numpy(dtype=float)
    gfs_t = df["gfs_forecast_temp_c"].to_numpy(dtype=float)
    is_hol = df["is_holiday"].to_numpy(dtype=int)
    realized_resid = y_true - y_pred

    unique_dates = sorted(set(local_dates_str.tolist()))
    date_to_rows: dict[str, np.ndarray] = {}
    comp_dt, comp_max_utc, comp_resid, comp_tmean = [], [], [], []
    for d_str in unique_dates:
        r_idx = np.where(local_dates_str == d_str)[0]
        r_idx = r_idx[np.argsort(local_hours[r_idx])]
        date_to_rows[d_str] = r_idx
        if len(r_idx) == 24 and np.array_equal(local_hours[r_idx], np.arange(24)):
            e_24 = realized_resid[r_idx]
            if np.all(np.isfinite(e_24)) and np.all(np.isfinite(gfs_t[r_idx])):
                comp_dt.append(np.datetime64(d_str, "D"))
                comp_max_utc.append(target_utc[r_idx].max())
                comp_resid.append(e_24)
                comp_tmean.append(float(np.mean(gfs_t[r_idx])))

    comp_dt_arr = np.asarray(comp_dt, dtype="datetime64[D]")
    comp_max_utc_arr = np.asarray(comp_max_utc, dtype="datetime64[ns]")
    comp_resid_mat = np.vstack(comp_resid)
    comp_tmean_arr = np.asarray(comp_tmean, dtype=float)

    corr_arr = np.full(n, np.nan, dtype=float)
    triggered_arr = np.zeros(n, dtype=int)

    for d_str, r_idx in date_to_rows.items():
        d_dt = np.datetime64(d_str, "D")
        min_av_utc = avail_utc[r_idx].min()
        elig = np.where((comp_dt_arr <= (d_dt - np.timedelta64(2, "D"))) & (comp_max_utc_arr <= min_av_utc))[0]
        if len(elig) < 28:
            continue
        sel = elig[-28:]
        t_D = float(np.mean(gfs_t[r_idx]))
        t_ref = comp_tmean_arr[sel]
        t_ref_mean = float(np.mean(t_ref))
        hol_D = int(is_hol[r_idx[0]])

        base_med = np.median(comp_resid_mat[sel], axis=0)
        if mode == "S1a_tempdrop4_half":
            if (t_D - t_ref_mean) <= -4.0:
                c_vec = np.where(base_med > 0.0, 0.5 * base_med, base_med)
                triggered_arr[r_idx] = 1
            else:
                c_vec = base_med
        elif mode == "S1b_tempdrop4_mute":
            if (t_D - t_ref_mean) <= -4.0:
                c_vec = np.where(base_med > 0.0, 0.0, base_med)
                triggered_arr[r_idx] = 1
            else:
                c_vec = base_med
        elif mode == "S2_temp_weighted_28d":
            w = np.exp(-np.abs(t_ref - t_D) / 4.0)
            c_vec = np.array([_weighted_median(comp_resid_mat[sel, h], w) for h in range(24)], dtype=float)
            triggered_arr[r_idx] = 1
        elif mode == "S3_holiday_mute_pos":
            if hol_D == 1:
                c_vec = np.where(base_med > 0.0, 0.0, base_med)
                triggered_arr[r_idx] = 1
            else:
                c_vec = base_med
        else:
            raise ValueError(f"Unknown safeguard mode: {mode}")

        corr_arr[r_idx] = c_vec[local_hours[r_idx]]

    new_pred = y_pred + corr_arr
    new_err = new_pred - y_true
    df["correction_mw"] = np.round(corr_arr, 2)
    df["safeguard_triggered"] = triggered_arr
    df["y_pred_mw"] = np.round(new_pred, 2)
    df["signed_error_mw"] = np.round(new_err, 2)
    df["abs_error_mw"] = np.round(np.abs(new_err), 2)
    return df


def _parse_ercot_2024_zones(raw_path: Path) -> pd.DataFrame:
    """Parse official ERCOT Native_Load_2024.xlsx CSV (`Hour Ending` 01:00..24:00 CST/CDT -> local_date, local_hour)."""
    df = pd.read_csv(raw_path)
    he = df["Hour Ending"].astype(str).str.strip()
    is_dst_repeat = he.str.contains("DST", case=False, na=False)
    he_clean = he.str.replace(" DST", "", case=False, regex=False).str.strip()
    parts = he_clean.str.split(" ", expand=True)
    d_dt = pd.to_datetime(parts[0], format="%m/%d/%Y")
    hr_end = parts[1].str.split(":", expand=True)[0].astype(int)
    df["local_date"] = d_dt.dt.strftime("%Y-%m-%d")
    df["local_hour"] = hr_end - 1  # Hour Ending 01:00 -> [00:00, 01:00) local_hour=0; 24:00 -> local_hour=23
    df["is_dst_repeat"] = is_dst_repeat.astype(int)
    for col in ["COAST", "EAST", "FWEST", "NORTH", "NCENT", "SOUTH", "SCENT", "WEST", "ERCOT"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def run_station35(config_path: str | Path | None = None) -> Path:
    cfg = load_config(config_path)
    proc_dir = resolve_project_path(cfg["data"]["processed_dir"])
    raw_dir = resolve_project_path(cfg["data"]["raw_dir"])
    s3_hourly_dir = resolve_project_path("results/station3/hourly_predictions")
    out_dir = resolve_project_path("results/station35")
    hourly_dir = out_dir / "hourly_predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    hourly_dir.mkdir(parents=True, exist_ok=True)

    peak_q = float(cfg["tasks"]["hourly"]["peak_load_quantile"])
    nwp_lag = int(cfg["dispatch"]["nwp_delivery_lag_hours"])
    pub_buf = int(cfg["dispatch"]["load_publication_buffer_hours"])

    with resolve_project_path("configs/official_events_2022_2025.yaml").open("r", encoding="utf-8") as f:
        events_cfg = yaml.safe_load(f)

    summary: dict[str, Any] = {
        "protocol_note": (
            "Station 3.5 empirical bridge on <=2024 data (2025 load & forecast errors 100% SEALED). "
            "Includes: (A) GFS & Pure ERA5 training-window recency x 28d correction interaction, "
            "(B) simplified causal Similar-Day forecaster, (C) multi-label 2022-2025 independent event taxonomy, "
            "(D) Eclipse/Heather-EEA2/Beryl mechanism audits, (E) 28d mean vs median robustness + exploratory "
            "ex-ante safeguards, and (F) per-station spatial weather & ERCOT 2024 weather-zone load audit."
        )
    }

    # Pre-load <=2024 hourly data ONLY (explicitly slice local_year <= 2024 so 2025 load is NEVER touched!)
    grid_dfs: dict[str, pd.DataFrame] = {}
    grid_splits: dict[str, Any] = {}
    grid_naive_mae: dict[str, float] = {}
    mar_dec_dates_by_grid: dict[str, list[str]] = {}

    for grid in ("ISNE", "ERCO"):
        df_full = pd.read_csv(proc_dir / f"{grid.lower()}_hourly_2021_2025.csv")
        # HARD SEAL: slice strictly <= 2024 before ANY computation!
        df = df_full[df_full["local_year"] <= 2024].copy().reset_index(drop=True)
        assert int(df["local_year"].max()) == 2024, "2025 seal violation!"
        grid_dfs[grid] = df
        # Build schedules on <=2024 dataframe directly
        full_sched = build_day_ahead_dispatch_schedule(
            df, local_dispatch_hour=10, load_pub_buffer_hours=pub_buf, min_history_hours=360
        )
        gfs_ok_mask = np.array(
            [
                np.all(np.isfinite(df["fcst_temp_d1_c"].to_numpy(dtype=float)[row]))
                and np.all(np.isfinite(df["fcst_temp_d2_c"].to_numpy(dtype=float)[row]))
                for row in full_sched.target_indices_2d
            ],
            dtype=bool,
        )
        gfs_sched = DayAheadDispatchSchedule(
            target_dates=[d for d, ok in zip(full_sched.target_dates, gfs_ok_mask) if ok],
            dispatch_indices=full_sched.dispatch_indices[gfs_ok_mask],
            load_avail_indices=full_sched.load_avail_indices[gfs_ok_mask],
            target_indices_2d=full_sched.target_indices_2d[gfs_ok_mask],
            local_dispatch_hour=full_sched.local_dispatch_hour,
            load_pub_buffer_hours=full_sched.load_pub_buffer_hours,
            skipped_dst_or_partial_dates=full_sched.skipped_dst_or_partial_dates,
        )
        dev_train = slice_schedule_by_date(gfs_sched, "2022-01-01", "2023-12-31")
        dev_eval = slice_schedule_by_date(gfs_sched, "2024-02-01", "2024-12-31")
        sub_train = slice_schedule_by_date(gfs_sched, "2022-01-01", "2023-06-29")
        sub_tune = slice_schedule_by_date(gfs_sched, "2023-07-01", "2023-12-31")
        grid_splits[grid] = {
            "full_sched_era5": full_sched,
            "gfs_sched": gfs_sched,
            "dev_train": dev_train,
            "dev_eval": dev_eval,
            "sub_train": sub_train,
            "sub_tune": sub_tune,
        }
        train_slice = df.iloc[: int(dev_train.target_indices_2d[-1, -1]) + 1]
        grid_naive_mae[grid] = compute_insample_seasonal_naive_mae(
            train_slice["load_mw"].to_numpy(dtype=float), seasonal_period=168
        )
        mar_dec_dates_by_grid[grid] = [d for d in dev_eval.target_dates if d >= "2024-03-01"]
        print(
            f"[Station3.5] {grid}: dev_train={len(dev_train)}d, dev_eval={len(dev_eval)}d, "
            f"MarDec={len(mar_dec_dates_by_grid[grid])}d (2025 SEALED)"
        )

    # =========================================================================
    # MODULE A: Training-Window Recency x Ongoing Error Correction Interaction
    # =========================================================================
    print("\n=== Module A: Training-Window Recency x Error Correction (GFS & ERA5 Separated) ===")
    recency_rows: list[dict[str, Any]] = []
    recency_sig_rows: list[dict[str, Any]] = []
    recency_diag_payload: dict[str, Any] = {}

    for grid in ("ISNE", "ERCO"):
        df = grid_dfs[grid]
        sp = grid_splits[grid]
        dev_eval = sp["dev_eval"]
        mar_dec = mar_dec_dates_by_grid[grid]
        spec = LOCKED_SPEC[grid]
        alpha_locked = LOCKED_ALPHA[grid]

        # --- A1: Strictly GFS Forecast Regime (identical GFS + 5d-lag ERA5 aux) ---
        gfs_windows = [
            ("2022_only", slice_schedule_by_date(sp["gfs_sched"], "2022-01-01", "2022-12-31")),
            ("2023_only", slice_schedule_by_date(sp["gfs_sched"], "2023-01-01", "2023-12-31")),
            ("2022_2023_2y", sp["dev_train"]),
        ]
        gfs_frames_by_model: dict[str, dict[str, tuple[pd.DataFrame, pd.DataFrame]]] = {}

        for m_name in ("Ridge_LockedAlpha", "Ridge_RetunedAlpha", "HistGB_Locked", "SARIMAX_Locked"):
            gfs_frames_by_model[m_name] = {}
            for w_label, tr_s in gfs_windows:
                if m_name == "Ridge_LockedAlpha":
                    model = DirectRegularizedForecaster(
                        penalty="ridge",
                        alpha=alpha_locked,
                        include_calendar=True,
                        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
                        aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
                        weather_feature_spec=spec,
                        load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
                    ).fit(df, tr_s)
                    hp_note = f"alpha={alpha_locked}"
                elif m_name == "Ridge_RetunedAlpha":
                    # Inner chronological 80/20 split strictly within tr_s (1-day seam gap)
                    n_tr = len(tr_s)
                    cut = int(n_tr * 0.80)
                    in_tr = slice_schedule_by_date(tr_s, tr_s.target_dates[0], tr_s.target_dates[cut - 2])
                    in_va = slice_schedule_by_date(tr_s, tr_s.target_dates[cut], tr_s.target_dates[-1])
                    tr_res = tune_regularized_forecaster(
                        df, in_tr, in_va, penalty="ridge", n_trials=12,
                        include_calendar=True,
                        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
                        aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
                        weather_feature_spec=spec,
                        load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
                    )
                    model = DirectRegularizedForecaster(
                        penalty="ridge",
                        alpha=tr_res.best_alpha,
                        include_calendar=True,
                        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
                        aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
                        weather_feature_spec=spec,
                        load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
                    ).fit(df, tr_s)
                    hp_note = f"retuned_alpha={tr_res.best_alpha:.4g}"
                elif m_name == "HistGB_Locked":
                    model = DirectHistGBForecaster(
                        gbdt_params=LOCKED_HISTGB[grid],
                        include_calendar=True,
                        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
                        aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
                        weather_feature_spec=spec,
                        load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
                        seed=42,
                    ).fit(df, tr_s)
                    hp_note = "locked_histgb"
                else:
                    model = HourwiseSARIMAXForecaster(
                        sarimax_spec=LOCKED_SARIMAX[grid],
                        maxiter=50,
                        gls_max_iter=15,
                        estimator_mode="fgls",
                        include_calendar=True,
                        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
                        aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
                        weather_feature_spec=spec,
                    ).fit(df, tr_s)
                    cs = model.convergence_summary_
                    hp_note = f"outer={cs['n_outer_converged']}/24,inner={cs['n_inner_final_converged']}/24"

                yp_2d, _ = model.predict_schedule(df, dev_eval)
                fr_none = build_hourly_prediction_frame(
                    df, dev_eval, yp_2d, grid=grid, model_id=f"{m_name}_{w_label}",
                    info_tier="GFS_TierC", nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q
                )
                fr_28d = apply_causal_error_correction(fr_none, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
                gfs_frames_by_model[m_name][w_label] = (fr_none, fr_28d)

                for corr_rule, fr in (("none", fr_none), ("median_28d_complete", fr_28d)):
                    ev = _eval_frame_on_dates(fr, mar_dec, grid_naive_mae[grid], peak_q=peak_q)
                    recency_rows.append(
                        {
                            "grid": grid,
                            "info_regime": "GFS_Forecast_TierC",
                            "model_id": m_name,
                            "train_window": w_label,
                            "n_train_days": len(tr_s),
                            "correction_rule": corr_rule,
                            "eval_window": "MarDec_304d",
                            "note": hp_note,
                            **ev,
                        }
                    )
                    if corr_rule == "none":
                        ev333 = _eval_frame_on_dates(fr, dev_eval.target_dates, grid_naive_mae[grid], peak_q=peak_q)
                        recency_rows.append(
                            {
                                "grid": grid,
                                "info_regime": "GFS_Forecast_TierC",
                                "model_id": m_name,
                                "train_window": w_label,
                                "n_train_days": len(tr_s),
                                "correction_rule": "none",
                                "eval_window": "FebDec_333d",
                                "note": hp_note,
                                **ev333,
                            }
                        )
                print(
                    f"  [GFS] {grid} {m_name:18s} {w_label:12s} ({len(tr_s)}d): "
                    f"none={_eval_frame_on_dates(fr_none, mar_dec, grid_naive_mae[grid])['overall_mae_mw']:.2f} -> "
                    f"28d={_eval_frame_on_dates(fr_28d, mar_dec, grid_naive_mae[grid])['overall_mae_mw']:.2f} MW"
                )

            # Paired significance: 2022_2023_2y vs 2023_only BEFORE and AFTER 28d correction
            for corr_idx, corr_lbl in ((0, "none"), (1, "median_28d_complete")):
                st = _paired_summary(
                    gfs_frames_by_model[m_name]["2022_2023_2y"][corr_idx],
                    gfs_frames_by_model[m_name]["2023_only"][corr_idx],
                    mar_dec,
                    peak_q=peak_q,
                )
                recency_sig_rows.append(
                    {
                        "grid": grid,
                        "info_regime": "GFS_Forecast_TierC",
                        "model_id": m_name,
                        "comparison": f"2022_2023_2y vs 2023_only ({corr_lbl})",
                        "eval_window": "MarDec_304d",
                        **st,
                    }
                )
            # Also 28d vs none within 2023_only and 2022_2023_2y
            for w_lbl in ("2023_only", "2022_2023_2y"):
                st_c = _paired_summary(
                    gfs_frames_by_model[m_name][w_lbl][1],
                    gfs_frames_by_model[m_name][w_lbl][0],
                    mar_dec,
                    peak_q=peak_q,
                )
                recency_sig_rows.append(
                    {
                        "grid": grid,
                        "info_regime": "GFS_Forecast_TierC",
                        "model_id": m_name,
                        "comparison": f"{w_lbl}: median_28d vs none",
                        "eval_window": "MarDec_304d",
                        **st_c,
                    }
                )

        # Mechanism decomposition on Ridge_LockedAlpha (2022_2023_2y vs 2023_only) by month & GFS temp bin
        fr23_none, fr23_28d = gfs_frames_by_model["Ridge_LockedAlpha"]["2023_only"]
        fr2y_none, fr2y_28d = gfs_frames_by_model["Ridge_LockedAlpha"]["2022_2023_2y"]
        sub23_n = fr23_none[fr23_none["local_date"].isin(mar_dec)].copy()
        sub23_c = fr23_28d[fr23_28d["local_date"].isin(mar_dec)].copy()
        sub2y_n = fr2y_none[fr2y_none["local_date"].isin(mar_dec)].copy()
        sub2y_c = fr2y_28d[fr2y_28d["local_date"].isin(mar_dec)].copy()

        # By month
        monthly_decomp = []
        for ym in sorted(sub2y_n["local_date"].str[:7].unique()):
            m23_n = sub23_n[sub23_n["local_date"].str.startswith(ym)]
            m23_c = sub23_c[sub23_c["local_date"].str.startswith(ym)]
            m2y_n = sub2y_n[sub2y_n["local_date"].str.startswith(ym)]
            m2y_c = sub2y_c[sub2y_c["local_date"].str.startswith(ym)]
            monthly_decomp.append(
                {
                    "month": ym,
                    "mae_2023_none": round(float(m23_n["abs_error_mw"].mean()), 1),
                    "mae_2y_none": round(float(m2y_n["abs_error_mw"].mean()), 1),
                    "bias_2023_none": round(float(m23_n["signed_error_mw"].mean()), 1),
                    "bias_2y_none": round(float(m2y_n["signed_error_mw"].mean()), 1),
                    "std_2023_none": round(float(m23_n["signed_error_mw"].std()), 1),
                    "std_2y_none": round(float(m2y_n["signed_error_mw"].std()), 1),
                    "mae_2023_28d": round(float(m23_c["abs_error_mw"].mean()), 1),
                    "mae_2y_28d": round(float(m2y_c["abs_error_mw"].mean()), 1),
                    "delta_2y_minus_2023_28d": round(float(m2y_c["abs_error_mw"].mean() - m23_c["abs_error_mw"].mean()), 1),
                }
            )
        # By GFS temperature bin
        bins = [-50, 10, 18, 25, 32, 60] if grid == "ERCO" else [-50, 0, 10, 20, 26, 60]
        labels = [f"({bins[i]},{bins[i+1]}]" for i in range(len(bins) - 1)]
        temp_decomp = []
        t_cat = pd.cut(sub2y_n["gfs_forecast_temp_c"], bins=bins, labels=labels)
        for lbl in labels:
            mask = (t_cat == lbl).to_numpy()
            if int(mask.sum()) == 0:
                continue
            temp_decomp.append(
                {
                    "gfs_temp_bin_c": lbl,
                    "n_hours": int(mask.sum()),
                    "mae_2023_none": round(float(sub23_n.loc[mask, "abs_error_mw"].mean()), 1),
                    "mae_2y_none": round(float(sub2y_n.loc[mask, "abs_error_mw"].mean()), 1),
                    "std_2023_none": round(float(sub23_n.loc[mask, "signed_error_mw"].std()), 1),
                    "std_2y_none": round(float(sub2y_n.loc[mask, "signed_error_mw"].std()), 1),
                    "mae_2023_28d": round(float(sub23_c.loc[mask, "abs_error_mw"].mean()), 1),
                    "mae_2y_28d": round(float(sub2y_c.loc[mask, "abs_error_mw"].mean()), 1),
                    "delta_2y_minus_2023_28d": round(float(sub2y_c.loc[mask, "abs_error_mw"].mean() - sub23_c.loc[mask, "abs_error_mw"].mean()), 1),
                }
            )
        recency_diag_payload[grid] = {"monthly_decomp": monthly_decomp, "temp_bin_decomp": temp_decomp}

        # --- A2: Strictly Pure ERA5 Regime (separated from GFS; 1y vs 2y vs 3y under identical ERA5 info) ---
        era5_sched = sp["full_sched_era5"]
        era5_2021 = slice_schedule_by_date(era5_sched, "2021-01-17", "2021-12-31")
        era5_2021_no_uri = _filter_schedule_excluding_dates(era5_2021, "2021-02-12", "2021-02-22")
        era5_2022 = slice_schedule_by_date(era5_sched, "2022-01-01", "2022-12-31")
        era5_2023 = slice_schedule_by_date(era5_sched, "2023-01-01", "2023-12-31")
        era5_2y = slice_schedule_by_date(era5_sched, "2022-01-01", "2023-12-31")
        era5_3y = slice_schedule_by_date(era5_sched, "2021-01-17", "2023-12-31")
        era5_3y_no_uri = _filter_schedule_excluding_dates(era5_3y, "2021-02-12", "2021-02-22")

        era5_windows = [
            ("2021_only", era5_2021),
            ("2022_only", era5_2022),
            ("2023_only", era5_2023),
            ("2022_2023_2y", era5_2y),
            ("2021_2023_3y", era5_3y),
        ]
        if grid == "ERCO":
            era5_windows.extend([("2021_only_no_uri", era5_2021_no_uri), ("2021_2023_3y_no_uri", era5_3y_no_uri)])

        for era5_mode, era5_aux, regime_tag in (
            (WeatherInfoMode.HIST_ERA5_5D, AuxWeatherMode.ERA5_5D_LAG, "Pure_ERA5_5dLag"),
            (WeatherInfoMode.ORACLE_REALIZED_ERA5, AuxWeatherMode.EXPOST_ERA5, "Pure_ERA5_RealizedCurve"),
        ):
            era5_frames: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
            for w_label, tr_s in era5_windows:
                m = DirectRegularizedForecaster(
                    penalty="ridge",
                    alpha=alpha_locked,
                    include_calendar=True,
                    weather_info_mode=era5_mode,
                    aux_weather_mode=era5_aux,
                    weather_feature_spec=spec,
                    load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
                ).fit(df, tr_s)
                yp_2d, _ = m.predict_schedule(df, dev_eval)
                fr_n = build_hourly_prediction_frame(
                    df, dev_eval, yp_2d, grid=grid, model_id=f"Ridge_{regime_tag}_{w_label}",
                    info_tier=regime_tag, nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q
                )
                fr_c = apply_causal_error_correction(fr_n, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
                era5_frames[w_label] = (fr_n, fr_c)
                for corr_rule, fr in (("none", fr_n), ("median_28d_complete", fr_c)):
                    ev = _eval_frame_on_dates(fr, mar_dec, grid_naive_mae[grid], peak_q=peak_q)
                    recency_rows.append(
                        {
                            "grid": grid,
                            "info_regime": regime_tag,
                            "model_id": "Ridge_LockedAlpha",
                            "train_window": w_label,
                            "n_train_days": len(tr_s),
                            "correction_rule": corr_rule,
                            "eval_window": "MarDec_304d",
                            "note": f"alpha={alpha_locked}",
                            **ev,
                        }
                    )
            # Paired test: 2022_2023_2y vs 2023_only and 2021_2023_3y vs 2022_2023_2y
            for cand_w, ref_w in (("2022_2023_2y", "2023_only"), ("2021_2023_3y", "2022_2023_2y")):
                for ci, clbl in ((0, "none"), (1, "median_28d_complete")):
                    st = _paired_summary(era5_frames[cand_w][ci], era5_frames[ref_w][ci], mar_dec, peak_q=peak_q)
                    recency_sig_rows.append(
                        {
                            "grid": grid,
                            "info_regime": regime_tag,
                            "model_id": "Ridge_LockedAlpha",
                            "comparison": f"{cand_w} vs {ref_w} ({clbl})",
                            "eval_window": "MarDec_304d",
                            **st,
                        }
                    )

    pd.DataFrame(recency_rows).to_csv(out_dir / "exp35a_training_recency_interaction.csv", index=False)
    pd.DataFrame(recency_sig_rows).to_csv(out_dir / "exp35a_training_recency_sig.csv", index=False)
    summary["module_a_recency_diagnostics"] = recency_diag_payload

    # =========================================================================
    # MODULE B: Simplified Causal Similar-Day Forecaster (ISO-NE SOP-Inspired)
    # =========================================================================
    print("\n=== Module B: Simplified Causal Similar-Day Forecaster ===")
    sday_rows: list[dict[str, Any]] = []
    sday_sig_rows: list[dict[str, Any]] = []
    sday_frames_exp: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    sday_diag_summary: dict[str, Any] = {}

    for grid in ("ISNE", "ERCO"):
        df = grid_dfs[grid]
        sp = grid_splits[grid]
        dev_train = sp["dev_train"]
        dev_eval = sp["dev_eval"]
        full_gfs_causal = slice_schedule_by_date(sp["gfs_sched"], "2022-01-01", "2024-12-31")
        mar_dec = mar_dec_dates_by_grid[grid]

        # Load frozen Station 3 comparators
        ridge_fr = pd.read_csv(s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__ridge_compact_2024.csv")
        sarimax_fr = pd.read_csv(s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__sarimax_dynamicreg_2024.csv")
        lstm_fr = pd.read_csv(s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__lstm_723d_fullrefit_3seedens_2024.csv")
        ridge_28d = apply_causal_error_correction(ridge_fr, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
        sarimax_28d = apply_causal_error_correction(sarimax_fr, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
        lstm_28d = apply_causal_error_correction(lstm_fr, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)

        for lib_mode, use_exp in (("ExpandingLib_K5", True), ("FixedTrainLib_K5", False)):
            sd = CausalSimilarDayForecaster(
                k_neighbors=5,
                seasonal_window_days=45,
                load_pub_buffer_hours=pub_buf,
                nwp_delivery_lag_hours=nwp_lag,
                use_expanding_library=use_exp,
            ).fit(df, dev_train)
            yp_2d, _ = sd.predict_schedule(df, dev_eval, full_causal_schedule=full_gfs_causal if use_exp else None)
            fr_none = build_hourly_prediction_frame(
                df, dev_eval, yp_2d, grid=grid, model_id=f"SimilarDay_{lib_mode}",
                info_tier="TierC_GFS_TempOnly", nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q
            )
            fr_28d = apply_causal_error_correction(fr_none, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
            if use_exp:
                sday_frames_exp[grid] = (fr_none, fr_28d)
                save_hourly_predictions(fr_none, hourly_dir, f"{grid.lower()}__similarday_expanding_k5_2024.csv")
                diag_df = pd.DataFrame(sd.last_diagnostics_)
                diag_df.to_csv(out_dir / f"{grid.lower()}_similarday_diagnostics_2024.csv", index=False)
                sday_diag_summary[grid] = {
                    "fallback_tier_counts": {int(k): int(v) for k, v in diag_df["fallback_tier"].value_counts().sort_index().items()},
                    "holiday_tier_counts": {int(k): int(v) for k, v in diag_df[diag_df["day_type"] == "HOLIDAY"]["fallback_tier"].value_counts().sort_index().items()},
                    "mean_dist_c": round(float(diag_df["mean_dist_c"].mean()), 3),
                }

            for corr_rule, fr in (("none", fr_none), ("median_28d_complete", fr_28d)):
                ev = _eval_frame_on_dates(fr, mar_dec, grid_naive_mae[grid], peak_q=peak_q)
                sday_rows.append({"grid": grid, "model_id": f"SimilarDay_{lib_mode}", "correction_rule": corr_rule, "eval_window": "MarDec_304d", **ev})
            ev333 = _eval_frame_on_dates(fr_none, dev_eval.target_dates, grid_naive_mae[grid], peak_q=peak_q)
            sday_rows.append({"grid": grid, "model_id": f"SimilarDay_{lib_mode}", "correction_rule": "none", "eval_window": "FebDec_333d", **ev333})

        # Paired tests for primary ExpandingLib_K5 vs Ridge, SARIMAX, LSTM
        sd_n, sd_c = sday_frames_exp[grid]
        for label, cand_fr, ref_fr in (
            ("SimilarDay(28d) vs SimilarDay(none)", sd_c, sd_n),
            ("SimilarDay(none) vs Ridge(none)", sd_n, ridge_fr),
            ("SimilarDay(28d) vs Ridge(28d)", sd_c, ridge_28d),
            ("SimilarDay(28d) vs SARIMAX(none)", sd_c, sarimax_fr),
            ("SimilarDay(28d) vs SARIMAX(28d)", sd_c, sarimax_28d),
            ("SimilarDay(28d) vs LSTM_3SeedEns(28d)", sd_c, lstm_28d),
        ):
            st = _paired_summary(cand_fr, ref_fr, mar_dec, peak_q=peak_q)
            sday_sig_rows.append({"grid": grid, "comparison": label, "eval_window": "MarDec_304d", **st})
        print(
            f"  [SimilarDay] {grid}: Expanding_K5 none={_eval_frame_on_dates(sd_n, mar_dec, grid_naive_mae[grid])['overall_mae_mw']:.2f} -> "
            f"28d={_eval_frame_on_dates(sd_c, mar_dec, grid_naive_mae[grid])['overall_mae_mw']:.2f} MW | tiers={sday_diag_summary[grid]['fallback_tier_counts']}"
        )

    pd.DataFrame(sday_rows).to_csv(out_dir / "exp35b_similarday_comparison.csv", index=False)
    pd.DataFrame(sday_sig_rows).to_csv(out_dir / "exp35b_similarday_sig.csv", index=False)
    summary["module_b_similarday_diagnostics"] = sday_diag_summary

    # =========================================================================
    # MODULE C: 2022–2025 Multi-Label Independent Event Taxonomy & Stratified Eval
    # =========================================================================
    print("\n=== Module C: Multi-Label Event Taxonomy & Stratified Evaluation ===")
    # Pre-register 2025 calendar/event counts strictly from external calendar + YAML (ZERO 2025 load access!)
    us_hols_all = us_holidays_lib.country_holidays("US", years=[2022, 2023, 2024, 2025])
    major_hol_keywords = ("New Year", "Memorial", "Independence", "Labor", "Thanksgiving", "Christmas")
    bridge_dates: set[str] = set()
    for h_dt, h_name in us_hols_all.items():
        if any(k in h_name for k in major_hol_keywords):
            bridge_dates.add((pd.Timestamp(h_dt) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
            bridge_dates.add((pd.Timestamp(h_dt) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))

    event_catalog_rows: list[dict[str, Any]] = []
    stratified_rows: list[dict[str, Any]] = []
    pre_reg_2025_counts: dict[str, Any] = {}

    for grid in ("ISNE", "ERCO"):
        df = grid_dfs[grid]
        sp = grid_splits[grid]
        dev_train = sp["dev_train"]
        dev_eval = sp["dev_eval"]
        mar_dec = mar_dec_dates_by_grid[grid]

        # Ex-ante GFS forecast extreme temperature thresholds computed STRICTLY from 2022–2023 dev_train
        tr_t_max = [float(np.max(df["fcst_temp_d2_c"].to_numpy(dtype=float)[row])) for row in dev_train.target_indices_2d]
        tr_t_min = [float(np.min(df["fcst_temp_d2_c"].to_numpy(dtype=float)[row])) for row in dev_train.target_indices_2d]
        gfs_hot_p95 = float(np.quantile(tr_t_max, 0.95))
        gfs_cold_p05 = float(np.quantile(tr_t_min, 0.05))

        # Map official YAML events for this grid
        official_by_date: dict[str, list[dict[str, Any]]] = {}
        for ev in events_cfg["official_events"]:
            if ev["grid"] != grid:
                continue
            for dt in pd.date_range(ev["start_date"], ev["end_date"], freq="D"):
                ds = dt.strftime("%Y-%m-%d")
                official_by_date.setdefault(ds, []).append(ev)

        # Build multi-label tag table for 2024 MarDec_304d
        eval_t_by_date = {}
        for i, ds in enumerate(dev_eval.target_dates):
            t_vec = df["fcst_temp_d2_c"].to_numpy(dtype=float)[dev_eval.target_indices_2d[i]]
            eval_t_by_date[ds] = (float(np.max(t_vec)), float(np.min(t_vec)))

        date_tags: dict[str, dict[str, int]] = {}
        for ds in mar_dec:
            dt_obj = pd.Timestamp(ds).date()
            is_fed_hol = int(dt_obj in us_hols_all)
            is_bridge = int((ds in bridge_dates) and (is_fed_hol == 0))
            tmax_d, tmin_d = eval_t_by_date[ds]
            is_gfs_ext_hot = int(tmax_d >= gfs_hot_p95)
            is_gfs_ext_cold = int(tmin_d <= gfs_cold_p05)
            off_list = official_by_date.get(ds, [])
            off_labels = {lbl for ev in off_list for lbl in ev["labels"]}

            lbl_pred = int((is_fed_hol == 1) or (is_bridge == 1) or ("predictable_special_events" in off_labels))
            lbl_ext = int((is_gfs_ext_hot == 1) or (is_gfs_ext_cold == 1) or ("extreme_weather_and_demand_response" in off_labels))
            lbl_out = int("sudden_supply_and_outage_shocks" in off_labels)
            lbl_routine = int((lbl_pred == 0) and (lbl_ext == 0) and (lbl_out == 0))

            date_tags[ds] = {
                "routine_only": lbl_routine,
                "predictable_special": lbl_pred,
                "extreme_weather_or_dr": lbl_ext,
                "sudden_outage_shock": lbl_out,
                "ex_ante_gfs_extreme_only": int((is_gfs_ext_hot == 1) or (is_gfs_ext_cold == 1)),
                "ex_ante_fed_holiday_only": is_fed_hol,
                "overlap_pred_and_ext": int((lbl_pred == 1) and (lbl_ext == 1)),
            }
            event_catalog_rows.append(
                {
                    "grid": grid,
                    "local_date": ds,
                    "is_fed_holiday": is_fed_hol,
                    "is_holiday_bridge": is_bridge,
                    "is_gfs_hot_p95": is_gfs_ext_hot,
                    "is_gfs_cold_p05": is_gfs_ext_cold,
                    "official_event_ids": ";".join([e["event_id"] for e in off_list]),
                    "routine_only": lbl_routine,
                    "predictable_special": lbl_pred,
                    "extreme_weather_or_dr": lbl_ext,
                    "sudden_outage_shock": lbl_out,
                }
            )

        # Pre-register 2025 calendar & external official event counts WITHOUT reading 2025 load!
        dates_2025 = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-01-01", "2025-12-31", freq="D")]
        n25_hol = sum(int(pd.Timestamp(d).date() in us_hols_all) for d in dates_2025)
        n25_bridge = sum(int((d in bridge_dates) and (pd.Timestamp(d).date() not in us_hols_all)) for d in dates_2025)
        off_2025 = [ev["event_id"] for ev in events_cfg["official_events"] if ev["grid"] == grid and ev["split_membership"] == "pre_registered_2025_sealed"]
        pre_reg_2025_counts[grid] = {
            "gfs_train_hot_p95_c": round(gfs_hot_p95, 2),
            "gfs_train_cold_p05_c": round(gfs_cold_p05, 2),
            "n_2025_us_federal_holidays": n25_hol,
            "n_2025_holiday_bridge_days": n25_bridge,
            "pre_registered_2025_official_events": off_2025,
            "note": "2025 GFS extreme-temp dates & load errors remain 100% sealed until Station 4.",
        }

        # Evaluate Full Sample + 4 overlapping regimes across Ridge, SARIMAX, LSTM_3SeedEns, SimilarDay_K5
        ridge_fr = pd.read_csv(s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__ridge_compact_2024.csv")
        sarimax_fr = pd.read_csv(s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__sarimax_dynamicreg_2024.csv")
        lstm_fr = pd.read_csv(s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__lstm_723d_fullrefit_3seedens_2024.csv")
        sd_fr, _ = sday_frames_exp[grid]

        regime_subsets = [
            ("Full_Sample_304d", mar_dec),
            ("Routine_Operations_Only", [d for d in mar_dec if date_tags[d]["routine_only"] == 1]),
            ("Predictable_Special_Events", [d for d in mar_dec if date_tags[d]["predictable_special"] == 1]),
            ("US_Federal_Holidays_Only", [d for d in mar_dec if date_tags[d]["ex_ante_fed_holiday_only"] == 1]),
            ("Extreme_Weather_or_DR", [d for d in mar_dec if date_tags[d]["extreme_weather_or_dr"] == 1]),
            ("Sudden_Outage_Shocks", [d for d in mar_dec if date_tags[d]["sudden_outage_shock"] == 1]),
            ("Overlap_Predictable_and_Extreme", [d for d in mar_dec if date_tags[d]["overlap_pred_and_ext"] == 1]),
        ]

        for m_lbl, base_fr in (
            ("Ridge_Compact", ridge_fr),
            ("SARIMAX_DynamicReg", sarimax_fr),
            ("LSTM_723d_3SeedEns", lstm_fr),
            ("SimilarDay_Expanding_K5", sd_fr),
        ):
            fr_28d = apply_causal_error_correction(base_fr, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
            fr_mean = apply_causal_error_correction(base_fr, rule="mean_28d_complete", load_pub_buffer_hours=pub_buf)
            for c_lbl, fr_use in (("none", base_fr), ("median_28d_complete", fr_28d), ("mean_28d_complete", fr_mean)):
                for reg_name, d_list in regime_subsets:
                    if len(d_list) == 0:
                        continue
                    sub = fr_use[fr_use["local_date"].isin(d_list)]
                    stratified_rows.append(
                        {
                            "grid": grid,
                            "model_id": m_lbl,
                            "correction_rule": c_lbl,
                            "regime": reg_name,
                            "n_days": len(d_list),
                            "n_hours": len(sub),
                            "mae_mw": round(float(sub["abs_error_mw"].mean()), 2),
                            "rmse_mw": round(float(np.sqrt(np.mean(sub["signed_error_mw"].to_numpy() ** 2))), 2),
                            "bias_mw": round(float(sub["signed_error_mw"].mean()), 2),
                            "under_mean_mw": round(float(np.mean(np.maximum(0.0, sub["y_true_mw"] - sub["y_pred_mw"]))), 2),
                            "over_mean_mw": round(float(np.mean(np.maximum(0.0, sub["y_pred_mw"] - sub["y_true_mw"]))), 2),
                        }
                    )

    pd.DataFrame(event_catalog_rows).to_csv(out_dir / "exp35c_2024_multilabel_event_dates.csv", index=False)
    pd.DataFrame(stratified_rows).to_csv(out_dir / "exp35c_stratified_regime_eval.csv", index=False)
    summary["module_c_preregistered_2025_meta"] = pre_reg_2025_counts

    # =========================================================================
    # MODULE D: Three Real-World Mechanism Case Audits
    # =========================================================================
    print("\n=== Module D: Three Real-World Mechanism Case Audits ===")
    cases_payload: dict[str, Any] = {}

    # --- Case 1: ISNE 2024-04-08 Total Solar Eclipse ---
    isne_df = grid_dfs["ISNE"]
    isne_ridge = pd.read_csv(s3_hourly_dir / "isne__tierc_gfs_nonlinear__ridge_compact_2024.csv")
    isne_sarimax = pd.read_csv(s3_hourly_dir / "isne__tierc_gfs_nonlinear__sarimax_dynamicreg_2024.csv")
    isne_histgb = pd.read_csv(s3_hourly_dir / "isne__tierc_gfs_nonlinear__histgb_compact_2024.csv")
    isne_lstm = pd.read_csv(s3_hourly_dir / "isne__tierc_gfs_nonlinear__lstm_723d_fullrefit_3seedens_2024.csv")
    isne_ba = pd.read_csv(s3_hourly_dir / "isne__external_operational_ref__eia930_ba_dayahead_forecast_2024.csv")
    isne_sd, _ = sday_frames_exp["ISNE"]

    ec_df = isne_df[isne_df["local_date"] == "2024-04-08"][
        ["local_hour", "load_mw", "temperature_c", "radiation_total", "fcst_temp_d2_c", "fcst_rad_d2"]
    ].copy()
    for col_name, src in (
        ("ridge_mw", isne_ridge),
        ("sarimax_mw", isne_sarimax),
        ("histgb_mw", isne_histgb),
        ("lstm3s_mw", isne_lstm),
        ("similarday_mw", isne_sd),
        ("eia930_ba_fcst_mw", isne_ba),
    ):
        s_day = src[src["local_date"] == "2024-04-08"][["local_hour", "y_pred_mw"]].rename(columns={"y_pred_mw": col_name})
        ec_df = ec_df.merge(s_day, on="local_hour", how="left")
    # Also compare to clear-sky neighboring day 2024-04-09 radiation & load at 13..16h
    apr09 = isne_df[isne_df["local_date"] == "2024-04-09"][["local_hour", "load_mw", "radiation_total"]].rename(
        columns={"load_mw": "apr09_load_mw", "radiation_total": "apr09_era5_rad"}
    )
    ec_df = ec_df.merge(apr09, on="local_hour", how="left")
    ec_df.to_csv(out_dir / "exp35d_case1_isne_eclipse_20240408.csv", index=False)
    ec_window = ec_df[ec_df["local_hour"].isin([12, 13, 14, 15, 16, 17])]
    cases_payload["case1_eclipse_2024_04_08"] = ec_window.round(1).to_dict(orient="records")

    # --- Case 2A: ERCO 2024-01-16 Winter Storm Heather (External Mechanism Evidence: ~7,000 MW ERCOT estimate) ---
    erco_df = grid_dfs["ERCO"]
    jan_ba = pd.read_csv(raw_dir / "eia930_ba_forecast_2024_jan.csv")
    jan_ba_erco = jan_ba[jan_ba["grid"] == "ERCO"][["utc_timestamp", "eia_ba_forecast_mw"]].drop_duplicates("utc_timestamp")
    ercot_zones = _parse_ercot_2024_zones(raw_dir / "ercot_native_load_2024_zones.csv")
    # Fit pure ERA5 realized-weather Ridge on 2022–2023 to construct a weather-only cold counterfactual (strictly NOT GFS!)
    era5_tr_2y = slice_schedule_by_date(grid_splits["ERCO"]["full_sched_era5"], "2022-01-01", "2023-12-31")
    heather_sched = slice_schedule_by_date(grid_splits["ERCO"]["full_sched_era5"], "2024-01-14", "2024-01-17")
    m_heather_era5 = DirectRegularizedForecaster(
        penalty="ridge",
        alpha=LOCKED_ALPHA["ERCO"],
        include_calendar=True,
        weather_info_mode=WeatherInfoMode.ORACLE_REALIZED_ERA5,
        aux_weather_mode=AuxWeatherMode.EXPOST_ERA5,
        weather_feature_spec=WeatherFeatureSpec.QUADRATIC,
        load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
    ).fit(erco_df, era5_tr_2y)
    yp_heather, _ = m_heather_era5.predict_schedule(erco_df, heather_sched)
    fr_heather = build_hourly_prediction_frame(
        erco_df, heather_sched, yp_heather, grid="ERCO", model_id="Ridge_ERA5_Counterfactual",
        info_tier="Pure_ERA5_Diagnostic", nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q
    )
    fr_heather = fr_heather.merge(jan_ba_erco, left_on="target_utc", right_on="utc_timestamp", how="left")
    fr_heather = fr_heather.merge(
        ercot_zones[ercot_zones["is_dst_repeat"] == 0][["local_date", "local_hour", "COAST", "NCENT", "FWEST", "ERCOT"]],
        on=["local_date", "local_hour"],
        how="left",
    )
    fr_heather["ba_fcst_minus_demand_mw"] = np.round(fr_heather["eia_ba_forecast_mw"] - fr_heather["y_true_mw"], 1)
    fr_heather.to_csv(out_dir / "exp35d_case2a_erco_heather_20240114_17.csv", index=False)
    h16 = fr_heather[fr_heather["local_date"] == "2024-01-16"]
    cases_payload["case2a_heather_2024_01_16"] = {
        "note": "GFS archive gap covers 2024-01-16; diagnostic uses EIA-930 Demand, EIA-930 Official BA Forecast, ERA5 cold counterfactual, and ERCOT zone loads. ERCOT ~7,000 MW curtailment is cited strictly as external mechanism evidence; BA forecast error is NOT equated to causal price response.",
        "daily_mae_ba_fcst_mw": round(float(np.abs(h16["ba_fcst_minus_demand_mw"]).mean()), 1),
        "morning_peak_06_09": h16[h16["local_hour"].isin([6, 7, 8, 9])][
            ["local_hour", "era5_temp_c", "y_true_mw", "eia_ba_forecast_mw", "ba_fcst_minus_demand_mw", "y_pred_mw", "COAST", "NCENT", "FWEST"]
        ].round(1).to_dict(orient="records"),
        "fwest_min_max_on_jan16": {
            "h03_mw": round(float(h16.loc[h16["local_hour"] == 2, "FWEST"].iloc[0]), 1),
            "h07_mw": round(float(h16.loc[h16["local_hour"] == 6, "FWEST"].iloc[0]), 1),
            "h08_mw": round(float(h16.loc[h16["local_hour"] == 7, "FWEST"].iloc[0]), 1),
            "h19_mw": round(float(h16.loc[h16["local_hour"] == 18, "FWEST"].iloc[0]), 1),
        },
    }

    # --- Case 2B: ERCO 2023-09-06 EEA Level 2 Conservation Appeal (explicitly sub_tune diagnostic, NOT independent eval!) ---
    sub_tr = grid_splits["ERCO"]["sub_train"]
    eea2_sched = slice_schedule_by_date(grid_splits["ERCO"]["gfs_sched"], "2023-09-04", "2023-09-08")
    m_sub = DirectRegularizedForecaster(
        penalty="ridge",
        alpha=LOCKED_ALPHA["ERCO"],
        include_calendar=True,
        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
        aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
        weather_feature_spec=WeatherFeatureSpec.QUADRATIC,
        load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
    ).fit(erco_df, sub_tr)
    yp_eea2, _ = m_sub.predict_schedule(erco_df, eea2_sched)
    fr_eea2 = build_hourly_prediction_frame(
        erco_df, eea2_sched, yp_eea2, grid="ERCO", model_id="Ridge_subtrain_diag",
        info_tier="GFS_TierC_SubTuneDiag", nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q
    )
    fr_eea2.to_csv(out_dir / "exp35d_case2b_erco_eea2_20230906_subtune_diag.csv", index=False)
    e06 = fr_eea2[fr_eea2["local_date"] == "2023-09-06"]
    cases_payload["case2b_eea2_2023_09_06_subtune_diag"] = {
        "caveat": "2023-09-06 falls inside Station 2/3 sub_tune window (2023-07..12); strictly a development diagnostic, NOT independent validation.",
        "evening_16_21": e06[e06["local_hour"].isin([16, 17, 18, 19, 20, 21])][
            ["local_hour", "gfs_forecast_temp_c", "era5_temp_c", "y_true_mw", "y_pred_mw", "signed_error_mw"]
        ].round(1).to_dict(orient="records"),
    }

    # --- Case 3: ERCO 2024-07-08..09 Hurricane Beryl + Post-Beryl Buffer Check ---
    erco_ridge = pd.read_csv(s3_hourly_dir / "erco__tierc_gfs_nonlinear__ridge_compact_2024.csv")
    erco_sarimax = pd.read_csv(s3_hourly_dir / "erco__tierc_gfs_nonlinear__sarimax_dynamicreg_2024.csv")
    erco_lstm = pd.read_csv(s3_hourly_dir / "erco__tierc_gfs_nonlinear__lstm_723d_fullrefit_3seedens_2024.csv")
    erco_ba = pd.read_csv(s3_hourly_dir / "erco__external_operational_ref__eia930_ba_dayahead_forecast_2024.csv")
    erco_sd, _ = sday_frames_exp["ERCO"]

    erco_ridge_med28 = apply_causal_error_correction(erco_ridge, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
    erco_ridge_mean28 = apply_causal_error_correction(erco_ridge, rule="mean_28d_complete", load_pub_buffer_hours=pub_buf)

    beryl_dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-07-06", "2024-07-13", freq="D")]
    beryl_daily = []
    for ds in beryl_dates:
        row_b: dict[str, Any] = {"local_date": ds}
        for lbl, fr in (
            ("ridge_none", erco_ridge),
            ("ridge_med28", erco_ridge_med28),
            ("ridge_mean28", erco_ridge_mean28),
            ("sarimax_none", erco_sarimax),
            ("lstm3s_none", erco_lstm),
            ("similarday_none", erco_sd),
            ("eia930_ba", erco_ba),
        ):
            sub_d = fr[fr["local_date"] == ds]
            row_b[f"{lbl}_mae"] = round(float(sub_d["abs_error_mw"].mean()), 1)
            row_b[f"{lbl}_bias"] = round(float(sub_d["signed_error_mw"].mean()), 1)
        z_d = ercot_zones[(ercot_zones["local_date"] == ds) & (ercot_zones["is_dst_repeat"] == 0)]
        row_b["coast_mean_mw"] = round(float(z_d["COAST"].mean()), 1)
        row_b["ncent_mean_mw"] = round(float(z_d["NCENT"].mean()), 1)
        row_b["fwest_mean_mw"] = round(float(z_d["FWEST"].mean()), 1)
        beryl_daily.append(row_b)
    pd.DataFrame(beryl_daily).to_csv(out_dir / "exp35d_case3_erco_beryl_daily.csv", index=False)
    cases_payload["case3_beryl_2024_07_06_13"] = beryl_daily
    summary["module_d_mechanism_cases"] = cases_payload

    # =========================================================================
    # MODULE E: 28d Mean vs. Median Outlier Robustness & Exploratory Safeguards
    # =========================================================================
    print("\n=== Module E: 28d Mean vs. Median Robustness & Exploratory Safeguards ===")
    robust_rows: list[dict[str, Any]] = []
    robust_sig_rows: list[dict[str, Any]] = []

    post_beryl_28d = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-07-10", "2024-08-06", freq="D")]

    for grid in ("ISNE", "ERCO"):
        mar_dec = mar_dec_dates_by_grid[grid]
        ridge_fr = pd.read_csv(s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__ridge_compact_2024.csv")
        sarimax_fr = pd.read_csv(s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__sarimax_dynamicreg_2024.csv")
        lstm_fr = pd.read_csv(s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__lstm_723d_fullrefit_3seedens_2024.csv")

        for m_lbl, base_fr in (("Ridge_Compact", ridge_fr), ("SARIMAX_DynamicReg", sarimax_fr), ("LSTM_723d_3SeedEns", lstm_fr)):
            fr_med = apply_causal_error_correction(base_fr, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
            fr_mean = apply_causal_error_correction(base_fr, rule="mean_28d_complete", load_pub_buffer_hours=pub_buf)
            for w_lbl, d_list in (
                ("MarDec_304d", mar_dec),
                ("PostBeryl_28d_Jul10_Aug06", post_beryl_28d),
            ):
                if w_lbl.startswith("PostBeryl") and grid != "ERCO":
                    continue
                for r_lbl, fr_u in (("none", base_fr), ("median_28d_complete", fr_med), ("mean_28d_complete", fr_mean)):
                    ev = _eval_frame_on_dates(fr_u, d_list, grid_naive_mae[grid], peak_q=peak_q)
                    robust_rows.append({"grid": grid, "model_id": m_lbl, "rule": r_lbl, "window": w_lbl, "triggered_days": 0, **ev})
                st = _paired_summary(fr_med, fr_mean, d_list, peak_q=peak_q)
                robust_sig_rows.append({"grid": grid, "model_id": m_lbl, "window": w_lbl, "comparison": "median_28d vs mean_28d", **st})

        # Exploratory ex-ante safeguards strictly on Ridge_Compact
        fr_med_r = apply_causal_error_correction(ridge_fr, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
        for sg_mode in ("S1a_tempdrop4_half", "S1b_tempdrop4_mute", "S2_temp_weighted_28d", "S3_holiday_mute_pos"):
            fr_sg = _apply_exploratory_ex_ante_safeguard(ridge_fr, mode=sg_mode, load_pub_buffer_hours=pub_buf)
            trig_days = int(fr_sg[fr_sg["local_date"].isin(mar_dec)].groupby("local_date")["safeguard_triggered"].max().sum())
            ev = _eval_frame_on_dates(fr_sg, mar_dec, grid_naive_mae[grid], peak_q=peak_q)
            row_sg = {"grid": grid, "model_id": "Ridge_Compact", "rule": sg_mode, "window": "MarDec_304d", "triggered_days": trig_days, **ev}
            if grid == "ERCO":
                b08 = fr_sg[fr_sg["local_date"] == "2024-07-08"]
                b09 = fr_sg[fr_sg["local_date"] == "2024-07-09"]
                row_sg["beryl_jul08_mae_mw"] = round(float(b08["abs_error_mw"].mean()), 1)
                row_sg["beryl_jul09_mae_mw"] = round(float(b09["abs_error_mw"].mean()), 1)
            robust_rows.append(row_sg)
            st_sg = _paired_summary(fr_sg, fr_med_r, mar_dec, peak_q=peak_q)
            robust_sig_rows.append({"grid": grid, "model_id": "Ridge_Compact", "window": "MarDec_304d", "comparison": f"{sg_mode} vs median_28d", **st_sg})

    pd.DataFrame(robust_rows).to_csv(out_dir / "exp35e_robustness_and_safeguards.csv", index=False)
    pd.DataFrame(robust_sig_rows).to_csv(out_dir / "exp35e_robustness_and_safeguards_sig.csv", index=False)

    # =========================================================================
    # MODULE F: Per-Station Spatial Weather Divergence & ERCOT 2024 Zone Load Audit
    # =========================================================================
    print("\n=== Module F: Per-Station Spatial Weather & ERCOT 2024 Weather-Zone Audit ===")
    ps_w = pd.read_csv(raw_dir / "station35_per_station_weather_2022_2024.csv")
    spatial_summary: dict[str, Any] = {}

    for grid, st1, st2 in (
        ("ISNE", "Boston_MA", "Hartford_CT"),
        ("ERCO", "Dallas_FortWorth_TX", "Houston_TX"),
    ):
        df = grid_dfs[grid]
        sp = grid_splits[grid]
        dev_train = sp["dev_train"]
        dev_eval = sp["dev_eval"]
        mar_dec = mar_dec_dates_by_grid[grid]

        w1 = ps_w[(ps_w["grid"] == grid) & (ps_w["station"] == st1)][
            ["utc_timestamp", "era5_temp_c", "gfs_temp_d1_c", "gfs_temp_d2_c"]
        ].rename(columns={"era5_temp_c": "t1_era5", "gfs_temp_d1_c": "t1_d1", "gfs_temp_d2_c": "t1_d2"})
        w2 = ps_w[(ps_w["grid"] == grid) & (ps_w["station"] == st2)][
            ["utc_timestamp", "era5_temp_c", "gfs_temp_d1_c", "gfs_temp_d2_c"]
        ].rename(columns={"era5_temp_c": "t2_era5", "gfs_temp_d1_c": "t2_d1", "gfs_temp_d2_c": "t2_d2"})

        df_sp = df.merge(w1, on="utc_timestamp", how="left").merge(w2, on="utc_timestamp", how="left")
        df_sp["abs_temp_diff_era5"] = np.abs(df_sp["t1_era5"] - df_sp["t2_era5"])
        df_sp["abs_temp_diff_gfs_d2"] = np.abs(df_sp["t1_d2"] - df_sp["t2_d2"])

        ridge_fr = pd.read_csv(s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__ridge_compact_2024.csv")
        ridge_28d = apply_causal_error_correction(ridge_fr, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)

        # Daily inter-station temperature spread vs daily Ridge MAE on 2024 dev_eval
        sp_2024 = df_sp[df_sp["local_date"].isin(dev_eval.target_dates)].groupby("local_date", as_index=False).agg(
            mean_abs_tdiff_era5=("abs_temp_diff_era5", "mean"),
            max_abs_tdiff_era5=("abs_temp_diff_era5", "max"),
            mean_abs_tdiff_gfs=("abs_temp_diff_gfs_d2", "mean"),
            st1_mean_t=("t1_era5", "mean"),
            st2_mean_t=("t2_era5", "mean"),
        )
        r_daily_none = ridge_fr.groupby("local_date", as_index=False).agg(ridge_none_mae=("abs_error_mw", "mean"))
        r_daily_28d = ridge_28d[ridge_28d["local_date"].isin(mar_dec)].groupby("local_date", as_index=False).agg(ridge_28d_mae=("abs_error_mw", "mean"))
        sp_join = sp_2024.merge(r_daily_none, on="local_date", how="inner").merge(r_daily_28d, on="local_date", how="left")

        q90_diff = float(sp_join["mean_abs_tdiff_era5"].quantile(0.90))
        high_diff = sp_join[sp_join["mean_abs_tdiff_era5"] >= q90_diff]
        low_diff = sp_join[sp_join["mean_abs_tdiff_era5"] < q90_diff]

        # Controlled 2-station disaggregated Ridge ablation (strictly separate station1 + station2 curves vs blended!)
        # Build 24 hourly Ridge models with separate station quadratic/spline curves on exact same dev_train -> dev_eval
        from sklearn.linear_model import Ridge as SkRidge
        from sklearn.preprocessing import StandardScaler

        base_ridge = DirectRegularizedForecaster(
            penalty="ridge",
            alpha=LOCKED_ALPHA[grid],
            include_calendar=True,
            weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
            aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
            weather_feature_spec=LOCKED_SPEC[grid],
            load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
        ).fit(df, dev_train)

        yp_disagg = np.full((len(dev_eval), 24), np.nan, dtype=float)
        max_d1 = 24 - nwp_lag
        for h in range(24):
            tr_m = base_ridge.pipelines_[h].build_dispatch_step_xy(
                df, dev_train.load_avail_indices, dev_train.dispatch_indices, dev_train.target_indices_2d[:, h], h + 1
            )
            ev_m = base_ridge.pipelines_[h].build_dispatch_step_xy(
                df, dev_eval.load_avail_indices, dev_eval.dispatch_indices, dev_eval.target_indices_2d[:, h], h + 1
            )
            # Append station1 - station2 difference and squared difference terms (strictly causal GFS d1/d2)
            def _st_feats(s: DayAheadDispatchSchedule) -> np.ndarray:
                t_idx = s.target_indices_2d[:, h]
                use_d1 = (t_idx - s.dispatch_indices) <= max_d1
                t1 = np.where(use_d1, df_sp["t1_d1"].to_numpy(dtype=float)[t_idx], df_sp["t1_d2"].to_numpy(dtype=float)[t_idx])
                t2 = np.where(use_d1, df_sp["t2_d1"].to_numpy(dtype=float)[t_idx], df_sp["t2_d2"].to_numpy(dtype=float)[t_idx])
                return np.column_stack([t1 - t2, t1 ** 2 - t2 ** 2])

            X_tr_aug = np.hstack([tr_m.X, _st_feats(dev_train)])
            X_ev_aug = np.hstack([ev_m.X, _st_feats(dev_eval)])
            sc = StandardScaler().fit(X_tr_aug)
            reg = SkRidge(alpha=LOCKED_ALPHA[grid]).fit(sc.transform(X_tr_aug), tr_m.y_raw)
            yp_disagg[:, h] = reg.predict(sc.transform(X_ev_aug))

        fr_disagg = build_hourly_prediction_frame(
            df, dev_eval, yp_disagg, grid=grid, model_id="Ridge_TwoStation_Disagg",
            info_tier="GFS_TierC_2Station", nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q
        )
        fr_disagg_28d = apply_causal_error_correction(fr_disagg, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
        st_disagg_none = _paired_summary(fr_disagg, ridge_fr, mar_dec, peak_q=peak_q)
        st_disagg_28d = _paired_summary(fr_disagg_28d, ridge_28d, mar_dec, peak_q=peak_q)

        spatial_summary[grid] = {
            "stations": [st1, st2],
            "daily_abs_tdiff_era5_c": {
                "mean": round(float(sp_join["mean_abs_tdiff_era5"].mean()), 2),
                "median": round(float(sp_join["mean_abs_tdiff_era5"].median()), 2),
                "p90": round(q90_diff, 2),
                "max": round(float(sp_join["mean_abs_tdiff_era5"].max()), 2),
            },
            "corr_tdiff_vs_ridge_none_mae": round(float(sp_join["mean_abs_tdiff_era5"].corr(sp_join["ridge_none_mae"])), 3),
            "corr_tdiff_vs_ridge_28d_mae": round(float(sp_join["mean_abs_tdiff_era5"].corr(sp_join["ridge_28d_mae"])), 3),
            "top10pct_divergence_days_mae_none": round(float(high_diff["ridge_none_mae"].mean()), 1),
            "other90pct_days_mae_none": round(float(low_diff["ridge_none_mae"].mean()), 1),
            "top10pct_divergence_days_mae_28d": round(float(high_diff["ridge_28d_mae"].mean()), 1),
            "other90pct_days_mae_28d": round(float(low_diff["ridge_28d_mae"].mean()), 1),
            "two_station_disagg_ablation_mar_dec": {
                "blended_none_mae": _eval_frame_on_dates(ridge_fr, mar_dec, grid_naive_mae[grid])["overall_mae_mw"],
                "disagg_none_mae": _eval_frame_on_dates(fr_disagg, mar_dec, grid_naive_mae[grid])["overall_mae_mw"],
                "delta_none_mw": st_disagg_none["delta_mae_mw"],
                "p_none": st_disagg_none["mae_hln_dm_p"],
                "blended_28d_mae": _eval_frame_on_dates(ridge_28d, mar_dec, grid_naive_mae[grid])["overall_mae_mw"],
                "disagg_28d_mae": _eval_frame_on_dates(fr_disagg_28d, mar_dec, grid_naive_mae[grid])["overall_mae_mw"],
                "delta_28d_mw": st_disagg_28d["delta_mae_mw"],
                "p_28d": st_disagg_28d["mae_hln_dm_p"],
            },
        }
        sp_join.to_csv(out_dir / f"exp35f_spatial_divergence_{grid.lower()}_2024.csv", index=False)

    # ERCOT 2024 8-Zone Historical Load Structure & Beryl Spatial Collapse
    ez = ercot_zones[ercot_zones["is_dst_repeat"] == 0].copy()
    zone_cols = ["COAST", "NCENT", "SCENT", "FWEST", "SOUTH", "EAST", "WEST", "NORTH"]
    total_mean = float(ez["ERCOT"].mean())
    zone_profile = []
    for zc in zone_cols:
        s = ez[zc]
        # Diurnal load factor (mean / daily peak averaged over year) & summer/winter share
        d_mean = ez.groupby("local_date")[zc].mean()
        d_max = ez.groupby("local_date")[zc].max()
        lf = float((d_mean / d_max).mean())
        # Compare Beryl Jul 8 vs Jul 5-7 baseline
        b_pre = float(ez[ez["local_date"].isin(["2024-07-05", "2024-07-06", "2024-07-07"])][zc].mean())
        b_day = float(ez[ez["local_date"] == "2024-07-08"][zc].mean())
        zone_profile.append(
            {
                "zone": zc,
                "annual_mean_mw": round(float(s.mean()), 1),
                "share_of_ercot_pct": round(float(s.mean() / total_mean * 100.0), 2),
                "annual_peak_mw": round(float(s.max()), 1),
                "mean_daily_load_factor": round(lf, 3),
                "beryl_pre_jul5_7_mw": round(b_pre, 1),
                "beryl_jul08_mw": round(b_day, 1),
                "beryl_jul08_change_mw": round(b_day - b_pre, 1),
                "beryl_jul08_change_pct": round((b_day - b_pre) / b_pre * 100.0, 2),
            }
        )
    pd.DataFrame(zone_profile).to_csv(out_dir / "exp35f_ercot_2024_zone_profile.csv", index=False)
    spatial_summary["ercot_2024_weather_zones"] = zone_profile
    # Check Dallas vs Houston temperatures during Beryl (2024-07-07..09)
    erco_ps_beryl = ps_w[(ps_w["grid"] == "ERCO") & (ps_w["utc_timestamp"].str.slice(0, 10).isin(["2024-07-07", "2024-07-08", "2024-07-09"]))].copy()
    erco_ps_beryl["utc_date"] = erco_ps_beryl["utc_timestamp"].str.slice(0, 10)
    spatial_summary["beryl_station_temps"] = (
        erco_ps_beryl.groupby(["utc_date", "station"], as_index=False)
        .agg(era5_mean_c=("era5_temp_c", "mean"), era5_max_c=("era5_temp_c", "max"), gfs_d2_max_c=("gfs_temp_d2_c", "max"))
        .round(2)
        .to_dict(orient="records")
    )
    summary["module_f_spatial_audit"] = spatial_summary

    out_json = out_dir / "station35_summary_2024.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Station3.5] ALL 6 modules completed cleanly! Summary -> {out_json}")
    return out_json


def run_station35_targeted_checks(config_path: str | Path | None = None) -> Path:
    """Final pre-Station-4 targeted verification checks on <=2024 data (2025 forecast errors 100% SEALED).

    1. Training-window recency x Ridge regularization controls (sample-size-proportional alpha,
       fixed small alpha 0.5 / 0.1, common validation-date tuning 2023-10..12) + explicit
       interaction test between training length and 28d correction gain.
    2. Similar-Day deep failure audit on ISNE 2024-06-19 (Juneteenth + heatwave), 8-holiday
       decomposition (with & without 2024-06-19 while retaining full sample), and matching-distance
       (`mean_dist_c`) vs. prediction-reliability diagnostic across ISNE & ERCO.
    3. Ex-post sensitivity diagnostic isolating Hurricane Beryl (2024-07-08..09) from the
       subsequent correction history pool (evaluation window unchanged), reporting overall MAE,
       Peak-20% under-forecast, Peak-20% over-forecast, and overall over-forecast trade-offs.
    4. Verification of productionized S2 (`temp_weighted_28d_complete`, locked tau=4.0C) across
       all core models and multi-label 2024 regimes.
    """
    from scipy.stats import spearmanr

    cfg = load_config(config_path)
    proc_dir = resolve_project_path(cfg["data"]["processed_dir"])
    s3_hourly_dir = resolve_project_path("results/station3/hourly_predictions")
    out_dir = resolve_project_path("results/station35")
    peak_q = float(cfg["tasks"]["hourly"]["peak_load_quantile"])
    nwp_lag = int(cfg["dispatch"]["nwp_delivery_lag_hours"])
    pub_buf = int(cfg["dispatch"]["load_publication_buffer_hours"])

    payload: dict[str, Any] = {
        "note": "Final pre-Station-4 targeted checks strictly on <=2024 data (2025 load & forecast errors 100% SEALED)."
    }

    # Preload <=2024 dataframes and GFS schedules
    grid_dfs, grid_gfs, grid_naive = {}, {}, {}
    for grid in ("ISNE", "ERCO"):
        df_full = pd.read_csv(proc_dir / f"{grid.lower()}_hourly_2021_2025.csv")
        df = df_full[df_full["local_year"] <= 2024].copy().reset_index(drop=True)
        assert int(df["local_year"].max()) == 2024
        full_s = build_day_ahead_dispatch_schedule(df, local_dispatch_hour=10, load_pub_buffer_hours=pub_buf, min_history_hours=360)
        gfs_ok = np.array([
            np.all(np.isfinite(df["fcst_temp_d1_c"].to_numpy(dtype=float)[r]))
            and np.all(np.isfinite(df["fcst_temp_d2_c"].to_numpy(dtype=float)[r]))
            for r in full_s.target_indices_2d
        ], dtype=bool)
        gfs_s = DayAheadDispatchSchedule(
            target_dates=[d for d, ok in zip(full_s.target_dates, gfs_ok) if ok],
            dispatch_indices=full_s.dispatch_indices[gfs_ok],
            load_avail_indices=full_s.load_avail_indices[gfs_ok],
            target_indices_2d=full_s.target_indices_2d[gfs_ok],
            local_dispatch_hour=full_s.local_dispatch_hour,
            load_pub_buffer_hours=full_s.load_pub_buffer_hours,
            skipped_dst_or_partial_dates=full_s.skipped_dst_or_partial_dates,
        )
        dev_tr = slice_schedule_by_date(gfs_s, "2022-01-01", "2023-12-31")
        tr_slice = df.iloc[: int(dev_tr.target_indices_2d[-1, -1]) + 1]
        grid_dfs[grid] = df
        grid_gfs[grid] = gfs_s
        grid_naive[grid] = compute_insample_seasonal_naive_mae(tr_slice["load_mw"].to_numpy(dtype=float), seasonal_period=168)

    # =========================================================================
    # CHECK 1: Training-Window Recency x Regularization Scaling & Interaction
    # =========================================================================
    print("\n=== Check 1: Training-Window Recency x Regularization Controls ===")
    reg_rows: list[dict[str, Any]] = []
    reg_sig_rows: list[dict[str, Any]] = []

    for grid in ("ISNE", "ERCO"):
        df = grid_dfs[grid]
        gfs_s = grid_gfs[grid]
        spec = LOCKED_SPEC[grid]
        alpha_2y_locked = LOCKED_ALPHA[grid]

        tr_2022 = slice_schedule_by_date(gfs_s, "2022-01-01", "2022-12-31")
        tr_2023 = slice_schedule_by_date(gfs_s, "2023-01-01", "2023-12-31")
        tr_2y = slice_schedule_by_date(gfs_s, "2022-01-01", "2023-12-31")
        dev_eval = slice_schedule_by_date(gfs_s, "2024-02-01", "2024-12-31")
        mar_dec = [d for d in dev_eval.target_dates if d >= "2024-03-01"]

        # Common validation-date tuning (2023-10-01..2023-12-28; 1-day seam gap after 2023-09-29)
        common_val = slice_schedule_by_date(gfs_s, "2023-10-01", "2023-12-31")
        sub_tr_1y = slice_schedule_by_date(gfs_s, "2023-01-01", "2023-09-29")
        sub_tr_2y = slice_schedule_by_date(gfs_s, "2022-01-01", "2023-09-29")
        cv_1y = tune_regularized_forecaster(
            df, sub_tr_1y, common_val, penalty="ridge", n_trials=12, include_calendar=True,
            weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
            weather_feature_spec=spec, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
        )
        cv_2y = tune_regularized_forecaster(
            df, sub_tr_2y, common_val, penalty="ridge", n_trials=12, include_calendar=True,
            weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
            weather_feature_spec=spec, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
        )

        regimes = [
            ("LockedAlpha", {"2022_only": alpha_2y_locked, "2023_only": alpha_2y_locked, "2022_2023_2y": alpha_2y_locked}),
            (
                "ProportionalAlpha_ConstAlphaOverN",
                {
                    "2022_only": round(alpha_2y_locked * len(tr_2022) / len(tr_2y), 6),
                    "2023_only": round(alpha_2y_locked * len(tr_2023) / len(tr_2y), 6),
                    "2022_2023_2y": alpha_2y_locked,
                },
            ),
            ("FixedSmallAlpha_0.5", {"2022_only": 0.5, "2023_only": 0.5, "2022_2023_2y": 0.5}),
            ("FixedSmallAlpha_0.1", {"2022_only": 0.1, "2023_only": 0.1, "2022_2023_2y": 0.1}),
            (
                "CommonVal_OctDec2023",
                {"2023_only": round(float(cv_1y.best_alpha), 6), "2022_2023_2y": round(float(cv_2y.best_alpha), 6)},
            ),
        ]
        sched_map = {"2022_only": tr_2022, "2023_only": tr_2023, "2022_2023_2y": tr_2y}

        for reg_name, alpha_map in regimes:
            frames_w: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
            for w_lbl, a_val in alpha_map.items():
                tr_s = sched_map[w_lbl]
                m = DirectRegularizedForecaster(
                    penalty="ridge", alpha=float(a_val), include_calendar=True,
                    weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
                    weather_feature_spec=spec, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
                ).fit(df, tr_s)
                yp, _ = m.predict_schedule(df, dev_eval)
                fr_n = build_hourly_prediction_frame(df, dev_eval, yp, grid=grid, model_id=f"{reg_name}_{w_lbl}", info_tier="GFS_TierC", nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q)
                fr_28 = apply_causal_error_correction(fr_n, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
                fr_s2 = apply_causal_error_correction(fr_n, rule="temp_weighted_28d_complete", load_pub_buffer_hours=pub_buf, temp_weight_tau_c=4.0)
                frames_w[w_lbl] = (fr_n, fr_28, fr_s2)

                for c_lbl, fr_u in (("none", fr_n), ("median_28d_complete", fr_28), ("temp_weighted_28d_complete", fr_s2)):
                    ev = _eval_frame_on_dates(fr_u, mar_dec, grid_naive[grid], peak_q=peak_q)
                    reg_rows.append({
                        "grid": grid, "alpha_regime": reg_name, "train_window": w_lbl,
                        "n_train_days": len(tr_s), "alpha_used": float(a_val),
                        "alpha_over_N": round(float(a_val) / len(tr_s), 6),
                        "correction_rule": c_lbl, "eval_window": "MarDec_304d", **ev,
                    })

            # Paired comparisons: 2y vs 2023_only (none, 28d, S2) + explicit interaction test
            for ci, clbl in ((0, "none"), (1, "median_28d_complete"), (2, "temp_weighted_28d_complete")):
                st = _paired_summary(frames_w["2022_2023_2y"][ci], frames_w["2023_only"][ci], mar_dec, peak_q=peak_q)
                reg_sig_rows.append({
                    "grid": grid, "alpha_regime": reg_name, "comparison": f"2022_2023_2y vs 2023_only ({clbl})",
                    "alpha_2023": alpha_map["2023_only"], "alpha_2y": alpha_map["2022_2023_2y"], **st,
                })

            # Explicit interaction: (MAE_2y_28d - MAE_2y_none) - (MAE_1y_28d - MAE_1y_none)
            yt, yp_2y_n = _pivot_2d(frames_w["2022_2023_2y"][0], mar_dec)
            _, yp_2y_c = _pivot_2d(frames_w["2022_2023_2y"][1], mar_dec)
            _, yp_1y_n = _pivot_2d(frames_w["2023_only"][0], mar_dec)
            _, yp_1y_c = _pivot_2d(frames_w["2023_only"][1], mar_dec)
            gain_2y = np.nanmean(np.abs(yp_2y_c - yt), axis=1) - np.nanmean(np.abs(yp_2y_n - yt), axis=1)
            gain_1y = np.nanmean(np.abs(yp_1y_c - yt), axis=1) - np.nanmean(np.abs(yp_1y_n - yt), axis=1)
            dm_int = diebold_mariano_test(gain_2y, gain_1y, horizon_lag=1, hac_max_lag=6)
            bb_int = paired_block_bootstrap_ci(gain_2y, gain_1y, block_size=7, n_boot=2000, seed=42)
            reg_sig_rows.append({
                "grid": grid, "alpha_regime": reg_name, "comparison": "INTERACTION: (2y_28d-2y_none) - (1y_28d-1y_none)",
                "alpha_2023": alpha_map["2023_only"], "alpha_2y": alpha_map["2022_2023_2y"],
                "delta_mae_mw": round(float(dm_int["mean_diff"]), 2),
                "mae_ci95_low": round(float(bb_int["ci_low"]), 2),
                "mae_ci95_high": round(float(bb_int["ci_high"]), 2),
                "mae_hln_dm_p": round(float(dm_int["p_value"]), 4),
            })

    reg_df = pd.DataFrame(reg_rows)
    reg_sig_df = pd.DataFrame(reg_sig_rows)
    reg_df.to_csv(out_dir / "exp35g_recency_regularization_controls.csv", index=False)
    reg_sig_df.to_csv(out_dir / "exp35g_recency_regularization_sig.csv", index=False)
    print(reg_sig_df[reg_sig_df["grid"] == "ERCO"][["alpha_regime", "comparison", "alpha_2023", "alpha_2y", "delta_mae_mw", "mae_hln_dm_p"]].to_string(index=False))

    # =========================================================================
    # CHECK 2: Similar-Day ISNE 2024-06-19 Audit, 8-Holiday Decomposition & Distance Reliability
    # =========================================================================
    print("\n=== Check 2: Similar-Day ISNE 2024-06-19 & Matching-Distance Reliability ===")
    sd_audit: dict[str, Any] = {}
    for grid in ("ISNE", "ERCO"):
        df = grid_dfs[grid]
        sd_fr = pd.read_csv(out_dir / "hourly_predictions" / f"{grid.lower()}__similarday_expanding_k5_2024.csv")
        sd_diag = pd.read_csv(out_dir / f"{grid.lower()}_similarday_diagnostics_2024.csv")
        ridge_fr = pd.read_csv(s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__ridge_compact_2024.csv")
        sd_28 = apply_causal_error_correction(sd_fr, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)

        mar_dec = sorted([d for d in sd_fr["local_date"].unique() if d >= "2024-03-01"])
        d_sd = sd_fr[sd_fr["local_date"].isin(mar_dec)].groupby("local_date", as_index=False).agg(
            sd_none_mae=("abs_error_mw", "mean"),
            sd_none_bias=("signed_error_mw", "mean"),
            gfs_tmax_c=("gfs_forecast_temp_c", "max"),
            is_holiday=("is_holiday", "first"),
        )
        d_sd28 = sd_28[sd_28["local_date"].isin(mar_dec)].groupby("local_date", as_index=False).agg(sd_28d_mae=("abs_error_mw", "mean"))
        d_rg = ridge_fr[ridge_fr["local_date"].isin(mar_dec)].groupby("local_date", as_index=False).agg(ridge_none_mae=("abs_error_mw", "mean"))
        m_df = d_sd.merge(d_sd28, on="local_date").merge(d_rg, on="local_date").merge(sd_diag, on="local_date")
        m_df["dist_rank_desc"] = m_df["mean_dist_c"].rank(ascending=False, method="min").astype(int)

        # Correlation & reliability quartiles / top-5% high-distance days
        r_pear = float(m_df["mean_dist_c"].corr(m_df["sd_none_mae"]))
        r_spear, p_spear = spearmanr(m_df["mean_dist_c"], m_df["sd_none_mae"])
        q_edges = m_df["mean_dist_c"].quantile([0.0, 0.25, 0.50, 0.75, 0.95, 1.0]).to_numpy()
        q_bins = pd.cut(m_df["mean_dist_c"], bins=[q_edges[0] - 1e-6, q_edges[1], q_edges[2], q_edges[3], q_edges[4], q_edges[5] + 1e-6], labels=["Q1_Closest_25pct", "Q2_25_50pct", "Q3_50_75pct", "Q4_75_95pct", "Top5pct_Farthest"])
        dist_strata = []
        for lbl in ["Q1_Closest_25pct", "Q2_25_50pct", "Q3_50_75pct", "Q4_75_95pct", "Top5pct_Farthest"]:
            sub = m_df[q_bins == lbl]
            dist_strata.append({
                "distance_stratum": lbl,
                "n_days": int(len(sub)),
                "mean_dist_c": round(float(sub["mean_dist_c"].mean()), 2),
                "max_dist_c": round(float(sub["mean_dist_c"].max()), 2),
                "sd_none_mae_mw": round(float(sub["sd_none_mae"].mean()), 1),
                "sd_28d_mae_mw": round(float(sub["sd_28d_mae"].mean()), 1),
                "ridge_none_mae_mw": round(float(sub["ridge_none_mae"].mean()), 1),
                "sd_none_bias_mw": round(float(sub["sd_none_bias"].mean()), 1),
            })

        # Holiday-level table (all 8 Federal Holidays in MarDec_304d)
        hol_sub = m_df[m_df["is_holiday"] == 1].sort_values("local_date").copy()
        # Look up max GFS temp of each selected neighbor for every holiday
        gfs_max_by_date = df.groupby("local_date")["fcst_temp_d2_c"].max().to_dict()
        hol_rows = []
        for _, r in hol_sub.iterrows():
            nb_dates = str(r["selected_dates"]).split(",")
            nb_tmaxs = [round(float(gfs_max_by_date.get(nd, np.nan)), 2) for nd in nb_dates]
            hol_rows.append({
                "local_date": r["local_date"],
                "fallback_tier": int(r["fallback_tier"]),
                "mean_dist_c": round(float(r["mean_dist_c"]), 3),
                "dist_rank_out_of_304": int(r["dist_rank_desc"]),
                "target_gfs_tmax_c": round(float(r["gfs_tmax_c"]), 2),
                "neighbor_dates": r["selected_dates"],
                "neighbor_max_gfs_tmax_c": round(float(np.nanmax(nb_tmaxs)), 2),
                "sd_none_mae_mw": round(float(r["sd_none_mae"]), 1),
                "sd_none_bias_mw": round(float(r["sd_none_bias"]), 1),
                "ridge_none_mae_mw": round(float(r["ridge_none_mae"]), 1),
            })

        hol_df = pd.DataFrame(hol_rows)
        hol_df.to_csv(out_dir / f"exp35h_similarday_holidays_{grid.lower()}_2024.csv", index=False)
        m_df.to_csv(out_dir / f"exp35h_similarday_distance_{grid.lower()}_2024.csv", index=False)

        grid_entry: dict[str, Any] = {
            "pearson_dist_vs_mae": round(r_pear, 3),
            "spearman_dist_vs_mae": round(float(r_spear), 3),
            "spearman_p": round(float(p_spear), 6),
            "distance_strata": dist_strata,
            "all_8_holidays_sd_none_mae": round(float(hol_df["sd_none_mae_mw"].mean()), 1),
            "all_8_holidays_ridge_none_mae": round(float(hol_df["ridge_none_mae_mw"].mean()), 1),
            "holidays_detail": hol_rows,
        }
        if grid == "ISNE":
            no_jun19 = hol_df[hol_df["local_date"] != "2024-06-19"]
            grid_entry["excl_2024_06_19_7_holidays_sd_none_mae"] = round(float(no_jun19["sd_none_mae_mw"].mean()), 1)
            grid_entry["excl_2024_06_19_7_holidays_ridge_none_mae"] = round(float(no_jun19["ridge_none_mae_mw"].mean()), 1)
            grid_entry["full_304d_sd_none_mae_retained"] = round(float(m_df["sd_none_mae"].mean()), 2)
        sd_audit[grid] = grid_entry

    print("ISNE Holidays detail:")
    print(pd.DataFrame(sd_audit["ISNE"]["holidays_detail"])[["local_date", "dist_rank_out_of_304", "mean_dist_c", "target_gfs_tmax_c", "neighbor_max_gfs_tmax_c", "sd_none_mae_mw", "ridge_none_mae_mw"]].to_string(index=False))
    print("ISNE Distance reliability strata:")
    print(pd.DataFrame(sd_audit["ISNE"]["distance_strata"]).to_string(index=False))

    # =========================================================================
    # CHECK 3: Ex-Post Sensitivity — Isolating Beryl (2024-07-08..09) from Subsequent History Pool
    # =========================================================================
    print("\n=== Check 3: Beryl History-Pool Isolation Ex-Post Sensitivity (Unchanged Eval Windows) ===")
    iso_rows: list[dict[str, Any]] = []
    iso_sig_rows: list[dict[str, Any]] = []
    beryl_excl = {"2024-07-08", "2024-07-09"}
    post_beryl_28d = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-07-10", "2024-08-06", freq="D")]
    mar_dec_erco = sorted([d for d in pd.read_csv(s3_hourly_dir / "erco__tierc_gfs_nonlinear__ridge_compact_2024.csv")["local_date"].unique() if d >= "2024-03-01"])

    for m_lbl, fname in (
        ("Ridge_Compact", "erco__tierc_gfs_nonlinear__ridge_compact_2024.csv"),
        ("SARIMAX_DynamicReg", "erco__tierc_gfs_nonlinear__sarimax_dynamicreg_2024.csv"),
        ("LSTM_723d_3SeedEns", "erco__tierc_gfs_nonlinear__lstm_723d_fullrefit_3seedens_2024.csv"),
    ):
        base_fr = pd.read_csv(s3_hourly_dir / fname)
        fr_mean = apply_causal_error_correction(base_fr, rule="mean_28d_complete", load_pub_buffer_hours=pub_buf)
        fr_med = apply_causal_error_correction(base_fr, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
        fr_mean_iso = apply_causal_error_correction(base_fr, rule="mean_28d_complete", load_pub_buffer_hours=pub_buf, exclude_history_dates=beryl_excl)
        fr_med_iso = apply_causal_error_correction(base_fr, rule="median_28d_complete", load_pub_buffer_hours=pub_buf, exclude_history_dates=beryl_excl)

        for w_lbl, d_list in (("PostBeryl_28d_Jul10_Aug06", post_beryl_28d), ("MarDec_304d_FullUnchanged", mar_dec_erco)):
            for r_lbl, fr_u in (
                ("mean_28d_complete", fr_mean),
                ("median_28d_complete", fr_med),
                ("mean_28d_expost_excl_beryl_hist", fr_mean_iso),
                ("median_28d_expost_excl_beryl_hist", fr_med_iso),
            ):
                ev = _eval_frame_on_dates(fr_u, d_list, grid_naive["ERCO"], peak_q=peak_q)
                iso_rows.append({"grid": "ERCO", "model_id": m_lbl, "window": w_lbl, "rule": r_lbl, **ev})
            for comp_lbl, ca, re in (
                ("mean_excl_beryl vs mean_ordinary", fr_mean_iso, fr_mean),
                ("median_excl_beryl vs median_ordinary", fr_med_iso, fr_med),
                ("median_ordinary vs mean_excl_beryl", fr_med, fr_mean_iso),
                ("median_excl_beryl vs mean_excl_beryl", fr_med_iso, fr_mean_iso),
            ):
                st = _paired_summary(ca, re, d_list, peak_q=peak_q)
                iso_sig_rows.append({"grid": "ERCO", "model_id": m_lbl, "window": w_lbl, "comparison": comp_lbl, **st})

    iso_df = pd.DataFrame(iso_rows)
    iso_sig_df = pd.DataFrame(iso_sig_rows)
    iso_df.to_csv(out_dir / "exp35i_beryl_history_isolation_expost.csv", index=False)
    iso_sig_df.to_csv(out_dir / "exp35i_beryl_history_isolation_sig.csv", index=False)
    print(iso_df[iso_df["window"] == "PostBeryl_28d_Jul10_Aug06"][["model_id", "rule", "overall_mae_mw", "overall_bias_mw", "overall_over_mean_mw", "peak20_under_mean_mw", "peak20_over_mean_mw"]].to_string(index=False))

    # =========================================================================
    # CHECK 4: Productionized S2 (`temp_weighted_28d_complete`, tau=4.0C) Across All Core Models & Regimes
    # =========================================================================
    print("\n=== Check 4: Productionized S2 (tau=4.0C) Verification Across Models ===")
    s2_rows: list[dict[str, Any]] = []
    ev_tags = pd.read_csv(out_dir / "exp35c_2024_multilabel_event_dates.csv")
    for grid in ("ISNE", "ERCO"):
        mar_dec = sorted([d for d in ev_tags[ev_tags["grid"] == grid]["local_date"].unique()])
        g_tags = ev_tags[ev_tags["grid"] == grid].set_index("local_date")
        for m_lbl, path in (
            ("Ridge_Compact", s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__ridge_compact_2024.csv"),
            ("SARIMAX_DynamicReg", s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__sarimax_dynamicreg_2024.csv"),
            ("LSTM_723d_3SeedEns", s3_hourly_dir / f"{grid.lower()}__tierc_gfs_nonlinear__lstm_723d_fullrefit_3seedens_2024.csv"),
            ("SimilarDay_Expanding_K5", out_dir / "hourly_predictions" / f"{grid.lower()}__similarday_expanding_k5_2024.csv"),
        ):
            base_fr = pd.read_csv(path)
            fr_28 = apply_causal_error_correction(base_fr, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
            fr_s2 = apply_causal_error_correction(base_fr, rule="temp_weighted_28d_complete", load_pub_buffer_hours=pub_buf, temp_weight_tau_c=4.0)
            ev28 = _eval_frame_on_dates(fr_28, mar_dec, grid_naive[grid], peak_q=peak_q)
            evs2 = _eval_frame_on_dates(fr_s2, mar_dec, grid_naive[grid], peak_q=peak_q)
            st = _paired_summary(fr_s2, fr_28, mar_dec, peak_q=peak_q)
            ext_dates = g_tags[g_tags["extreme_weather_or_dr"] == 1].index.tolist()
            out_dates = g_tags[g_tags["sudden_outage_shock"] == 1].index.tolist()
            s2_rows.append({
                "grid": grid, "model_id": m_lbl,
                "med28_mae": ev28["overall_mae_mw"], "s2_mae": evs2["overall_mae_mw"],
                "delta_s2_vs_med28_mae": st["delta_mae_mw"], "hln_dm_p": st["mae_hln_dm_p"],
                "med28_peak20_under": ev28["peak20_under_mean_mw"], "s2_peak20_under": evs2["peak20_under_mean_mw"],
                "med28_peak5_under": ev28["peak5_under_mean_mw"], "s2_peak5_under": evs2["peak5_under_mean_mw"],
                "med28_peak1_under": ev28["peak1_under_mean_mw"], "s2_peak1_under": evs2["peak1_under_mean_mw"],
                "s2_extreme_mae": round(float(fr_s2[fr_s2["local_date"].isin(ext_dates)]["abs_error_mw"].mean()), 1) if ext_dates else np.nan,
                "s2_outage_mae": round(float(fr_s2[fr_s2["local_date"].isin(out_dates)]["abs_error_mw"].mean()), 1) if out_dates else np.nan,
            })
    s2_df = pd.DataFrame(s2_rows)
    s2_df.to_csv(out_dir / "exp35j_s2_temp_weighted_all_models.csv", index=False)
    print(s2_df.to_string(index=False))

    payload["similarday_audit"] = sd_audit
    out_p = out_dir / "station35_targeted_checks_2024.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Station3.5 Targeted Checks] Saved -> {out_p}")
    return out_p


if __name__ == "__main__":
    run_station35()
