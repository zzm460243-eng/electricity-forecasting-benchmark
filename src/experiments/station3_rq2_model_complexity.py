"""Station 3 Empirical Runner (RQ2): Incremental Value of Model Complexity & Hourly Error Diagnosis.

Addresses the four core questions of Station 3 under unified 2022–2024 development splits
(preserving full-year 2025 untouched for independent final verification):
  1. How much overall accuracy do complex models (`HistGradientBoosting`, multi-seed `LSTM`,
     `HourwiseSARIMAX`) gain over transparent `Ridge/LASSO` across matched information tiers?
  2. Do complex models mitigate or exacerbate high-load (top-20% peak hour) under-forecasting
     observed in simple curve regressions (notably in Texas `ERCO`)?
  3. Under what feature/information conditions are simple models already competitive?
  4. How do accuracy and peak-risk differences trade off against tuning, training, and
     multi-seed variance costs?

Persists full hourly predictions (`7,992` target hours per grid per configuration) to
`results/station3/hourly_predictions/` for concrete date- and hour-level error auditing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "14")

import numpy as np
import pandas as pd

from src.config import load_config, resolve_project_path
from src.evaluation.hourly_diagnostics import (
    apply_causal_error_correction,
    build_hourly_prediction_frame,
    evaluate_peak_and_overall,
    paired_peak_conditional_test,
    save_hourly_predictions,
    summarize_worst_days,
)
from src.evaluation.metrics import (
    aggregate_seed_metrics,
    compute_insample_seasonal_naive_mae,
)
from src.evaluation.statistical_tests import (
    diebold_mariano_test,
    paired_block_bootstrap_ci,
)
from src.features.pipeline import (
    AuxWeatherMode,
    LoadHistoryMode,
    WeatherFeatureSpec,
    WeatherInfoMode,
)
from src.models.dhr_arima import HourwiseSARIMAXForecaster, tune_sarimax_forecaster
from src.models.gbdt import DirectHistGBForecaster, tune_histgb_forecaster
from src.models.lstm_forecaster import (
    LSTM_CANDIDATES_12,
    DayAheadLSTMForecaster,
    tune_lstm_forecaster,
)
from src.models.regularized_linear import (
    DirectDifferencedRidgeForecaster,
    DirectRegularizedForecaster,
    tune_differenced_ridge_forecaster,
    tune_regularized_forecaster,
)
from src.models.seasonal_naive import DayAheadSeasonalNaive
from src.splits.rolling_origin import DayAheadDispatchSchedule, build_unified_grid_splits


def _daily_mae_series(y_true_2d: np.ndarray, y_pred_2d: np.ndarray) -> np.ndarray:
    n_days = y_true_2d.shape[0]
    out = np.full(n_days, np.nan, dtype=float)
    for i in range(n_days):
        yt, yp = y_true_2d[i], y_pred_2d[i]
        v = np.isfinite(yt) & np.isfinite(yp)
        if np.any(v):
            out[i] = float(np.mean(np.abs(yt[v] - yp[v])))
    return out


def _daily_peak_under_series(
    y_true_2d: np.ndarray, y_pred_2d: np.ndarray, peak_thresh_mw: float
) -> np.ndarray:
    """Per-day mean peak-hour under-forecast shortfall (0 on days with no top-20% peak hours)."""
    n_days = y_true_2d.shape[0]
    out = np.zeros(n_days, dtype=float)
    for i in range(n_days):
        yt, yp = y_true_2d[i], y_pred_2d[i]
        v = np.isfinite(yt) & np.isfinite(yp) & (yt >= peak_thresh_mw)
        if np.any(v):
            out[i] = float(np.mean(np.maximum(0.0, yt[v] - yp[v])))
    return out


def _paired_stat(loss_cand: np.ndarray, loss_ref: np.ndarray) -> dict[str, float]:
    dm = diebold_mariano_test(loss_cand, loss_ref, horizon_lag=1, hac_max_lag=6)
    bb = paired_block_bootstrap_ci(loss_cand, loss_ref, block_size=7, n_boot=2000, seed=42)
    return {
        "delta_mean_mw": round(dm["mean_diff"], 2),
        "ci95_low_mw": round(bb["ci_low"], 2),
        "ci95_high_mw": round(bb["ci_high"], 2),
        "hln_dm_stat": round(dm["hln_dm_stat"], 3),
        "hln_dm_p": round(dm["p_value"], 4),
        "boot_p": round(bb["p_boot"], 4),
    }


def _tune_regional_thresholds_fast(
    df: pd.DataFrame,
    sub_train: DayAheadDispatchSchedule,
    sub_tune: DayAheadDispatchSchedule,
) -> tuple[float, float]:
    best_score = float("inf")
    best_pair = (10.0, 15.0)
    for th in (10.0, 13.0, 15.0, 18.0):
        for tc in (15.0, 18.0, 20.0, 22.0):
            if th > tc:
                continue
            tr = tune_regularized_forecaster(
                df, sub_train, sub_tune, penalty="ridge", n_trials=6,
                include_calendar=True,
                weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
                aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
                weather_feature_spec=WeatherFeatureSpec.PHYSICAL_HDD_CDD_INTERACT,
                load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
                hdd_base_temp_c=th, cdd_base_temp_c=tc,
            )
            sc = min(tr.val_mae_by_alpha.values())
            if sc < best_score:
                best_score = sc
                best_pair = (th, tc)
    return best_pair


def run_station3_experiments(config_path: str | Path | None = None) -> Path:
    cfg = load_config(config_path)
    proc_dir = resolve_project_path(cfg["data"]["processed_dir"])
    out_dir = resolve_project_path("results/station3")
    hourly_dir = out_dir / "hourly_predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    hourly_dir.mkdir(parents=True, exist_ok=True)

    n_trials = int(cfg["tuning"]["symmetric_budget_trials"])
    seeds: list[int] = [int(s) for s in cfg["project"]["random_seeds"]]
    peak_q = float(cfg["tasks"]["hourly"]["peak_load_quantile"])
    nwp_lag = int(cfg["dispatch"]["nwp_delivery_lag_hours"])

    all_metrics_rows: list[dict[str, Any]] = []
    all_stat_rows: list[dict[str, Any]] = []
    all_worst_days: list[pd.DataFrame] = []
    summary_payload: dict[str, Any] = {
        "protocol_note": (
            "Station 3 (RQ2) unified development-period comparison on 2022–2024. "
            "All tunable families receive an identical K=12 hyperparameter search budget "
            "on sub_train (2022-01-01..2023-06-29) -> sub_tune (2023-07-01..2023-12-31), "
            "refit locked best hyperparameters on dev_train (2022-01-01..2023-12-31, 723 days), "
            "and evaluate on dev_eval (2024-02-01..2024-12-31, 333 days = 7,992 hours). "
            "Hourly predictions are saved for every configuration. Full-year 2025 remains untouched."
        ),
        "grids": {},
    }

    for ba in ("ISNE", "ERCO"):
        print(f"\n==================== STATION 3 (RQ2): {ba} (2024 Dev Window) ====================")
        df = pd.read_csv(proc_dir / f"{ba.lower()}_hourly_2021_2025.csv")
        splits = build_unified_grid_splits(df, cfg)
        sub_tr, sub_tu, dev_tr, dev_ev = (
            splits.sub_train,
            splits.sub_tune,
            splits.dev_train,
            splits.dev_eval,
        )
        assert all(not d.startswith("2025") for d in dev_ev.target_dates), "2025 vault breach!"

        max_tr_row = int(dev_tr.target_indices_2d.max()) + 1
        insample_naive_mae = compute_insample_seasonal_naive_mae(
            df.iloc[:max_tr_row]["load_mw"].to_numpy(dtype=float), seasonal_period=168
        )
        y_ev_raw = df["load_mw"].to_numpy(dtype=float)[dev_ev.target_indices_2d]
        valid_y_flat = y_ev_raw[np.isfinite(y_ev_raw)]
        peak_thresh_mw = float(np.quantile(valid_y_flat, peak_q))

        preds_map: dict[str, np.ndarray] = {}

        def _record_run(
            tier: str,
            model_id: str,
            family: str,
            desc: str,
            preds_2d: np.ndarray,
            tuning_sec: float,
            fit_sec: float,
            infer_ms: float,
            selected_cfg: str,
            seed_mae_std: float = 0.0,
        ) -> None:
            key = f"{tier}__{model_id}"
            preds_map[key] = preds_2d
            y_nv = preds_map.get("Tier0_Baseline__Seasonal_Naive_168h", preds_2d)
            m = evaluate_peak_and_overall(
                y_ev_raw, preds_2d, y_naive_2d=y_nv,
                insample_naive_mae=insample_naive_mae, peak_quantile=peak_q,
            )
            h_frame = build_hourly_prediction_frame(
                df, dev_ev, preds_2d, grid=ba, model_id=model_id,
                info_tier=tier, nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q,
            )
            csv_name = f"{ba.lower()}__{tier.lower()}__{model_id.lower()}_2024.csv"
            save_hourly_predictions(h_frame, hourly_dir, csv_name)
            all_worst_days.append(summarize_worst_days(h_frame, top_k=5))

            all_metrics_rows.append(
                {
                    "grid": ba,
                    "info_tier": tier,
                    "model_family": family,
                    "model_id": model_id,
                    "description": desc,
                    "overall_mae_mw": round(m["mae"], 2),
                    "seed_mae_std_mw": round(seed_mae_std, 2),
                    "overall_rmse_mw": round(m["rmse"], 2),
                    "smape_pct": round(m["smape"], 3),
                    "mase": round(m["mase"], 4),
                    "overall_bias_mw": round(m["bias"], 2),
                    "offpeak80_mae_mw": round(m["offpeak80_mae_mw"], 2),
                    "peak20_mae_mw": round(m["peak20_mae_mw"], 2),
                    "peak20_bias_mw": round(m["peak20_bias_mw"], 2),
                    "peak20_under_mean_mw": round(m["peak20_under_mean_mw"], 2),
                    "peak20_over_mean_mw": round(m["peak20_over_mean_mw"], 2),
                    "peak20_under_rate_pct": round(m["peak20_under_rate_pct"], 2),
                    "skill_vs_naive_pct": round(0.0 if model_id == "Seasonal_Naive_168h" else m["skill_vs_naive_mae_pct"], 2),
                    "tuning_sec": round(tuning_sec, 2),
                    "fit_sec": round(fit_sec, 2),
                    "infer_ms_per_day": round(infer_ms, 3),
                    "selected_hyperparams": selected_cfg,
                    "hourly_csv": csv_name,
                }
            )
            print(
                f"      -> {model_id}: MAE={m['mae']:.2f} MW | Peak20_MAE={m['peak20_mae_mw']:.2f} MW "
                f"| Peak20_Under={m['peak20_under_mean_mw']:.2f} MW ({m['peak20_under_rate_pct']:.1f}%) "
                f"| fit={fit_sec:.1f}s",
                flush=True,
            )

        # --- Tier 0: Seasonal Naive ---
        y_naive = DayAheadSeasonalNaive("weekly_168").fit(df.iloc[:max_tr_row]).predict_schedule(df, dev_ev)
        _record_run(
            "Tier0_Baseline", "Seasonal_Naive_168h", "Naive",
            "Weekly Seasonal Naive (t - 168h <= 07:00 avail)",
            y_naive, 0.0, 0.0, 0.0, "period=168",
        )

        # Train-tuned regional thresholds on 2022-2023 (for Tier C transparent domain comparison)
        th_reg, tc_reg = _tune_regional_thresholds_fast(df, sub_tr, sub_tu)
        primary_curve = WeatherFeatureSpec.SPLINE if ba == "ISNE" else WeatherFeatureSpec.QUADRATIC
        primary_curve_label = "5-knot Spline" if ba == "ISNE" else "Quadratic T+T^2"

        # Define the 3 clean Information x Feature Tiers
        tiers: list[tuple[str, dict[str, Any], str]] = [
            (
                "TierA_NoWeather",
                dict(
                    include_calendar=True,
                    weather_info_mode=WeatherInfoMode.NONE,
                    aux_weather_mode=AuxWeatherMode.NONE,
                    weather_feature_spec=WeatherFeatureSpec.NONE,
                ),
                "Load + Calendar ONLY (no weather)",
            ),
            (
                "TierB_GFS_RawLinear",
                dict(
                    include_calendar=True,
                    weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
                    aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
                    weather_feature_spec=WeatherFeatureSpec.RAW_LINEAR,
                ),
                "Load + Calendar + Raw Linear GFS Temp + 5d-lag RH/rad",
            ),
            (
                "TierC_GFS_Nonlinear",
                dict(
                    include_calendar=True,
                    weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
                    aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
                    weather_feature_spec=primary_curve,
                ),
                f"Load + Calendar + Nonlinear GFS Temp ({primary_curve_label}) + 5d-lag RH/rad",
            ),
        ]

        for tier_name, tier_kw, tier_desc in tiers:
            print(f"\n  --- {ba} | {tier_name}: {tier_desc} ---")

            # 1. Ridge (Compact Aligned Lags)
            print("    [1/5] Tuning & fitting Ridge (Compact)...")
            tr_rg = tune_regularized_forecaster(
                df, sub_tr, sub_tu, penalty="ridge", n_trials=n_trials,
                load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, **tier_kw,
            )
            mod_rg = DirectRegularizedForecaster(
                penalty="ridge", alpha=tr_rg.best_alpha,
                load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, **tier_kw,
            ).fit(df, dev_tr)
            p_rg, lat_rg = mod_rg.predict_schedule(df, dev_ev)
            _record_run(
                tier_name, "Ridge_Compact", "Regularized_Linear",
                f"Ridge (14 aligned lags) | {tier_desc}",
                p_rg, tr_rg.tuning_time_sec, mod_rg.fit_time_sec_, lat_rg,
                f"alpha={tr_rg.best_alpha:.4g}",
            )

            # 1b. Ridge (Matched 168h History — exact sequence window match to LSTM!)
            print("    [1b/5] Tuning & fitting Ridge (168h Matched)...")
            tr_rg168 = tune_regularized_forecaster(
                df, sub_tr, sub_tu, penalty="ridge", n_trials=n_trials,
                load_history_mode=LoadHistoryMode.NESTED_168H_PLUS_ALIGNED, **tier_kw,
            )
            mod_rg168 = DirectRegularizedForecaster(
                penalty="ridge", alpha=tr_rg168.best_alpha,
                load_history_mode=LoadHistoryMode.NESTED_168H_PLUS_ALIGNED, **tier_kw,
            ).fit(df, dev_tr)
            p_rg168, lat_rg168 = mod_rg168.predict_schedule(df, dev_ev)
            _record_run(
                tier_name, "Ridge_Matched168h", "Regularized_Linear",
                f"Ridge (168h full lags + aligned) | {tier_desc}",
                p_rg168, tr_rg168.tuning_time_sec, mod_rg168.fit_time_sec_, lat_rg168,
                f"alpha={tr_rg168.best_alpha:.4g}",
            )

            # Additional Tier C transparent curves so Quadratic, Spline, Tuned-HDD/CDD, and LASSO are all saved hourly!
            if tier_name == "TierC_GFS_Nonlinear":
                alt_curve = WeatherFeatureSpec.QUADRATIC if ba == "ISNE" else WeatherFeatureSpec.SPLINE
                alt_id = "Ridge_Compact_Quadratic" if ba == "ISNE" else "Ridge_Compact_Spline5"
                alt_kw = dict(tier_kw, weather_feature_spec=alt_curve)
                tr_alt = tune_regularized_forecaster(
                    df, sub_tr, sub_tu, penalty="ridge", n_trials=n_trials,
                    load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, **alt_kw,
                )
                mod_alt = DirectRegularizedForecaster(
                    penalty="ridge", alpha=tr_alt.best_alpha,
                    load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, **alt_kw,
                ).fit(df, dev_tr)
                p_alt, lat_alt = mod_alt.predict_schedule(df, dev_ev)
                _record_run(
                    tier_name, alt_id, "Regularized_Linear",
                    f"Ridge ({alt_curve.value}) | GFS + 5dAux",
                    p_alt, tr_alt.tuning_time_sec, mod_alt.fit_time_sec_, lat_alt,
                    f"alpha={tr_alt.best_alpha:.4g}",
                )

                # Train-Tuned Regional Degree-Day + Interactions Ridge
                dd_kw = dict(
                    tier_kw,
                    weather_feature_spec=WeatherFeatureSpec.PHYSICAL_HDD_CDD_INTERACT,
                    hdd_base_temp_c=th_reg,
                    cdd_base_temp_c=tc_reg,
                )
                tr_dd = tune_regularized_forecaster(
                    df, sub_tr, sub_tu, penalty="ridge", n_trials=n_trials,
                    load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, **dd_kw,
                )
                mod_dd = DirectRegularizedForecaster(
                    penalty="ridge", alpha=tr_dd.best_alpha,
                    load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, **dd_kw,
                ).fit(df, dev_tr)
                p_dd, lat_dd = mod_dd.predict_schedule(df, dev_ev)
                _record_run(
                    tier_name, "Ridge_Tuned_HDD_CDD_Interact", "Regularized_Linear",
                    f"Ridge (Train-tuned {th_reg}C/{tc_reg}C HDD/CDD + Interact)",
                    p_dd, tr_dd.tuning_time_sec, mod_dd.fit_time_sec_, lat_dd,
                    f"alpha={tr_dd.best_alpha:.4g}, base=({th_reg},{tc_reg})",
                )

                # LASSO on primary nonlinear curve
                tr_la = tune_regularized_forecaster(
                    df, sub_tr, sub_tu, penalty="lasso", n_trials=n_trials,
                    load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, **tier_kw,
                )
                mod_la = DirectRegularizedForecaster(
                    penalty="lasso", alpha=tr_la.best_alpha,
                    load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, **tier_kw,
                ).fit(df, dev_tr)
                p_la, lat_la = mod_la.predict_schedule(df, dev_ev)
                _record_run(
                    tier_name, "LASSO_Compact", "Regularized_Linear",
                    f"LASSO (14 aligned lags) | {tier_desc}",
                    p_la, tr_la.tuning_time_sec, mod_la.fit_time_sec_, lat_la,
                    f"alpha={tr_la.best_alpha:.4g}",
                )

            # 2. Statistical Dynamic Regression with SARIMA/ARIMA Errors
            print("    [2/5] Tuning & fitting Hourwise SARIMAX (K=12)...", flush=True)
            tr_sar = tune_sarimax_forecaster(
                df, sub_tr, sub_tu, n_trials=n_trials, maxiter=18, **tier_kw
            )
            mod_sar = HourwiseSARIMAXForecaster(
                sarimax_spec=tr_sar.best_spec, maxiter=25, **tier_kw
            ).fit(df, dev_tr)
            p_sar, lat_sar = mod_sar.predict_schedule(df, dev_ev)
            _record_run(
                tier_name, "SARIMAX_DynamicReg", "Statistical_ARIMA",
                f"Hourwise Dynamic Regression + SARIMA Errors | {tier_desc}",
                p_sar, tr_sar.tuning_time_sec, mod_sar.fit_time_sec_, lat_sar,
                f"order={tr_sar.best_spec['order']}, seasonal={tr_sar.best_spec['seasonal_order']}",
            )

            # 3. Histogram Gradient-Boosted Trees (Compact & 168h Matched)
            print("    [3/5] Tuning & fitting HistGradientBoosting (Compact, K=12)...")
            tr_gb = tune_histgb_forecaster(
                df, sub_tr, sub_tu, n_trials=n_trials,
                load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, **tier_kw,
            )
            mod_gb = DirectHistGBForecaster(
                gbdt_params=tr_gb.best_params,
                load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, **tier_kw,
            ).fit(df, dev_tr)
            p_gb, lat_gb = mod_gb.predict_schedule(df, dev_ev)
            _record_run(
                tier_name, "HistGB_Compact", "Gradient_Boosted_Trees",
                f"HistGradientBoosting (14 aligned lags) | {tier_desc}",
                p_gb, tr_gb.tuning_time_sec, mod_gb.fit_time_sec_, lat_gb,
                f"loss={tr_gb.best_params['loss']}, leaves={tr_gb.best_params['max_leaf_nodes']}, lr={tr_gb.best_params['learning_rate']}",
            )

            if tier_name == "TierC_GFS_Nonlinear":
                print("    [3b/5] Tuning & fitting HistGradientBoosting (168h Matched, K=12)...")
                tr_gb168 = tune_histgb_forecaster(
                    df, sub_tr, sub_tu, n_trials=n_trials,
                    load_history_mode=LoadHistoryMode.NESTED_168H_PLUS_ALIGNED, **tier_kw,
                )
                mod_gb168 = DirectHistGBForecaster(
                    gbdt_params=tr_gb168.best_params,
                    load_history_mode=LoadHistoryMode.NESTED_168H_PLUS_ALIGNED, **tier_kw,
                ).fit(df, dev_tr)
                p_gb168, lat_gb168 = mod_gb168.predict_schedule(df, dev_ev)
                _record_run(
                    tier_name, "HistGB_Matched168h", "Gradient_Boosted_Trees",
                    f"HistGradientBoosting (168h full lags + aligned) | {tier_desc}",
                    p_gb168, tr_gb168.tuning_time_sec, mod_gb168.fit_time_sec_, lat_gb168,
                    f"loss={tr_gb168.best_params['loss']}, leaves={tr_gb168.best_params['max_leaf_nodes']}",
                )

            # 4. PyTorch Sequence-to-MultiHorizon LSTM (K=12 tuning + 3 independent seeds!)
            print(f"    [4/5] Tuning PyTorch LSTM (K={n_trials}) & evaluating {len(seeds)} seeds...")
            tr_ls = tune_lstm_forecaster(
                df, sub_tr, sub_tu, n_trials=n_trials, max_epochs=28, patience=6, seed=seeds[0], **tier_kw
            )
            seed_preds: list[np.ndarray] = []
            seed_metric_dicts: list[dict[str, float]] = []
            fit_times, lat_times = [], []
            for sd in seeds:
                mod_ls = DayAheadLSTMForecaster(
                    lstm_params=tr_ls.best_params, max_epochs=40, patience=8, seed=sd, **tier_kw
                ).fit(df, dev_tr)
                p_sd, lat_sd = mod_ls.predict_schedule(df, dev_ev)
                seed_preds.append(p_sd)
                fit_times.append(mod_ls.fit_time_sec_)
                lat_times.append(lat_sd)
                m_sd = evaluate_peak_and_overall(
                    y_ev_raw, p_sd, y_naive_2d=y_naive,
                    insample_naive_mae=insample_naive_mae, peak_quantile=peak_q,
                )
                seed_metric_dicts.append({"mae": m_sd["mae"], "peak20_mae": m_sd["peak20_mae_mw"]})
                # Also save individual seed hourly CSV in Tier C for reproducibility audit
                if tier_name == "TierC_GFS_Nonlinear":
                    hf_sd = build_hourly_prediction_frame(
                        df, dev_ev, p_sd, grid=ba, model_id=f"LSTM_seed{sd}",
                        info_tier=tier_name, nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q,
                    )
                    save_hourly_predictions(
                        hf_sd, hourly_dir, f"{ba.lower()}__{tier_name.lower()}__lstm_seed{sd}_2024.csv"
                    )

            agg_sd = aggregate_seed_metrics(seed_metric_dicts)
            # Record both single-seed mean performance AND 3-seed ensemble prediction
            p_ls_ens = np.mean(np.stack(seed_preds, axis=0), axis=0)
            # Report Seed-0 representative hourly trajectory with multi-seed std recorded, PLUS 3-seed average!
            _record_run(
                tier_name, "LSTM_SingleSeed_Rep", "Deep_LSTM",
                f"PyTorch Seq2MultiHorizon LSTM (seed={seeds[0]}; 3-seed mean={agg_sd['mae_mean']:.2f}±{agg_sd['mae_std']:.2f} MW)",
                seed_preds[0], tr_ls.tuning_time_sec, float(np.mean(fit_times)), float(np.mean(lat_times)),
                f"h={tr_ls.best_params['hidden_size']}, L={tr_ls.best_params['num_layers']}, loss={tr_ls.best_params['loss']}",
                seed_mae_std=float(agg_sd["mae_std"]),
            )
            _record_run(
                tier_name, "LSTM_3Seed_Ensemble", "Deep_LSTM",
                f"PyTorch LSTM 3-Seed Mean Ensemble ({seeds})",
                p_ls_ens, tr_ls.tuning_time_sec, float(np.sum(fit_times)), float(np.sum(lat_times)),
                f"3-seed ensemble of best trial #{tr_ls.best_trial_idx}",
                seed_mae_std=float(agg_sd["mae_std"]),
            )

            # 5. Equal-Weight Cross-Family Combination in Tier C (Ridge + HistGB + LSTM_seed0)
            if tier_name == "TierC_GFS_Nonlinear":
                p_comb = (p_rg + p_gb + seed_preds[0]) / 3.0
                _record_run(
                    tier_name, "EqualComb_Ridge_HistGB_LSTM", "Forecast_Combination",
                    "Equal-weight combination of Ridge_Compact + HistGB_Compact + LSTM_seed42",
                    p_comb, 0.0, 0.0, 0.0, "weights=(1/3, 1/3, 1/3)",
                )

        # Paired significance tests (Daily MAE AND Daily Peak-Hour Under-Forecast Shortfall!)
        comparisons = [
            # Tier A (No Weather): Does architecture help without weather?
            ("TierA: SARIMAX vs Ridge_Compact", "TierA_NoWeather__SARIMAX_DynamicReg", "TierA_NoWeather__Ridge_Compact"),
            ("TierA: HistGB vs Ridge_Compact", "TierA_NoWeather__HistGB_Compact", "TierA_NoWeather__Ridge_Compact"),
            ("TierA: LSTM (seed42) vs Ridge_Matched168h", "TierA_NoWeather__LSTM_SingleSeed_Rep", "TierA_NoWeather__Ridge_Matched168h"),
            # Tier B (Raw Linear GFS Weather): Do nonlinear architectures discover the thermal curve automatically?
            ("TierB (Raw Linear Weather): HistGB vs Ridge_Compact", "TierB_GFS_RawLinear__HistGB_Compact", "TierB_GFS_RawLinear__Ridge_Compact"),
            ("TierB (Raw Linear Weather): LSTM (seed42) vs Ridge_Compact", "TierB_GFS_RawLinear__LSTM_SingleSeed_Rep", "TierB_GFS_RawLinear__Ridge_Compact"),
            ("TierB (Raw Linear Weather): LSTM (3-seed ens) vs Ridge_Compact", "TierB_GFS_RawLinear__LSTM_3Seed_Ensemble", "TierB_GFS_RawLinear__Ridge_Compact"),
            ("TierB (Raw Linear Weather): SARIMAX vs Ridge_Compact", "TierB_GFS_RawLinear__SARIMAX_DynamicReg", "TierB_GFS_RawLinear__Ridge_Compact"),
            # Tier C (Engineered Nonlinear Weather): How much architecture gain remains once linear models get curves?
            ("TierC (Nonlinear Weather): HistGB vs Ridge_Compact", "TierC_GFS_Nonlinear__HistGB_Compact", "TierC_GFS_Nonlinear__Ridge_Compact"),
            ("TierC (Nonlinear Weather): HistGB_168h vs Ridge_Matched168h", "TierC_GFS_Nonlinear__HistGB_Matched168h", "TierC_GFS_Nonlinear__Ridge_Matched168h"),
            ("TierC (Nonlinear Weather): LSTM (seed42) vs Ridge_Compact", "TierC_GFS_Nonlinear__LSTM_SingleSeed_Rep", "TierC_GFS_Nonlinear__Ridge_Compact"),
            ("TierC (Nonlinear Weather): LSTM (seed42) vs Ridge_Matched168h", "TierC_GFS_Nonlinear__LSTM_SingleSeed_Rep", "TierC_GFS_Nonlinear__Ridge_Matched168h"),
            ("TierC (Nonlinear Weather): LSTM (3-seed ens) vs Ridge_Compact", "TierC_GFS_Nonlinear__LSTM_3Seed_Ensemble", "TierC_GFS_Nonlinear__Ridge_Compact"),
            ("TierC (Nonlinear Weather): SARIMAX vs Ridge_Compact", "TierC_GFS_Nonlinear__SARIMAX_DynamicReg", "TierC_GFS_Nonlinear__Ridge_Compact"),
            ("TierC (Nonlinear Weather): EqualComb vs Best Single Ridge_Compact", "TierC_GFS_Nonlinear__EqualComb_Ridge_HistGB_LSTM", "TierC_GFS_Nonlinear__Ridge_Compact"),
            # Feature Engineering vs Architecture Cross-Tier Test:
            ("Feature Curve (TierC Ridge) vs Raw-Weather Tree (TierB HistGB)", "TierC_GFS_Nonlinear__Ridge_Compact", "TierB_GFS_RawLinear__HistGB_Compact"),
            ("Feature Curve (TierC Ridge) vs Raw-Weather LSTM (TierB LSTM)", "TierC_GFS_Nonlinear__Ridge_Compact", "TierB_GFS_RawLinear__LSTM_SingleSeed_Rep"),
        ]

        for label, cand_k, ref_k in comparisons:
            mae_st = _paired_stat(
                _daily_mae_series(y_ev_raw, preds_map[cand_k]),
                _daily_mae_series(y_ev_raw, preds_map[ref_k]),
            )
            pk_st = _paired_stat(
                _daily_peak_under_series(y_ev_raw, preds_map[cand_k], peak_thresh_mw),
                _daily_peak_under_series(y_ev_raw, preds_map[ref_k], peak_thresh_mw),
            )
            all_stat_rows.append(
                {
                    "grid": ba,
                    "comparison": label,
                    "candidate": cand_k,
                    "reference": ref_k,
                    "delta_daily_mae_mw": mae_st["delta_mean_mw"],
                    "mae_ci95_low": mae_st["ci95_low_mw"],
                    "mae_ci95_high": mae_st["ci95_high_mw"],
                    "mae_hln_dm_p": mae_st["hln_dm_p"],
                    "delta_daily_peak20_under_mw": pk_st["delta_mean_mw"],
                    "peak_under_ci95_low": pk_st["ci95_low_mw"],
                    "peak_under_ci95_high": pk_st["ci95_high_mw"],
                    "peak_under_hln_dm_p": pk_st["hln_dm_p"],
                }
            )

        summary_payload["grids"][ba] = {
            "n_dev_train_days": len(dev_tr),
            "n_dev_eval_days": len(dev_ev),
            "peak20_threshold_mw": round(peak_thresh_mw, 2),
            "insample_weekly_naive_mae_mw": round(insample_naive_mae, 2),
            "train_tuned_regional_thresholds_c": [th_reg, tc_reg],
        }

    pd.DataFrame(all_metrics_rows).to_csv(out_dir / "rq2_model_comparison_2024.csv", index=False)
    pd.DataFrame(all_stat_rows).to_csv(out_dir / "rq2_paired_significance_2024.csv", index=False)
    pd.concat(all_worst_days, ignore_index=True).to_csv(
        out_dir / "rq2_worst_days_audit_2024.csv", index=False
    )

    summary_path = out_dir / "station3_summary_2024.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"\n[Station 3] Complete! Metrics, paired tests, worst-day audit, and hourly CSVs saved to {out_dir}")
    return summary_path


def _load_saved_preds_2d(csv_path: Path, n_days: int) -> np.ndarray:
    d = pd.read_csv(csv_path)
    return d["y_pred_mw"].to_numpy(dtype=float).reshape(n_days, 24)


def _format_full_metric_row(
    ba: str,
    tier: str,
    family: str,
    model_id: str,
    desc: str,
    m: dict[str, float],
    tuning_sec: float,
    fit_sec: float,
    infer_ms: float,
    selected_cfg: str,
    csv_name: str,
    seed_mae_std: float = 0.0,
    param_train_days: int | str = 723,
) -> dict[str, Any]:
    return {
        "grid": ba,
        "info_tier": tier,
        "model_family": family,
        "model_id": model_id,
        "description": desc,
        "param_train_days": param_train_days,
        "n_valid_hours": int(m["n_valid_hours"]),
        "overall_mae_mw": round(m["mae"], 2),
        "seed_mae_std_mw": round(seed_mae_std, 2),
        "overall_rmse_mw": round(m["rmse"], 2),
        "smape_pct": round(m["smape"], 3),
        "mase": round(m["mase"], 4),
        "overall_bias_mw": round(m["bias"], 2),
        "overall_under_mean_mw": round(m["overall_under_mean_mw"], 2),
        "overall_over_mean_mw": round(m["overall_over_mean_mw"], 2),
        "overall_over_rate_pct": round(m["overall_over_rate_pct"], 2),
        "offpeak80_mae_mw": round(m["offpeak80_mae_mw"], 2),
        "n_peak20_hours": int(m["n_peak20_hours"]),
        "peak20_mae_mw": round(m["peak20_mae_mw"], 2),
        "peak20_bias_mw": round(m["peak20_bias_mw"], 2),
        "peak20_under_mean_mw": round(m["peak20_under_mean_mw"], 2),
        "peak20_over_mean_mw": round(m["peak20_over_mean_mw"], 2),
        "peak20_under_rate_pct": round(m["peak20_under_rate_pct"], 2),
        "peak5_mae_mw": round(m["peak5_mae_mw"], 2),
        "peak5_bias_mw": round(m["peak5_bias_mw"], 2),
        "peak5_under_mean_mw": round(m["peak5_under_mean_mw"], 2),
        "peak5_over_mean_mw": round(m["peak5_over_mean_mw"], 2),
        "peak5_under_rate_pct": round(m["peak5_under_rate_pct"], 2),
        "peak1_mae_mw": round(m["peak1_mae_mw"], 2),
        "peak1_bias_mw": round(m["peak1_bias_mw"], 2),
        "peak1_under_mean_mw": round(m["peak1_under_mean_mw"], 2),
        "peak1_over_mean_mw": round(m["peak1_over_mean_mw"], 2),
        "peak1_under_rate_pct": round(m["peak1_under_rate_pct"], 2),
        "skill_vs_naive_pct": round(0.0 if model_id == "Seasonal_Naive_168h" else m["skill_vs_naive_mae_pct"], 2),
        "tuning_sec": round(tuning_sec, 2),
        "fit_sec": round(fit_sec, 2),
        "infer_ms_per_day": round(infer_ms, 3),
        "selected_hyperparams": selected_cfg,
        "hourly_csv": csv_name,
    }


def _single_factor_case_counterfactuals(
    df: pd.DataFrame,
    dev_tr: DayAheadDispatchSchedule,
    dev_ev: DayAheadDispatchSchedule,
    ba: str,
    curve_spec: WeatherFeatureSpec,
    alpha: float,
    cases: list[tuple[str, int]],
) -> list[dict[str, Any]]:
    """Run exact single-factor counterfactual perturbations on frozen dev_train Ridge model."""
    kw = dict(
        include_calendar=True,
        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
        aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
        weather_feature_spec=curve_spec,
        load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
    )
    mod = DirectRegularizedForecaster(penalty="ridge", alpha=alpha, **kw).fit(df, dev_tr)
    clean_base = mod.pipelines_[0].impute_causal_inputs(df)
    results: list[dict[str, Any]] = []

    for date_str, hr in cases:
        if date_str not in dev_ev.target_dates:
            continue
        d_pos = dev_ev.target_dates.index(date_str)
        av_i = np.array([dev_ev.load_avail_indices[d_pos]], dtype=int)
        dp_i = np.array([dev_ev.dispatch_indices[d_pos]], dtype=int)
        tg_i = np.array([dev_ev.target_indices_2d[d_pos, hr]], dtype=int)

        pipe_h = mod.pipelines_[hr]
        est_h = mod.estimators_[hr]
        mat_base = pipe_h.build_dispatch_step_xy(df, av_i, dp_i, tg_i, horizon_step=hr + 1)
        pred_base = float(pipe_h.inverse_scale_target(est_h.predict(pipe_h.transform_features(mat_base.X)))[0])
        y_true = float(mat_base.y_raw[0])
        base_err = pred_base - y_true

        # Factor 1: Holiday indicator flipped to 0 (single-factor)
        df_nohol = df.copy()
        df_nohol.loc[tg_i[0], "is_holiday"] = 0
        mat_nh = pipe_h.build_dispatch_step_xy(df_nohol, av_i, dp_i, tg_i, horizon_step=hr + 1)
        pred_nohol = float(pipe_h.inverse_scale_target(est_h.predict(pipe_h.transform_features(mat_nh.X)))[0])

        # Factor 2: Swap ONLY GFS forecast temp -> realized ERA5 temp at target hour
        df_era_t = df.copy()
        era_t = float(df.loc[tg_i[0], "temperature_c"])
        df_era_t.loc[tg_i[0], "fcst_temp_d1_c"] = era_t
        df_era_t.loc[tg_i[0], "fcst_temp_d2_c"] = era_t
        mat_et = pipe_h.build_dispatch_step_xy(df_era_t, av_i, dp_i, tg_i, horizon_step=hr + 1)
        pred_era_t = float(pipe_h.inverse_scale_target(est_h.predict(pipe_h.transform_features(mat_et.X)))[0])

        # Factor 3: Swap ONLY 5d-lag RH & radiation -> target-hour realized ERA5 RH & radiation
        mat_rh = mat_base.X.copy()
        fnames = list(mat_base.feature_names)
        if "relative_humidity_pct" in fnames:
            mat_rh[0, fnames.index("relative_humidity_pct")] = float(clean_base.loc[tg_i[0], "relative_humidity_pct"])
        if "radiation_total" in fnames:
            mat_rh[0, fnames.index("radiation_total")] = float(clean_base.loc[tg_i[0], "radiation_total"])
        pred_era_aux = float(pipe_h.inverse_scale_target(est_h.predict(pipe_h.transform_features(mat_rh)))[0])

        # Factor 4: Exact additive feature-group contributions relative to dev_train mean
        y_mean = float(pipe_h.target_scaler_.mean_[0])
        y_std = float(pipe_h.target_scaler_.scale_[0])
        z_x = pipe_h.transform_features(mat_base.X)[0]
        contrib_mw = est_h.coef_.ravel() * z_x * y_std
        grp = {"load_lags_mw": 0.0, "calendar_mw": 0.0, "temp_curve_mw": 0.0, "aux_rh_rad_mw": 0.0}
        for nm, val in zip(fnames, contrib_mw):
            if nm.startswith("load_"):
                grp["load_lags_mw"] += float(val)
            elif nm in ("relative_humidity_pct", "radiation_total"):
                grp["aux_rh_rad_mw"] += float(val)
            elif "temp" in nm or "hdd" in nm or "cdd" in nm:
                grp["temp_curve_mw"] += float(val)
            else:
                grp["calendar_mw"] += float(val)

        # Inspect actual anchor/lag load context
        from src.features.pipeline import latest_causal_same_hour_indices
        anc_d = int(latest_causal_same_hour_indices(tg_i, av_i, period=24)[0])
        anc_w = int(latest_causal_same_hour_indices(tg_i, av_i, period=168)[0])

        results.append(
            {
                "grid": ba,
                "local_date": date_str,
                "local_hour": hr,
                "is_holiday": int(df.loc[tg_i[0], "is_holiday"]),
                "is_weekend": int(df.loc[tg_i[0], "is_weekend"]),
                "gfs_temp_c": round(float(df.loc[tg_i[0], "fcst_temp_d2_c" if (tg_i[0] - dp_i[0]) > 19 else "fcst_temp_d1_c"]), 2),
                "era5_temp_c": round(era_t, 2),
                "y_true_mw": round(y_true, 1),
                "ridge_pred_mw": round(pred_base, 1),
                "ridge_error_mw": round(base_err, 1),
                "anchor_same_hr_date": str(df.loc[anc_d, "local_date"]),
                "anchor_same_hr_load_mw": round(float(clean_base.loc[anc_d, "load_mw"]), 1),
                "prev1w_same_hr_date": str(df.loc[anc_w, "local_date"]),
                "prev1w_same_hr_load_mw": round(float(clean_base.loc[anc_w, "load_mw"]), 1),
                "delta_if_holiday_flipped_to_0_mw": round(pred_nohol - pred_base, 1),
                "delta_if_gfs_temp_swapped_to_era5_mw": round(pred_era_t - pred_base, 1),
                "delta_if_aux_rh_rad_swapped_to_era5_mw": round(pred_era_aux - pred_base, 1),
                "train_mean_load_at_hr_mw": round(y_mean, 1),
                "additive_decomp_from_train_mean_mw": {k: round(v, 1) for k, v in grp.items()},
            }
        )
    return results


def run_station3_supplemental_verification(config_path: str | Path | None = None) -> Path:
    """Execute all 6 targeted pre-Station-4 audits without touching 2025 forecast errors."""
    cfg = load_config(config_path)
    proc_dir = resolve_project_path(cfg["data"]["processed_dir"])
    raw_dir = resolve_project_path(cfg["data"]["raw_dir"])
    out_dir = resolve_project_path("results/station3")
    hourly_dir = out_dir / "hourly_predictions"

    base_df = pd.read_csv(out_dir / "rq2_model_comparison_2024.csv")
    # Preserve only the original 48 baseline rows if re-running supplement
    supp_ids = {
        "LSTM_723d_FullRefit_Rep",
        "LSTM_723d_FullRefit_3SeedEns",
        "SARIMAX_Strict723d_Mask",
        "SARIMAX_d0_Control",
        "SARIMAX_d1_Control",
        "Ridge_Differenced",
        "EIA930_BA_DayAhead_Forecast",
    }
    base_df = base_df[~base_df["model_id"].isin(supp_ids)].copy()

    seeds: list[int] = [int(s) for s in cfg["project"]["random_seeds"]]
    peak_q = float(cfg["tasks"]["hourly"]["peak_load_quantile"])
    nwp_lag = int(cfg["dispatch"]["nwp_delivery_lag_hours"])
    n_trials = int(cfg["tuning"]["symmetric_budget_trials"])

    # Load 2024 EIA-930 official BA forecasts (strictly 2024 dev window)
    eia_fcst_path = raw_dir / "eia930_ba_forecast_2024_dev.csv"
    eia_raw = pd.read_csv(eia_fcst_path) if eia_fcst_path.exists() else None

    updated_rows: list[dict[str, Any]] = []
    updated_stat_rows: list[dict[str, Any]] = []
    worst_frames: list[pd.DataFrame] = []
    summary_payload: dict[str, Any] = {
        "protocol_note": (
            "Station 3 (RQ2) unified development-period evaluation + pre-Station-4 fairness, "
            "differencing, tail-metric, counterfactual, and EIA-930 BA reference audits. "
            "dev_train spans 2022-01-01..2023-12-28 (723 GFS-valid non-DST days = 17,352 target hours; "
            "4 DST dates excluded; 2023-12-29..31 excluded due to missing archived GFS temperature). "
            "dev_eval spans 2024-02-01..2024-12-31 (333 non-DST days = 7,992 valid hourly targets, 0 missing). "
            "Full-year 2025 (363 days) remains completely untouched."
        ),
        "grids": {},
        "sarimax_d0_vs_d1_ablation": [],
        "single_factor_case_audits": [],
        "case_day_with_eia930_ref": [],
    }

    for ba in ("ISNE", "ERCO"):
        print(f"\n================ SUPPLEMENTAL VERIFICATION: {ba} (2024 Dev) ================", flush=True)
        df = pd.read_csv(proc_dir / f"{ba.lower()}_hourly_2021_2025.csv")
        splits = build_unified_grid_splits(df, cfg)
        sub_tr, sub_tu, dev_tr, dev_ev = splits.sub_train, splits.sub_tune, splits.dev_train, splits.dev_eval
        assert all(not d.startswith("2025") for d in dev_ev.target_dates), "2025 vault breach!"

        n_days = len(dev_ev)
        max_tr_row = int(dev_tr.target_indices_2d.max()) + 1
        insample_naive_mae = compute_insample_seasonal_naive_mae(
            df.iloc[:max_tr_row]["load_mw"].to_numpy(dtype=float), seasonal_period=168
        )
        y_ev_raw = df["load_mw"].to_numpy(dtype=float)[dev_ev.target_indices_2d]
        y_naive = _load_saved_preds_2d(
            hourly_dir / f"{ba.lower()}__tier0_baseline__seasonal_naive_168h_2024.csv", n_days
        )

        preds_map: dict[str, np.ndarray] = {}

        # 1. Re-score ALL existing 24 baseline rows per grid from their saved hourly CSVs with Top-5% / Top-1% & over-forecasting metrics!
        sub_base = base_df[base_df["grid"] == ba]
        for _, r in sub_base.iterrows():
            csv_name = str(r["hourly_csv"])
            p_2d = _load_saved_preds_2d(hourly_dir / csv_name, n_days)
            key = f"{r['info_tier']}__{r['model_id']}"
            preds_map[key] = p_2d
            m = evaluate_peak_and_overall(
                y_ev_raw, p_2d, y_naive_2d=y_naive, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q
            )
            # Record exact parameter training days accurately (Item 1)
            mid = str(r["model_id"])
            if mid.startswith("EqualComb"):
                tr_days: int | str = "723_and_614"
            elif "LSTM" in mid:
                tr_days = 614
            elif "SARIMAX" in mid:
                tr_days = "727_cal_slots"
            elif mid == "Seasonal_Naive_168h":
                tr_days = 0
            else:
                tr_days = 723
            updated_rows.append(
                _format_full_metric_row(
                    ba, str(r["info_tier"]), str(r["model_family"]), mid, str(r["description"]),
                    m, float(r["tuning_sec"]), float(r["fit_sec"]), float(r["infer_ms_per_day"]),
                    str(r["selected_hyperparams"]), csv_name, float(r["seed_mae_std_mw"]),
                    param_train_days=tr_days,
                )
            )
            hf = pd.read_csv(hourly_dir / csv_name)
            worst_frames.append(summarize_worst_days(hf, top_k=5))

        primary_curve = WeatherFeatureSpec.SPLINE if ba == "ISNE" else WeatherFeatureSpec.QUADRATIC
        tier_c_kw = dict(
            include_calendar=True,
            weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
            aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
            weather_feature_spec=primary_curve,
        )

        def _save_and_append(
            tier: str,
            model_id: str,
            family: str,
            desc: str,
            p_2d: np.ndarray,
            tuning_sec: float,
            fit_sec: float,
            infer_ms: float,
            selected_cfg: str,
            param_train_days: int | str,
            seed_mae_std: float = 0.0,
        ) -> None:
            key = f"{tier}__{model_id}"
            preds_map[key] = p_2d
            m = evaluate_peak_and_overall(
                y_ev_raw, p_2d, y_naive_2d=y_naive, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q
            )
            csv_name = f"{ba.lower()}__{tier.lower()}__{model_id.lower()}_2024.csv"
            hf = build_hourly_prediction_frame(
                df, dev_ev, p_2d, grid=ba, model_id=model_id,
                info_tier=tier, nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q,
            )
            save_hourly_predictions(hf, hourly_dir, csv_name)
            worst_frames.append(summarize_worst_days(hf, top_k=5))
            updated_rows.append(
                _format_full_metric_row(
                    ba, tier, family, model_id, desc, m, tuning_sec, fit_sec, infer_ms,
                    selected_cfg, csv_name, seed_mae_std=seed_mae_std, param_train_days=param_train_days,
                )
            )
            print(
                f"  -> {model_id} ({param_train_days}d): MAE={m['mae']:.2f} | Bias={m['bias']:+.2f} "
                f"| Pk20_U={m['peak20_under_mean_mw']:.1f} ({m['peak20_under_rate_pct']:.1f}%) "
                f"| Pk5_U={m['peak5_under_mean_mw']:.1f} | Pk1_U={m['peak1_under_mean_mw']:.1f}",
                flush=True,
            )

        # 2. Item 1a: LSTM Full 723-Day Refit Fairness Sensitivity (3 seeds, locked Station 3 best trial!)
        print("  [Audit 1a] LSTM 723-day full-train refit (3 seeds)...", flush=True)
        locked_lstm_idx = 0 if ba == "ISNE" else 6
        locked_lstm_params = dict(LSTM_CANDIDATES_12[locked_lstm_idx])
        locked_tune_sec = float(
            sub_base[(sub_base["info_tier"] == "TierC_GFS_Nonlinear") & (sub_base["model_id"] == "LSTM_SingleSeed_Rep")]["tuning_sec"].iloc[0]
        )
        refit_preds, refit_metrics, refit_times, refit_lats, refit_epochs = [], [], [], [], []
        for sd in seeds:
            mod_r = DayAheadLSTMForecaster(
                lstm_params=locked_lstm_params, max_epochs=40, patience=8,
                refit_full_train=True, seed=sd, **tier_c_kw,
            ).fit(df, dev_tr)
            assert mod_r.n_param_train_days_ == len(dev_tr)
            p_sd, lat_sd = mod_r.predict_schedule(df, dev_ev)
            refit_preds.append(p_sd)
            refit_times.append(mod_r.fit_time_sec_)
            refit_lats.append(lat_sd)
            refit_epochs.append(mod_r.best_epoch_)
            m_sd = evaluate_peak_and_overall(
                y_ev_raw, p_sd, y_naive_2d=y_naive, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q
            )
            refit_metrics.append({"mae": m_sd["mae"], "peak20_mae": m_sd["peak20_mae_mw"]})
            hf_sd = build_hourly_prediction_frame(
                df, dev_ev, p_sd, grid=ba, model_id=f"LSTM_723d_seed{sd}",
                info_tier="TierC_GFS_Nonlinear", nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q,
            )
            save_hourly_predictions(
                hf_sd, hourly_dir, f"{ba.lower()}__tierc_gfs_nonlinear__lstm_723d_seed{sd}_2024.csv"
            )
        agg_r = aggregate_seed_metrics(refit_metrics)
        _save_and_append(
            "TierC_GFS_Nonlinear", "LSTM_723d_FullRefit_Rep", "Deep_LSTM",
            f"LSTM Full 723d Refit (seed=42; 3-seed mean={agg_r['mae_mean']:.2f}±{agg_r['mae_std']:.2f} MW; epochs={refit_epochs})",
            refit_preds[0], locked_tune_sec, float(np.mean(refit_times)), float(np.mean(refit_lats)),
            f"trial #{locked_lstm_idx}, refit_full=723d, ep={refit_epochs}", 723, seed_mae_std=float(agg_r["mae_std"]),
        )
        _save_and_append(
            "TierC_GFS_Nonlinear", "LSTM_723d_FullRefit_3SeedEns", "Deep_LSTM",
            f"LSTM Full 723d Refit 3-Seed Ensemble ({seeds})",
            np.mean(np.stack(refit_preds, axis=0), axis=0),
            locked_tune_sec, float(np.sum(refit_times)), float(np.sum(refit_lats)),
            f"3-seed ensemble of 723d full refit trial #{locked_lstm_idx}", 723, seed_mae_std=float(agg_r["mae_std"]),
        )

        # 3. Item 1b: SARIMAX Strict 723-Day Schedule Mask Fairness Check (masking 4 DST days to NaN)
        print("  [Audit 1b] SARIMAX strict 723-day schedule mask sensitivity...", flush=True)
        best_sar_spec = (
            {"order": (2, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"}
            if ba == "ISNE"
            else {"order": (1, 1, 1), "seasonal_order": (0, 0, 0, 7), "trend": "n"}
        )
        sar_tune_sec = float(
            sub_base[(sub_base["info_tier"] == "TierC_GFS_Nonlinear") & (sub_base["model_id"] == "SARIMAX_DynamicReg")]["tuning_sec"].iloc[0]
        )
        mod_sm = HourwiseSARIMAXForecaster(
            sarimax_spec=best_sar_spec, maxiter=25, strict_schedule_mask=True, **tier_c_kw
        ).fit(df, dev_tr)
        p_sm, lat_sm = mod_sm.predict_schedule(df, dev_ev)
        _save_and_append(
            "TierC_GFS_Nonlinear", "SARIMAX_Strict723d_Mask", "Statistical_ARIMA",
            f"SARIMAX {best_sar_spec['order']} with 4 DST dates masked to NaN (strict 723d likelihood)",
            p_sm, sar_tune_sec, mod_sm.fit_time_sec_, lat_sm,
            f"order={best_sar_spec['order']}, strict_723d_mask=True", 723,
        )

        # 4. Item 2a: Controlled SARIMAX d=0 vs d=1 Ablation (fixing ARMA orders & features!)
        print("  [Audit 2a] Controlled SARIMAX d=0 vs d=1 ablation...", flush=True)
        ablation_pairs = [
            ("ARMA(1,1)", {"order": (1, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"}, {"order": (1, 1, 1), "seasonal_order": (0, 0, 0, 7), "trend": "n"}),
            ("ARMA(2,1)", {"order": (2, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"}, {"order": (2, 1, 1), "seasonal_order": (0, 0, 0, 7), "trend": "n"}),
            ("SARMA(1,1)x(1,0)_7", {"order": (1, 0, 1), "seasonal_order": (1, 0, 0, 7), "trend": "c"}, {"order": (1, 1, 1), "seasonal_order": (1, 0, 0, 7), "trend": "n"}),
        ]
        for pair_label, spec_d0, spec_d1 in ablation_pairs:
            # Reuse saved hourly CSV when exact spec already ran, else fit identically
            if ba == "ISNE" and spec_d0["order"] == (2, 0, 1) and spec_d0["seasonal_order"][0] == 0:
                p_d0 = preds_map["TierC_GFS_Nonlinear__SARIMAX_DynamicReg"]
            else:
                m0 = HourwiseSARIMAXForecaster(sarimax_spec=spec_d0, maxiter=25, **tier_c_kw).fit(df, dev_tr)
                p_d0, lat0 = m0.predict_schedule(df, dev_ev)
                if ba == "ERCO" and pair_label == "ARMA(1,1)":
                    _save_and_append(
                        "TierC_GFS_Nonlinear", "SARIMAX_d0_Control", "Statistical_ARIMA",
                        "Controlled non-differenced SARIMAX (1,0,1) matching ERCO best (1,1,1)",
                        p_d0, 0.0, m0.fit_time_sec_, lat0, "order=(1, 0, 1), trend=c (d=0 control)", "727_cal_slots",
                    )

            if ba == "ERCO" and spec_d1["order"] == (1, 1, 1) and spec_d1["seasonal_order"][0] == 0:
                p_d1 = preds_map["TierC_GFS_Nonlinear__SARIMAX_DynamicReg"]
            else:
                m1 = HourwiseSARIMAXForecaster(sarimax_spec=spec_d1, maxiter=25, **tier_c_kw).fit(df, dev_tr)
                p_d1, lat1 = m1.predict_schedule(df, dev_ev)
                if ba == "ISNE" and pair_label == "ARMA(2,1)":
                    _save_and_append(
                        "TierC_GFS_Nonlinear", "SARIMAX_d1_Control", "Statistical_ARIMA",
                        "Controlled first-differenced SARIMAX (2,1,1) matching ISNE best (2,0,1)",
                        p_d1, 0.0, m1.fit_time_sec_, lat1, "order=(2, 1, 1), trend=n (d=1 control)", "727_cal_slots",
                    )

            ev0 = evaluate_peak_and_overall(y_ev_raw, p_d0, y_naive_2d=y_naive, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q)
            ev1 = evaluate_peak_and_overall(y_ev_raw, p_d1, y_naive_2d=y_naive, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q)
            st_mae = _paired_stat(_daily_mae_series(y_ev_raw, p_d1), _daily_mae_series(y_ev_raw, p_d0))
            st_pk = paired_peak_conditional_test(y_ev_raw, p_d1, p_d0, peak_quantile=peak_q, loss_type="under")
            summary_payload["sarimax_d0_vs_d1_ablation"].append(
                {
                    "grid": ba,
                    "arma_pair": pair_label,
                    "d0_mae_mw": round(ev0["mae"], 2),
                    "d1_mae_mw": round(ev1["mae"], 2),
                    "delta_mae_d1_minus_d0_mw": st_mae["delta_mean_mw"],
                    "mae_hln_dm_p": st_mae["hln_dm_p"],
                    "d0_bias_mw": round(ev0["bias"], 2),
                    "d1_bias_mw": round(ev1["bias"], 2),
                    "d0_peak20_under_mw": round(ev0["peak20_under_mean_mw"], 2),
                    "d1_peak20_under_mw": round(ev1["peak20_under_mean_mw"], 2),
                    "delta_peak20_under_mw": round(st_pk["delta_peak_hour_mean_mw"], 2),
                    "peak20_under_boot_p": round(st_pk["boot_p"], 4),
                    "d0_peak5_under_mw": round(ev0["peak5_under_mean_mw"], 2),
                    "d1_peak5_under_mw": round(ev1["peak5_under_mean_mw"], 2),
                }
            )

        # 5. Item 2b: Formal DirectDifferencedRidgeForecaster (K=12 symmetric tuning + saved hourly CSV + over/under audit!)
        print("  [Audit 2b] Formal DirectDifferencedRidgeForecaster (K=12)...", flush=True)
        dr_kw = dict(
            include_calendar=True,
            weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
            weather_feature_spec=primary_curve,
        )
        tr_dr = tune_differenced_ridge_forecaster(df, sub_tr, sub_tu, n_trials=n_trials, **dr_kw)
        mod_dr = DirectDifferencedRidgeForecaster(alpha=tr_dr.best_alpha, **dr_kw).fit(df, dev_tr)
        p_dr, lat_dr = mod_dr.predict_schedule(df, dev_ev)
        _save_and_append(
            "TierC_GFS_Nonlinear", "Ridge_Differenced", "Regularized_Linear",
            f"Causal Anchor-Differenced Ridge ({primary_curve.value} GFS diff + cal diff + load momentum)",
            p_dr, tr_dr.tuning_time_sec, mod_dr.fit_time_sec_, lat_dr,
            f"alpha={tr_dr.best_alpha:.4g}, n_features={len(mod_dr.feature_names_)}",
            mod_dr.n_effective_train_days_,
        )

        # 6. Item 5: Official EIA-930 Balancing Authority Day-Ahead Forecast (External Operational Reference)
        if eia_raw is not None:
            print("  [Audit 5] Aligning official EIA-930 BA Day-Ahead Forecast (External Operational Ref)...", flush=True)
            esub = eia_raw[eia_raw["Balancing Authority"] == ba].copy()
            esub["fcst_mw"] = pd.to_numeric(esub["Demand Forecast (MW)"].astype(str).str.replace(",", "", regex=False), errors="coerce")
            utc_end = pd.to_datetime(esub["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p", utc=True)
            esub["utc_ts"] = (utc_end - pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            fcst_map = esub.drop_duplicates(subset=["utc_ts"], keep="last").set_index("utc_ts")["fcst_mw"]
            ev_utc = df["utc_timestamp"].to_numpy(dtype=str)[dev_ev.target_indices_2d]
            p_eia = np.vectorize(lambda u: float(fcst_map.get(u, np.nan)))(ev_utc)
            assert np.all(np.isfinite(p_eia)), f"Missing EIA-930 BA forecast values for {ba}!"
            _save_and_append(
                "External_Operational_Ref", "EIA930_BA_DayAhead_Forecast", "External_ISO_Benchmark",
                f"Official {ba} Day-Ahead Demand Forecast reported to EIA-930 (non-comparable full-telemetry operational reference)",
                p_eia, 0.0, 0.0, 0.0, "EIA-930 official BA submission", "External_ISO",
            )

        # 7. Item 3: Recompute ALL paired significance tests with EXACT denominator alignment (peak-hour conditional block bootstrap + peak-day HLN-DM)!
        comparisons = [
            ("TierA: SARIMAX vs Ridge_Compact", "TierA_NoWeather__SARIMAX_DynamicReg", "TierA_NoWeather__Ridge_Compact"),
            ("TierA: HistGB vs Ridge_Compact", "TierA_NoWeather__HistGB_Compact", "TierA_NoWeather__Ridge_Compact"),
            ("TierA: LSTM (seed42) vs Ridge_Matched168h", "TierA_NoWeather__LSTM_SingleSeed_Rep", "TierA_NoWeather__Ridge_Matched168h"),
            ("TierB (Raw Linear Weather): HistGB vs Ridge_Compact", "TierB_GFS_RawLinear__HistGB_Compact", "TierB_GFS_RawLinear__Ridge_Compact"),
            ("TierB (Raw Linear Weather): LSTM (seed42) vs Ridge_Compact", "TierB_GFS_RawLinear__LSTM_SingleSeed_Rep", "TierB_GFS_RawLinear__Ridge_Compact"),
            ("TierB (Raw Linear Weather): LSTM (3-seed ens) vs Ridge_Compact", "TierB_GFS_RawLinear__LSTM_3Seed_Ensemble", "TierB_GFS_RawLinear__Ridge_Compact"),
            ("TierB (Raw Linear Weather): SARIMAX vs Ridge_Compact", "TierB_GFS_RawLinear__SARIMAX_DynamicReg", "TierB_GFS_RawLinear__Ridge_Compact"),
            ("TierC (Nonlinear Weather): HistGB vs Ridge_Compact", "TierC_GFS_Nonlinear__HistGB_Compact", "TierC_GFS_Nonlinear__Ridge_Compact"),
            ("TierC (Nonlinear Weather): HistGB_168h vs Ridge_Matched168h", "TierC_GFS_Nonlinear__HistGB_Matched168h", "TierC_GFS_Nonlinear__Ridge_Matched168h"),
            ("TierC (Nonlinear Weather): LSTM_614d (seed42) vs Ridge_Compact", "TierC_GFS_Nonlinear__LSTM_SingleSeed_Rep", "TierC_GFS_Nonlinear__Ridge_Compact"),
            ("TierC (Nonlinear Weather): LSTM_723d_FullRefit (seed42) vs Ridge_Compact", "TierC_GFS_Nonlinear__LSTM_723d_FullRefit_Rep", "TierC_GFS_Nonlinear__Ridge_Compact"),
            ("TierC (Fairness): LSTM_723d_FullRefit (seed42) vs LSTM_614d (seed42)", "TierC_GFS_Nonlinear__LSTM_723d_FullRefit_Rep", "TierC_GFS_Nonlinear__LSTM_SingleSeed_Rep"),
            ("TierC (Fairness): LSTM_723d_FullRefit (3-seed ens) vs LSTM_614d (3-seed ens)", "TierC_GFS_Nonlinear__LSTM_723d_FullRefit_3SeedEns", "TierC_GFS_Nonlinear__LSTM_3Seed_Ensemble"),
            ("TierC (Fairness): SARIMAX_Strict723d_Mask vs SARIMAX_727cal", "TierC_GFS_Nonlinear__SARIMAX_Strict723d_Mask", "TierC_GFS_Nonlinear__SARIMAX_DynamicReg"),
            ("TierC (Nonlinear Weather): SARIMAX vs Ridge_Compact", "TierC_GFS_Nonlinear__SARIMAX_DynamicReg", "TierC_GFS_Nonlinear__Ridge_Compact"),
            ("TierC (Differencing): Ridge_Differenced vs Ridge_Compact", "TierC_GFS_Nonlinear__Ridge_Differenced", "TierC_GFS_Nonlinear__Ridge_Compact"),
            ("TierC (Differencing): Ridge_Differenced vs SARIMAX_DynamicReg", "TierC_GFS_Nonlinear__Ridge_Differenced", "TierC_GFS_Nonlinear__SARIMAX_DynamicReg"),
            ("TierC (Nonlinear Weather): EqualComb vs Ridge_Compact", "TierC_GFS_Nonlinear__EqualComb_Ridge_HistGB_LSTM", "TierC_GFS_Nonlinear__Ridge_Compact"),
            ("Feature Curve (TierC Ridge) vs Raw-Weather Tree (TierB HistGB)", "TierC_GFS_Nonlinear__Ridge_Compact", "TierB_GFS_RawLinear__HistGB_Compact"),
            ("Feature Curve (TierC Ridge) vs Raw-Weather LSTM (TierB LSTM)", "TierC_GFS_Nonlinear__Ridge_Compact", "TierB_GFS_RawLinear__LSTM_SingleSeed_Rep"),
        ]
        if ba == "ERCO":
            comparisons.append(
                ("TierC (Controlled d=1 vs d=0): SARIMAX(1,1,1) vs SARIMAX(1,0,1)", "TierC_GFS_Nonlinear__SARIMAX_DynamicReg", "TierC_GFS_Nonlinear__SARIMAX_d0_Control")
            )
        else:
            comparisons.append(
                ("TierC (Controlled d=1 vs d=0): SARIMAX(2,1,1) vs SARIMAX(2,0,1)", "TierC_GFS_Nonlinear__SARIMAX_d1_Control", "TierC_GFS_Nonlinear__SARIMAX_DynamicReg")
            )

        for label, cand_k, ref_k in comparisons:
            mae_st = _paired_stat(
                _daily_mae_series(y_ev_raw, preds_map[cand_k]),
                _daily_mae_series(y_ev_raw, preds_map[ref_k]),
            )
            pk20_st = paired_peak_conditional_test(
                y_ev_raw, preds_map[cand_k], preds_map[ref_k], peak_quantile=0.80, loss_type="under"
            )
            pk5_st = paired_peak_conditional_test(
                y_ev_raw, preds_map[cand_k], preds_map[ref_k], peak_quantile=0.95, loss_type="under"
            )
            updated_stat_rows.append(
                {
                    "grid": ba,
                    "comparison": label,
                    "candidate": cand_k,
                    "reference": ref_k,
                    "delta_daily_mae_mw": mae_st["delta_mean_mw"],
                    "mae_ci95_low": mae_st["ci95_low_mw"],
                    "mae_ci95_high": mae_st["ci95_high_mw"],
                    "mae_hln_dm_p": mae_st["hln_dm_p"],
                    "n_peak20_hours": int(pk20_st["n_peak_hours"]),
                    "n_peak20_days": int(pk20_st["n_peak_days"]),
                    "delta_peak20_hour_under_mw": round(pk20_st["delta_peak_hour_mean_mw"], 2),
                    "peak20_hour_under_ci95_low": round(pk20_st["boot_ci95_low_mw"], 2),
                    "peak20_hour_under_ci95_high": round(pk20_st["boot_ci95_high_mw"], 2),
                    "peak20_hour_under_boot_p": round(pk20_st["boot_p"], 4),
                    "delta_peak20_day_under_mw": round(pk20_st["delta_peak_day_mean_mw"], 2),
                    "peak20_day_hln_dm_p": round(pk20_st["peak_day_hln_dm_p"], 4),
                    "delta_peak5_hour_under_mw": round(pk5_st["delta_peak_hour_mean_mw"], 2),
                    "peak5_hour_under_boot_p": round(pk5_st["boot_p"], 4),
                }
            )

        # 8. Item 4: Single-Factor Counterfactual Audits on Concrete Error Dates
        print("  [Audit 4] Single-factor counterfactuals on concrete error cases...", flush=True)
        ridge_alpha = 0.01 if ba == "ISNE" else 5.337
        case_list = (
            [("2024-06-19", 17), ("2024-07-06", 18)]
            if ba == "ISNE"
            else [("2024-07-29", 16), ("2024-08-20", 17), ("2024-07-08", 16)]
        )
        cf_rows = _single_factor_case_counterfactuals(df, dev_tr, dev_ev, ba, primary_curve, ridge_alpha, case_list)
        # Attach EIA-930 BA forecast & SARIMAX/Differenced Ridge predictions on each case hour!
        for cf in cf_rows:
            d_pos = dev_ev.target_dates.index(cf["local_date"])
            hr = int(cf["local_hour"])
            y_t = cf["y_true_mw"]
            for m_lbl, m_key in [
                ("sarimax_pred_mw", "TierC_GFS_Nonlinear__SARIMAX_DynamicReg"),
                ("ridge_diff_pred_mw", "TierC_GFS_Nonlinear__Ridge_Differenced"),
                ("histgb_pred_mw", "TierC_GFS_Nonlinear__HistGB_Compact"),
                ("lstm723_pred_mw", "TierC_GFS_Nonlinear__LSTM_723d_FullRefit_Rep"),
                ("eia930_ba_fcst_mw", "External_Operational_Ref__EIA930_BA_DayAhead_Forecast"),
            ]:
                if m_key in preds_map:
                    pv = float(preds_map[m_key][d_pos, hr])
                    cf[m_lbl] = round(pv, 1)
                    cf[m_lbl.replace("_pred_mw", "_err_mw").replace("_fcst_mw", "_err_mw")] = round(pv - y_t, 1)
        summary_payload["single_factor_case_audits"].extend(cf_rows)

        valid_y_flat = y_ev_raw[np.isfinite(y_ev_raw)]
        summary_payload["grids"][ba] = {
            "dev_train_start": dev_tr.target_dates[0],
            "dev_train_end": dev_tr.target_dates[-1],
            "n_dev_train_days": len(dev_tr),
            "n_dev_train_valid_hours": int(np.isfinite(df["load_mw"].to_numpy(dtype=float)[dev_tr.target_indices_2d]).sum()),
            "dev_eval_start": dev_ev.target_dates[0],
            "dev_eval_end": dev_ev.target_dates[-1],
            "n_dev_eval_days": len(dev_ev),
            "n_dev_eval_valid_hours": int(len(valid_y_flat)),
            "peak20_threshold_mw": round(float(np.quantile(valid_y_flat, 0.80)), 2),
            "n_peak20_hours": int(np.sum(valid_y_flat >= np.quantile(valid_y_flat, 0.80))),
            "peak5_threshold_mw": round(float(np.quantile(valid_y_flat, 0.95)), 2),
            "n_peak5_hours": int(np.sum(valid_y_flat >= np.quantile(valid_y_flat, 0.95))),
            "peak1_threshold_mw": round(float(np.quantile(valid_y_flat, 0.99)), 2),
            "n_peak1_hours": int(np.sum(valid_y_flat >= np.quantile(valid_y_flat, 0.99))),
            "insample_weekly_naive_mae_mw": round(insample_naive_mae, 2),
            "lstm_full_refit_epochs": refit_epochs,
        }

    out_metrics_df = pd.DataFrame(updated_rows)
    out_metrics_df.to_csv(out_dir / "rq2_model_comparison_2024.csv", index=False)
    pd.DataFrame(updated_stat_rows).to_csv(out_dir / "rq2_paired_significance_2024.csv", index=False)
    pd.concat(worst_frames, ignore_index=True).to_csv(out_dir / "rq2_worst_days_audit_2024.csv", index=False)

    summary_payload["inventory"] = {
        "n_comparison_table_rows": int(len(out_metrics_df)),
        "n_hourly_csv_files": int(len(list(hourly_dir.glob("*.csv")))),
        "n_paired_significance_rows": int(len(updated_stat_rows)),
    }
    summary_path = out_dir / "station3_summary_2024.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(
        f"\n[Station 3 Supplement] Complete! Updated {len(out_metrics_df)} comparison rows, "
        f"{len(updated_stat_rows)} aligned significance rows, and {summary_payload['inventory']['n_hourly_csv_files']} hourly CSVs.",
        flush=True,
    )
    return summary_path


def run_station3_error_correction_and_convergence_audit(
    config_path: str | Path | None = None,
) -> Path:
    """Run FGLS outer-iteration convergence repair, 3-way adaptation control, and Station 3 final audit.

    1. Audits and upgrades SARIMAX FGLS from `gls_max_iter=2, maxiter=25` to outer-converged
       `gls_max_iter=15, maxiter=50` (and verifies `K=12` tuning stability + `gls_max_iter=25, maxiter=60`),
       recording outer convergence (`fit_details.converged`), inner final optimization convergence,
       historical warnings, and fallbacks separately, and updating 2024 main comparison & ablation tables.
    2. Runs causal historical error correction including the 3-way adaptation control on Mar–Dec 2024 (304d):
       - `static_feb_1_28` (one-shot fixed correction from 2024-02-01..2024-02-28),
       - `expanding_all_complete` (expanding median over all known complete days <= D-2),
       - `median_28d_complete` (28-day rolling median over known complete days <= D-2),
       alongside `none`, `latest_avail_same_hour` (checking ERCO single-seed LSTM counterexamples),
       `median_14d_complete`, and `median_56d_complete` (on Apr–Dec 274d).
    Strictly operates on 2022–2024 data; full-year 2025 remains sealed and untouched.
    """
    cfg = load_config(config_path)
    proc_dir = resolve_project_path(cfg["data"]["processed_dir"])
    out_dir = resolve_project_path("results/station3")
    hourly_dir = out_dir / "hourly_predictions"
    summary_path = out_dir / "station3_summary_2024.json"
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    pub_buf = int(cfg["dispatch"]["load_publication_buffer_hours"])
    nwp_lag = int(cfg["dispatch"]["nwp_delivery_lag_hours"])
    peak_q = float(cfg["tasks"]["hourly"]["peak_load_quantile"])
    n_trials = int(cfg["tuning"]["symmetric_budget_trials"])
    seeds: list[int] = [int(s) for s in cfg["project"]["random_seeds"]]

    comp_df = pd.read_csv(out_dir / "rq2_model_comparison_2024.csv")
    sig_df = pd.read_csv(out_dir / "rq2_paired_significance_2024.csv")

    ec_rows: list[dict[str, Any]] = []
    ec_sig_rows: list[dict[str, Any]] = []
    sarimax_conv_records: list[dict[str, Any]] = []
    sarimax_dst_matched_mle: list[dict[str, Any]] = []
    sarimax_fgls_repair_comparison: list[dict[str, Any]] = []
    sarimax_d0_d1_updated: list[dict[str, Any]] = []
    eia930_diurnal_audit: dict[str, Any] = {}
    lstm_single_seed_latest_audit: list[dict[str, Any]] = []

    target_models = [
        ("Ridge_Compact", "tierc_gfs_nonlinear__ridge_compact_2024.csv"),
        ("SARIMAX_DynamicReg", "tierc_gfs_nonlinear__sarimax_dynamicreg_2024.csv"),
        ("LSTM_723d_FullRefit_Rep", "tierc_gfs_nonlinear__lstm_723d_fullrefit_rep_2024.csv"),
        ("LSTM_723d_FullRefit_3SeedEns", "tierc_gfs_nonlinear__lstm_723d_fullrefit_3seedens_2024.csv"),
    ]

    windows = [
        (
            "MarDec_304d",
            "2024-03-01",
            "2024-12-31",
            [
                "none",
                "static_feb_1_28",
                "expanding_all_complete",
                "latest_avail_same_hour",
                "median_14d_complete",
                "median_28d_complete",
                "median_28d_avail",
            ],
        ),
        (
            "AprDec_274d_Full56d",
            "2024-04-01",
            "2024-12-31",
            [
                "none",
                "static_feb_1_28",
                "expanding_all_complete",
                "latest_avail_same_hour",
                "median_14d_complete",
                "median_28d_complete",
                "median_56d_complete",
            ],
        ),
    ]

    for ba in ("ISNE", "ERCO"):
        print(f"\n================ FINAL STATION 3 REPAIR & AUDIT: {ba} ================", flush=True)
        df = pd.read_csv(proc_dir / f"{ba.lower()}_hourly_2021_2025.csv")
        splits = build_unified_grid_splits(df, cfg)
        sub_tr, sub_tu, dev_tr, dev_ev = splits.sub_train, splits.sub_tune, splits.dev_train, splits.dev_eval
        assert all(not d.startswith("2025") for d in dev_ev.target_dates), "2025 vault breach!"
        n_ev_days = len(dev_ev)
        max_tr_row = int(dev_tr.target_indices_2d.max()) + 1
        insample_naive_mae = compute_insample_seasonal_naive_mae(
            df.iloc[:max_tr_row]["load_mw"].to_numpy(dtype=float), seasonal_period=168
        )
        y_ev_raw = df["load_mw"].to_numpy(dtype=float)[dev_ev.target_indices_2d]
        naive_df = pd.read_csv(hourly_dir / f"{ba.lower()}__tier0_baseline__seasonal_naive_168h_2024.csv")
        y_nv_full = naive_df["y_pred_mw"].to_numpy(dtype=float).reshape(n_ev_days, 24)

        primary_curve = WeatherFeatureSpec.SPLINE if ba == "ISNE" else WeatherFeatureSpec.QUADRATIC
        tier_c_kw = dict(
            include_calendar=True,
            weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
            aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
            weather_feature_spec=primary_curve,
        )

        # --- PART A (Item 1): FGLS Outer-Iteration Convergence Audit & Main 2024 Result Re-Verification ---
        print(f"  [Item 1] Auditing FGLS outer/inner convergence & tuning stability ({ba})...", flush=True)
        # Verify whether K=12 tuning order changes when gls_max_iter=15, maxiter=35
        tr_sar_conv = tune_sarimax_forecaster(
            df, sub_tr, sub_tu, n_trials=n_trials, gls_max_iter=15, maxiter=35, **tier_c_kw
        )
        best_spec = tr_sar_conv.best_spec
        ctrl_spec = (
            {"order": (2, 1, 1), "seasonal_order": (0, 0, 0, 7), "trend": "n"}
            if ba == "ISNE"
            else {"order": (1, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"}
        )
        print(f"    K=12 tuning with gls_max_iter=15 selected: {best_spec}", flush=True)

        audit_configs = [
            ("FGLS_legacy_gls2_maxiter25", best_spec, "fgls", False, 2, 25),
            ("FGLS_converged_gls15_maxiter50", best_spec, "fgls", False, 15, 50),
            ("FGLS_converged_gls25_maxiter60", best_spec, "fgls", False, 25, 60),
            ("FGLS_ctrl_d_gls15_maxiter50", ctrl_spec, "fgls", False, 15, 50),
            ("MLE_727cal_maxiter25", best_spec, "mle", False, 1, 25),
            ("MLE_723mask_maxiter25", best_spec, "mle", True, 1, 25),
            ("MLE_727cal_maxiter60", best_spec, "mle", False, 1, 60),
            ("MLE_723mask_maxiter60", best_spec, "mle", True, 1, 60),
        ]
        sar_preds_cache: dict[str, tuple[np.ndarray, float, float]] = {}
        for cfg_name, spec, est_mode, smask, g_iter, miter in audit_configs:
            mod_s = HourwiseSARIMAXForecaster(
                sarimax_spec=spec,
                maxiter=miter,
                gls_max_iter=g_iter,
                estimator_mode=est_mode,
                strict_schedule_mask=smask,
                **tier_c_kw,
            ).fit(df, dev_tr)
            p_s, lat_s = mod_s.predict_schedule(df, dev_ev)
            ev_s = evaluate_peak_and_overall(
                y_ev_raw, p_s, y_naive_2d=y_nv_full, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q
            )
            rec = dict(mod_s.convergence_summary_)
            rec.update(
                {
                    "grid": ba,
                    "config_label": cfg_name,
                    "n_observed_train_days": mod_s.n_observed_train_days_,
                    "overall_mae_mw": round(ev_s["mae"], 2),
                    "overall_bias_mw": round(ev_s["bias"], 2),
                    "peak20_under_mean_mw": round(ev_s["peak20_under_mean_mw"], 2),
                    "fit_sec": round(mod_s.fit_time_sec_, 2),
                }
            )
            sarimax_conv_records.append(rec)
            sar_preds_cache[cfg_name] = (p_s, mod_s.fit_time_sec_, lat_s)
            print(
                f"    {cfg_name}: MAE={ev_s['mae']:.2f} | outer={rec['n_outer_converged']}/24 "
                f"| inner={rec['n_inner_final_converged']}/24 | joint={rec['n_joint_converged']}/24 "
                f"| hist_warns={rec['n_with_historical_warnings']}/24 | fallbacks={rec['n_fallbacks']}/24",
                flush=True,
            )

        # Record legacy (gls_max_iter=2) vs repaired (gls_max_iter=15) paired comparison
        p_leg = sar_preds_cache["FGLS_legacy_gls2_maxiter25"][0]
        p_rep, fit_rep, lat_rep = sar_preds_cache["FGLS_converged_gls15_maxiter50"]
        st_rep = _paired_stat(_daily_mae_series(y_ev_raw, p_rep), _daily_mae_series(y_ev_raw, p_leg))
        ev_leg = evaluate_peak_and_overall(y_ev_raw, p_leg, y_naive_2d=y_nv_full, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q)
        ev_rep = evaluate_peak_and_overall(y_ev_raw, p_rep, y_naive_2d=y_nv_full, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q)
        sarimax_fgls_repair_comparison.append(
            {
                "grid": ba,
                "selected_order": list(best_spec["order"]),
                "legacy_gls2_mae_mw": round(ev_leg["mae"], 2),
                "repaired_gls15_mae_mw": round(ev_rep["mae"], 2),
                "delta_mae_gls15_minus_gls2_mw": st_rep["delta_mean_mw"],
                "mae_hln_dm_p": st_rep["hln_dm_p"],
                "legacy_gls2_peak20_under_mw": round(ev_leg["peak20_under_mean_mw"], 2),
                "repaired_gls15_peak20_under_mw": round(ev_rep["peak20_under_mean_mw"], 2),
            }
        )

        # Update Tier C SARIMAX_DynamicReg & d0/d1 control hourly CSVs and rq2_model_comparison_2024.csv in place!
        sar_csv_name = f"{ba.lower()}__tierc_gfs_nonlinear__sarimax_dynamicreg_2024.csv"
        hf_sar_rep = build_hourly_prediction_frame(
            df, dev_ev, p_rep, grid=ba, model_id="SARIMAX_DynamicReg",
            info_tier="TierC_GFS_Nonlinear", nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q,
        )
        save_hourly_predictions(hf_sar_rep, hourly_dir, sar_csv_name)

        row_mask_sar = (
            (comp_df["grid"] == ba)
            & (comp_df["info_tier"] == "TierC_GFS_Nonlinear")
            & (comp_df["model_id"] == "SARIMAX_DynamicReg")
        )
        if np.any(row_mask_sar):
            upd_sar = _format_full_metric_row(
                ba, "TierC_GFS_Nonlinear", "Statistical_ARIMA", "SARIMAX_DynamicReg",
                f"Hourwise Dynamic Regression + SARIMA Errors (gls_max_iter=15, maxiter=50) | {primary_curve.value}",
                ev_rep, tr_sar_conv.tuning_time_sec, fit_rep, lat_rep,
                f"order={best_spec['order']}, seasonal={best_spec['seasonal_order']}",
                sar_csv_name, 0.0, param_train_days="727_cal_slots",
            )
            for k_col, v_val in upd_sar.items():
                comp_df.loc[row_mask_sar, k_col] = v_val

        # Also update controlled d0/d1 ablation under outer-converged gls_max_iter=15, maxiter=50!
        ablation_pairs = [
            ("ARMA(1,1)", {"order": (1, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"}, {"order": (1, 1, 1), "seasonal_order": (0, 0, 0, 7), "trend": "n"}),
            ("ARMA(2,1)", {"order": (2, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"}, {"order": (2, 1, 1), "seasonal_order": (0, 0, 0, 7), "trend": "n"}),
            ("SARMA(1,1)x(1,0)_7", {"order": (1, 0, 1), "seasonal_order": (1, 0, 0, 7), "trend": "c"}, {"order": (1, 1, 1), "seasonal_order": (1, 0, 0, 7), "trend": "n"}),
        ]
        for pair_label, spec_d0, spec_d1 in ablation_pairs:
            m0 = HourwiseSARIMAXForecaster(sarimax_spec=spec_d0, maxiter=50, gls_max_iter=15, **tier_c_kw).fit(df, dev_tr)
            p_d0, lat0 = m0.predict_schedule(df, dev_ev)
            m1 = HourwiseSARIMAXForecaster(sarimax_spec=spec_d1, maxiter=50, gls_max_iter=15, **tier_c_kw).fit(df, dev_tr)
            p_d1, lat1 = m1.predict_schedule(df, dev_ev)
            ev0 = evaluate_peak_and_overall(y_ev_raw, p_d0, y_naive_2d=y_nv_full, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q)
            ev1 = evaluate_peak_and_overall(y_ev_raw, p_d1, y_naive_2d=y_nv_full, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q)

            if ba == "ERCO" and pair_label == "ARMA(1,1)":
                c_csv = f"{ba.lower()}__tierc_gfs_nonlinear__sarimax_d0_control_2024.csv"
                save_hourly_predictions(
                    build_hourly_prediction_frame(df, dev_ev, p_d0, grid=ba, model_id="SARIMAX_d0_Control", info_tier="TierC_GFS_Nonlinear", nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q),
                    hourly_dir, c_csv,
                )
                rm = (comp_df["grid"] == ba) & (comp_df["model_id"] == "SARIMAX_d0_Control")
                for k_col, v_val in _format_full_metric_row(
                    ba, "TierC_GFS_Nonlinear", "Statistical_ARIMA", "SARIMAX_d0_Control",
                    "Controlled non-differenced SARIMAX (1,0,1) (gls_max_iter=15, maxiter=50)",
                    ev0, 0.0, m0.fit_time_sec_, lat0, "order=(1, 0, 1), trend=c (d=0 control)", c_csv, 0.0, "727_cal_slots",
                ).items():
                    comp_df.loc[rm, k_col] = v_val
            if ba == "ISNE" and pair_label == "ARMA(2,1)":
                c_csv = f"{ba.lower()}__tierc_gfs_nonlinear__sarimax_d1_control_2024.csv"
                save_hourly_predictions(
                    build_hourly_prediction_frame(df, dev_ev, p_d1, grid=ba, model_id="SARIMAX_d1_Control", info_tier="TierC_GFS_Nonlinear", nwp_delivery_lag_hours=nwp_lag, peak_quantile=peak_q),
                    hourly_dir, c_csv,
                )
                rm = (comp_df["grid"] == ba) & (comp_df["model_id"] == "SARIMAX_d1_Control")
                for k_col, v_val in _format_full_metric_row(
                    ba, "TierC_GFS_Nonlinear", "Statistical_ARIMA", "SARIMAX_d1_Control",
                    "Controlled first-differenced SARIMAX (2,1,1) (gls_max_iter=15, maxiter=50)",
                    ev1, 0.0, m1.fit_time_sec_, lat1, "order=(2, 1, 1), trend=n (d=1 control)", c_csv, 0.0, "727_cal_slots",
                ).items():
                    comp_df.loc[rm, k_col] = v_val

            st_mae = _paired_stat(_daily_mae_series(y_ev_raw, p_d1), _daily_mae_series(y_ev_raw, p_d0))
            st_pk = paired_peak_conditional_test(y_ev_raw, p_d1, p_d0, peak_quantile=peak_q, loss_type="under")
            sarimax_d0_d1_updated.append(
                {
                    "grid": ba,
                    "arma_pair": pair_label,
                    "d0_outer_inner_conv": f"{m0.convergence_summary_['n_outer_converged']}/24 & {m0.convergence_summary_['n_inner_final_converged']}/24",
                    "d1_outer_inner_conv": f"{m1.convergence_summary_['n_outer_converged']}/24 & {m1.convergence_summary_['n_inner_final_converged']}/24",
                    "d0_mae_mw": round(ev0["mae"], 2),
                    "d1_mae_mw": round(ev1["mae"], 2),
                    "delta_mae_d1_minus_d0_mw": st_mae["delta_mean_mw"],
                    "mae_hln_dm_p": st_mae["hln_dm_p"],
                    "d0_bias_mw": round(ev0["bias"], 2),
                    "d1_bias_mw": round(ev1["bias"], 2),
                    "d0_peak20_under_mw": round(ev0["peak20_under_mean_mw"], 2),
                    "d1_peak20_under_mw": round(ev1["peak20_under_mean_mw"], 2),
                    "delta_peak20_under_mw": round(st_pk["delta_peak_hour_mean_mw"], 2),
                    "peak20_under_boot_p": round(st_pk["boot_p"], 4),
                    "d0_peak5_under_mw": round(ev0["peak5_under_mean_mw"], 2),
                    "d1_peak5_under_mw": round(ev1["peak5_under_mean_mw"], 2),
                }
            )

        # Matched-estimator MLE 723-masked vs MLE 727-calendar paired statistical tests
        for miter_tag in ("maxiter25", "maxiter60"):
            p_mask = sar_preds_cache[f"MLE_723mask_{miter_tag}"][0]
            p_cal = sar_preds_cache[f"MLE_727cal_{miter_tag}"][0]
            st_m = _paired_stat(_daily_mae_series(y_ev_raw, p_mask), _daily_mae_series(y_ev_raw, p_cal))
            st_p = paired_peak_conditional_test(y_ev_raw, p_mask, p_cal, peak_quantile=0.80, loss_type="under")
            sarimax_dst_matched_mle.append(
                {
                    "grid": ba,
                    "matched_estimator": f"SARIMAX_MLE_{miter_tag}",
                    "order": list(best_spec["order"]),
                    "mae_727cal_mw": round(evaluate_peak_and_overall(y_ev_raw, p_cal)["mae"], 2),
                    "mae_723mask_mw": round(evaluate_peak_and_overall(y_ev_raw, p_mask)["mae"], 2),
                    "delta_mae_723_minus_727_mw": st_m["delta_mean_mw"],
                    "mae_ci95_low": st_m["ci95_low_mw"],
                    "mae_ci95_high": st_m["ci95_high_mw"],
                    "mae_hln_dm_p": st_m["hln_dm_p"],
                    "delta_peak20_under_mw": round(st_p["delta_peak_hour_mean_mw"], 2),
                    "peak20_under_boot_p": round(st_p["boot_p"], 4),
                }
            )

        # Update main paired significance rows involving TierC SARIMAX_DynamicReg with non-circular bootstrap & repaired FGLS!
        for idx_s, srow in sig_df[sig_df["grid"] == ba].iterrows():
            ck, rk = str(srow["candidate"]), str(srow["reference"])
            c_tier, c_mid = ck.split("__", 1)
            r_tier, r_mid = rk.split("__", 1)
            c_csv_row = comp_df[(comp_df["grid"] == ba) & (comp_df["info_tier"] == c_tier) & (comp_df["model_id"] == c_mid)]
            r_csv_row = comp_df[(comp_df["grid"] == ba) & (comp_df["info_tier"] == r_tier) & (comp_df["model_id"] == r_mid)]
            if len(c_csv_row) == 1 and len(r_csv_row) == 1:
                pc = _load_saved_preds_2d(hourly_dir / str(c_csv_row["hourly_csv"].iloc[0]), n_ev_days)
                pr = _load_saved_preds_2d(hourly_dir / str(r_csv_row["hourly_csv"].iloc[0]), n_ev_days)
                ms = _paired_stat(_daily_mae_series(y_ev_raw, pc), _daily_mae_series(y_ev_raw, pr))
                p20 = paired_peak_conditional_test(y_ev_raw, pc, pr, peak_quantile=0.80, loss_type="under")
                p5 = paired_peak_conditional_test(y_ev_raw, pc, pr, peak_quantile=0.95, loss_type="under")
                sig_df.loc[idx_s, "delta_daily_mae_mw"] = ms["delta_mean_mw"]
                sig_df.loc[idx_s, "mae_ci95_low"] = ms["ci95_low_mw"]
                sig_df.loc[idx_s, "mae_ci95_high"] = ms["ci95_high_mw"]
                sig_df.loc[idx_s, "mae_hln_dm_p"] = ms["hln_dm_p"]
                sig_df.loc[idx_s, "delta_peak20_hour_under_mw"] = round(p20["delta_peak_hour_mean_mw"], 2)
                sig_df.loc[idx_s, "peak20_hour_under_ci95_low"] = round(p20["boot_ci95_low_mw"], 2)
                sig_df.loc[idx_s, "peak20_hour_under_ci95_high"] = round(p20["boot_ci95_high_mw"], 2)
                sig_df.loc[idx_s, "peak20_hour_under_boot_p"] = round(p20["boot_p"], 4)
                sig_df.loc[idx_s, "delta_peak20_day_under_mw"] = round(p20["delta_peak_day_mean_mw"], 2)
                sig_df.loc[idx_s, "peak20_day_hln_dm_p"] = round(p20["peak_day_hln_dm_p"], 4)
                sig_df.loc[idx_s, "delta_peak5_hour_under_mw"] = round(p5["delta_peak_hour_mean_mw"], 2)
                sig_df.loc[idx_s, "peak5_hour_under_boot_p"] = round(p5["boot_p"], 4)

        # --- PART B (Items 3, 4, 5): Causal Historical Error Correction (incl. Static Feb vs Expanding vs Rolling 28d & Single-Seed LSTM Check) ---
        print(f"  [Items 3-5] Running static / expanding / rolling causal error-correction audit ({ba})...", flush=True)
        corr_frames: dict[tuple[str, str], pd.DataFrame] = {}
        all_rules = sorted({r for _, _, _, rlist in windows for r in rlist})
        for mid, suffix in target_models:
            base_hf = pd.read_csv(hourly_dir / f"{ba.lower()}__{suffix}")
            for rule in all_rules:
                cf = apply_causal_error_correction(
                    base_hf,
                    rule=rule,
                    load_pub_buffer_hours=pub_buf,
                    static_cal_start="2024-02-01",
                    static_cal_end="2024-02-28",
                    min_complete_days=28,
                )
                corr_frames[(mid, rule)] = cf
                if rule == "median_28d_complete" and mid in (
                    "Ridge_Compact",
                    "SARIMAX_DynamicReg",
                    "LSTM_723d_FullRefit_Rep",
                ):
                    save_hourly_predictions(
                        cf, hourly_dir, f"{ba.lower()}__tierc_gfs_nonlinear__{mid.lower()}_corr28d_2024.csv"
                    )

        # Item 3: Audit ALL 3 individual full-refit LSTM seeds (42, 102, 202) + 614d seeds for `latest_avail_same_hour` vs `none`!
        for tag, seed_tpl in [
            ("LSTM_723d", "{ba}__tierc_gfs_nonlinear__lstm_723d_seed{sd}_2024.csv"),
            ("LSTM_614d", "{ba}__tierc_gfs_nonlinear__lstm_seed{sd}_2024.csv"),
        ]:
            for sd in seeds:
                p_sd_csv = hourly_dir / seed_tpl.format(ba=ba.lower(), sd=sd)
                if not p_sd_csv.exists():
                    continue
                hf_s0 = pd.read_csv(p_sd_csv)
                hf_s1 = apply_causal_error_correction(hf_s0, rule="latest_avail_same_hour", load_pub_buffer_hours=pub_buf)
                for w_lbl, w_start in [("MarDec_304d", "2024-03-01"), ("AprDec_274d_Full56d", "2024-04-01")]:
                    s0_w = hf_s0[hf_s0["local_date"] >= w_start]
                    s1_w = hf_s1[hf_s1["local_date"] >= w_start]
                    nd_w = int(s0_w["local_date"].nunique())
                    yt_w = s0_w["y_true_mw"].to_numpy(dtype=float).reshape(nd_w, 24)
                    yp0_w = s0_w["y_pred_mw"].to_numpy(dtype=float).reshape(nd_w, 24)
                    yp1_w = s1_w["y_pred_mw"].to_numpy(dtype=float).reshape(nd_w, 24)
                    st_l = _paired_stat(_daily_mae_series(yt_w, yp1_w), _daily_mae_series(yt_w, yp0_w))
                    lstm_single_seed_latest_audit.append(
                        {
                            "grid": ba,
                            "eval_window": w_lbl,
                            "variant": f"{tag}_seed{sd}",
                            "none_mae_mw": round(float(np.mean(np.abs(yt_w - yp0_w))), 2),
                            "none_bias_mw": round(float(np.mean(yp0_w - yt_w)), 2),
                            "latest_avail_mae_mw": round(float(np.mean(np.abs(yt_w - yp1_w))), 2),
                            "delta_mae_latest_minus_none_mw": st_l["delta_mean_mw"],
                            "mae_hln_dm_p": st_l["hln_dm_p"],
                        }
                    )

        for win_name, start_d, end_d, rule_list in windows:
            nv_sub = naive_df[(naive_df["local_date"] >= start_d) & (naive_df["local_date"] <= end_d)]
            n_win_days = int(nv_sub["local_date"].nunique())
            y_true_2d = nv_sub["y_true_mw"].to_numpy(dtype=float).reshape(n_win_days, 24)
            y_nv_2d = nv_sub["y_pred_mw"].to_numpy(dtype=float).reshape(n_win_days, 24)

            win_preds: dict[tuple[str, str], np.ndarray] = {}
            for mid, _ in target_models:
                for rule in rule_list:
                    cf = corr_frames[(mid, rule)]
                    sub = cf[(cf["local_date"] >= start_d) & (cf["local_date"] <= end_d)]
                    p_2d = sub["y_pred_mw"].to_numpy(dtype=float).reshape(n_win_days, 24)
                    assert np.all(np.isfinite(p_2d)), f"Non-finite corrected prediction in {ba} {mid} {rule} {win_name}!"
                    win_preds[(mid, rule)] = p_2d
                    m = evaluate_peak_and_overall(
                        y_true_2d, p_2d, y_naive_2d=y_nv_2d,
                        insample_naive_mae=insample_naive_mae, peak_quantile=peak_q,
                    )
                    ec_rows.append(
                        {
                            "grid": ba,
                            "eval_window": win_name,
                            "n_eval_days": n_win_days,
                            "n_valid_hours": int(m["n_valid_hours"]),
                            "model_id": mid,
                            "correction_rule": rule,
                            "overall_mae_mw": round(m["mae"], 2),
                            "overall_rmse_mw": round(m["rmse"], 2),
                            "overall_bias_mw": round(m["bias"], 2),
                            "overall_under_mean_mw": round(m["overall_under_mean_mw"], 2),
                            "overall_over_mean_mw": round(m["overall_over_mean_mw"], 2),
                            "overall_over_rate_pct": round(m["overall_over_rate_pct"], 2),
                            "n_peak20_hours": int(m["n_peak20_hours"]),
                            "peak20_mae_mw": round(m["peak20_mae_mw"], 2),
                            "peak20_bias_mw": round(m["peak20_bias_mw"], 2),
                            "peak20_under_mean_mw": round(m["peak20_under_mean_mw"], 2),
                            "peak20_over_mean_mw": round(m["peak20_over_mean_mw"], 2),
                            "peak20_under_rate_pct": round(m["peak20_under_rate_pct"], 2),
                            "peak5_mae_mw": round(m["peak5_mae_mw"], 2),
                            "peak5_under_mean_mw": round(m["peak5_under_mean_mw"], 2),
                            "peak5_over_mean_mw": round(m["peak5_over_mean_mw"], 2),
                            "peak1_mae_mw": round(m["peak1_mae_mw"], 2),
                            "peak1_under_mean_mw": round(m["peak1_under_mean_mw"], 2),
                            "peak1_over_mean_mw": round(m["peak1_over_mean_mw"], 2),
                        }
                    )

            sig_pairs = [
                # Within-model correction gains vs none (including single-seed LSTM latest_avail check!)
                ("Ridge: latest_avail vs none", ("Ridge_Compact", "latest_avail_same_hour"), ("Ridge_Compact", "none")),
                ("Ridge: static_feb_1_28 vs none", ("Ridge_Compact", "static_feb_1_28"), ("Ridge_Compact", "none")),
                ("Ridge: expanding_all vs none", ("Ridge_Compact", "expanding_all_complete"), ("Ridge_Compact", "none")),
                ("Ridge: median_14d vs none", ("Ridge_Compact", "median_14d_complete"), ("Ridge_Compact", "none")),
                ("Ridge: median_28d vs none", ("Ridge_Compact", "median_28d_complete"), ("Ridge_Compact", "none")),
                # Value of continuous rolling self-correction over one-shot static & expanding memory (Item 4)
                ("Ridge (Adaptation): median_28d vs static_feb_1_28", ("Ridge_Compact", "median_28d_complete"), ("Ridge_Compact", "static_feb_1_28")),
                ("Ridge (Adaptation): median_28d vs expanding_all", ("Ridge_Compact", "median_28d_complete"), ("Ridge_Compact", "expanding_all_complete")),
                ("Ridge (Adaptation): expanding_all vs static_feb_1_28", ("Ridge_Compact", "expanding_all_complete"), ("Ridge_Compact", "static_feb_1_28")),
                ("SARIMAX: latest_avail vs none", ("SARIMAX_DynamicReg", "latest_avail_same_hour"), ("SARIMAX_DynamicReg", "none")),
                ("SARIMAX: static_feb_1_28 vs none", ("SARIMAX_DynamicReg", "static_feb_1_28"), ("SARIMAX_DynamicReg", "none")),
                ("SARIMAX: expanding_all vs none", ("SARIMAX_DynamicReg", "expanding_all_complete"), ("SARIMAX_DynamicReg", "none")),
                ("SARIMAX: median_28d vs none", ("SARIMAX_DynamicReg", "median_28d_complete"), ("SARIMAX_DynamicReg", "none")),
                ("LSTM_723d_Rep: latest_avail vs none", ("LSTM_723d_FullRefit_Rep", "latest_avail_same_hour"), ("LSTM_723d_FullRefit_Rep", "none")),
                ("LSTM_723d_Rep: static_feb_1_28 vs none", ("LSTM_723d_FullRefit_Rep", "static_feb_1_28"), ("LSTM_723d_FullRefit_Rep", "none")),
                ("LSTM_723d_Rep: expanding_all vs none", ("LSTM_723d_FullRefit_Rep", "expanding_all_complete"), ("LSTM_723d_FullRefit_Rep", "none")),
                ("LSTM_723d_Rep: median_28d vs none", ("LSTM_723d_FullRefit_Rep", "median_28d_complete"), ("LSTM_723d_FullRefit_Rep", "none")),
                ("LSTM_723d_Rep (Adaptation): median_28d vs static_feb_1_28", ("LSTM_723d_FullRefit_Rep", "median_28d_complete"), ("LSTM_723d_FullRefit_Rep", "static_feb_1_28")),
                ("LSTM_723d_Rep (Adaptation): median_28d vs expanding_all", ("LSTM_723d_FullRefit_Rep", "median_28d_complete"), ("LSTM_723d_FullRefit_Rep", "expanding_all_complete")),
                ("LSTM_723d_3SeedEns: latest_avail vs none", ("LSTM_723d_FullRefit_3SeedEns", "latest_avail_same_hour"), ("LSTM_723d_FullRefit_3SeedEns", "none")),
                ("LSTM_723d_3SeedEns: static_feb_1_28 vs none", ("LSTM_723d_FullRefit_3SeedEns", "static_feb_1_28"), ("LSTM_723d_FullRefit_3SeedEns", "none")),
                ("LSTM_723d_3SeedEns: expanding_all vs none", ("LSTM_723d_FullRefit_3SeedEns", "expanding_all_complete"), ("LSTM_723d_FullRefit_3SeedEns", "none")),
                ("LSTM_723d_3SeedEns: median_28d vs none", ("LSTM_723d_FullRefit_3SeedEns", "median_28d_complete"), ("LSTM_723d_FullRefit_3SeedEns", "none")),
                ("LSTM_723d_3SeedEns (Adaptation): median_28d vs static_feb_1_28", ("LSTM_723d_FullRefit_3SeedEns", "median_28d_complete"), ("LSTM_723d_FullRefit_3SeedEns", "static_feb_1_28")),
                ("LSTM_723d_3SeedEns (Adaptation): median_28d vs expanding_all", ("LSTM_723d_FullRefit_3SeedEns", "median_28d_complete"), ("LSTM_723d_FullRefit_3SeedEns", "expanding_all_complete")),
                # Cross-model gap comparisons (explicitly distinguishing vs uncorrected SARIMAX and vs corrected SARIMAX!)
                ("Gap BEFORE corr: Ridge(none) vs SARIMAX(none)", ("Ridge_Compact", "none"), ("SARIMAX_DynamicReg", "none")),
                ("Gap vs Uncorrected SARIMAX: Ridge(28d) vs SARIMAX(none)", ("Ridge_Compact", "median_28d_complete"), ("SARIMAX_DynamicReg", "none")),
                ("Gap BOTH 28d Corrected: Ridge(28d) vs SARIMAX(28d)", ("Ridge_Compact", "median_28d_complete"), ("SARIMAX_DynamicReg", "median_28d_complete")),
                ("Gap vs Uncorrected SARIMAX: LSTM723d_3SeedEns(28d) vs SARIMAX(none)", ("LSTM_723d_FullRefit_3SeedEns", "median_28d_complete"), ("SARIMAX_DynamicReg", "none")),
                ("Gap BOTH 28d Corrected: LSTM723d_3SeedEns(28d) vs SARIMAX(28d)", ("LSTM_723d_FullRefit_3SeedEns", "median_28d_complete"), ("SARIMAX_DynamicReg", "median_28d_complete")),
                ("Gap BOTH 28d Corrected: LSTM723d_Rep(28d) vs Ridge(28d)", ("LSTM_723d_FullRefit_Rep", "median_28d_complete"), ("Ridge_Compact", "median_28d_complete")),
                ("Gap BOTH 28d Corrected: LSTM723d_3SeedEns(28d) vs Ridge(28d)", ("LSTM_723d_FullRefit_3SeedEns", "median_28d_complete"), ("Ridge_Compact", "median_28d_complete")),
            ]
            if "median_56d_complete" in rule_list:
                sig_pairs.extend(
                    [
                        ("Ridge: median_56d vs none", ("Ridge_Compact", "median_56d_complete"), ("Ridge_Compact", "none")),
                        ("Ridge: median_56d vs median_28d", ("Ridge_Compact", "median_56d_complete"), ("Ridge_Compact", "median_28d_complete")),
                        ("SARIMAX: median_56d vs none", ("SARIMAX_DynamicReg", "median_56d_complete"), ("SARIMAX_DynamicReg", "none")),
                        ("LSTM_723d_3SeedEns: median_56d vs none", ("LSTM_723d_FullRefit_3SeedEns", "median_56d_complete"), ("LSTM_723d_FullRefit_3SeedEns", "none")),
                        ("Gap vs Uncorrected SARIMAX: Ridge(56d) vs SARIMAX(none)", ("Ridge_Compact", "median_56d_complete"), ("SARIMAX_DynamicReg", "none")),
                        ("Gap BOTH 56d Corrected: Ridge(56d) vs SARIMAX(56d)", ("Ridge_Compact", "median_56d_complete"), ("SARIMAX_DynamicReg", "median_56d_complete")),
                    ]
                )

            for label, ck, rk in sig_pairs:
                st_mae = _paired_stat(
                    _daily_mae_series(y_true_2d, win_preds[ck]),
                    _daily_mae_series(y_true_2d, win_preds[rk]),
                )
                st_pk20 = paired_peak_conditional_test(
                    y_true_2d, win_preds[ck], win_preds[rk], peak_quantile=0.80, loss_type="under"
                )
                st_pk20_ov = paired_peak_conditional_test(
                    y_true_2d, win_preds[ck], win_preds[rk], peak_quantile=0.80, loss_type="over"
                )
                st_pk5 = paired_peak_conditional_test(
                    y_true_2d, win_preds[ck], win_preds[rk], peak_quantile=0.95, loss_type="under"
                )
                ec_sig_rows.append(
                    {
                        "grid": ba,
                        "eval_window": win_name,
                        "n_eval_days": n_win_days,
                        "comparison": label,
                        "delta_daily_mae_mw": st_mae["delta_mean_mw"],
                        "mae_ci95_low": st_mae["ci95_low_mw"],
                        "mae_ci95_high": st_mae["ci95_high_mw"],
                        "mae_hln_dm_p": st_mae["hln_dm_p"],
                        "delta_peak20_under_mw": round(st_pk20["delta_peak_hour_mean_mw"], 2),
                        "peak20_under_ci95_low": round(st_pk20["boot_ci95_low_mw"], 2),
                        "peak20_under_ci95_high": round(st_pk20["boot_ci95_high_mw"], 2),
                        "peak20_under_boot_p": round(st_pk20["boot_p"], 4),
                        "delta_peak20_over_mw": round(st_pk20_ov["delta_peak_hour_mean_mw"], 2),
                        "peak20_over_boot_p": round(st_pk20_ov["boot_p"], 4),
                        "delta_peak5_under_mw": round(st_pk5["delta_peak_hour_mean_mw"], 2),
                        "peak5_under_boot_p": round(st_pk5["boot_p"], 4),
                    }
                )

        # Diurnal EIA-930 summary
        eia_hf = pd.read_csv(hourly_dir / f"{ba.lower()}__external_operational_ref__eia930_ba_dayahead_forecast_2024.csv")
        night_1_4 = eia_hf[eia_hf["local_hour"].isin([1, 2, 3, 4])]
        day_6_23 = eia_hf[eia_hf["local_hour"].between(6, 23)]
        peak_16_19 = eia_hf[eia_hf["local_hour"].between(16, 19)]
        eia930_diurnal_audit[ba] = {
            "all_24h": {
                "mae_mw": round(float(eia_hf["abs_error_mw"].mean()), 2),
                "bias_mw": round(float(eia_hf["signed_error_mw"].mean()), 2),
                "under_rate_pct": round(float(100.0 * (eia_hf["signed_error_mw"] < 0).mean()), 2),
            },
            "overnight_01_04": {
                "mae_mw": round(float(night_1_4["abs_error_mw"].mean()), 2),
                "bias_mw": round(float(night_1_4["signed_error_mw"].mean()), 2),
                "median_bias_mw": round(float(night_1_4["signed_error_mw"].median()), 2),
                "under_rate_pct": round(float(100.0 * (night_1_4["signed_error_mw"] < 0).mean()), 2),
                "weekday_bias_mw": round(float(night_1_4[night_1_4["is_weekend"] == 0]["signed_error_mw"].mean()), 2),
                "weekend_bias_mw": round(float(night_1_4[night_1_4["is_weekend"] == 1]["signed_error_mw"].mean()), 2),
            },
            "daytime_06_23": {
                "mae_mw": round(float(day_6_23["abs_error_mw"].mean()), 2),
                "bias_mw": round(float(day_6_23["signed_error_mw"].mean()), 2),
                "under_rate_pct": round(float(100.0 * (day_6_23["signed_error_mw"] < 0).mean()), 2),
            },
            "evening_peak_16_19": {
                "mae_mw": round(float(peak_16_19["abs_error_mw"].mean()), 2),
                "bias_mw": round(float(peak_16_19["signed_error_mw"].mean()), 2),
                "under_rate_pct": round(float(100.0 * (peak_16_19["signed_error_mw"] < 0).mean()), 2),
            },
        }

    comp_df.to_csv(out_dir / "rq2_model_comparison_2024.csv", index=False)
    sig_df.to_csv(out_dir / "rq2_paired_significance_2024.csv", index=False)
    pd.DataFrame(ec_rows).to_csv(out_dir / "rq2_error_correction_2024.csv", index=False)
    pd.DataFrame(ec_sig_rows).to_csv(out_dir / "rq2_error_correction_sig_2024.csv", index=False)

    summary_payload["sarimax_fgls_repair_comparison"] = sarimax_fgls_repair_comparison
    summary_payload["sarimax_d0_vs_d1_ablation"] = sarimax_d0_d1_updated
    summary_payload["eia930_diurnal_audit"] = eia930_diurnal_audit
    summary_payload["sarimax_convergence_audit"] = sarimax_conv_records
    summary_payload["sarimax_dst_matched_mle_sensitivity"] = sarimax_dst_matched_mle
    summary_payload["lstm_single_seed_latest_avail_audit"] = lstm_single_seed_latest_audit
    summary_payload["inventory"] = {
        "n_comparison_table_rows": int(len(comp_df)),
        "n_hourly_csv_files": int(len(list(hourly_dir.glob("*.csv")))),
        "n_paired_significance_rows": int(len(sig_df)),
        "n_error_correction_rows": int(len(ec_rows)),
        "n_error_correction_sig_rows": int(len(ec_sig_rows)),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(
        f"\n[Final Station 3 Repair & Audit] Complete! Updated comparison={len(comp_df)} rows, "
        f"error_correction={len(ec_rows)} rows, ec_sig={len(ec_sig_rows)} rows.",
        flush=True,
    )
    return summary_path


if __name__ == "__main__":
    import sys

    if "--error-correction-and-convergence" in sys.argv:
        run_station3_error_correction_and_convergence_audit()
    elif "--supplement-only" in sys.argv:
        run_station3_supplemental_verification()
    else:
        run_station3_experiments()
        run_station3_supplemental_verification()
        run_station3_error_correction_and_convergence_audit()
