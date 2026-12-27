"""Station 2 (Revised) Empirical Runner: Unconfounded Leakage Sensitivity & RQ1 Factorial Analysis.

Revisions addressing Peer-Review Audit (Station 2 Review):
1. Zero short-lag ERA5 violation in primary forecast baseline: decouples GFS temperature
   (`ARCHIVED_FORECAST_GFS`) from RH/radiation (`AuxWeatherMode.NONE` pure temperature track
   AND `AuxWeatherMode.ERA5_5D_LAG` >= 120h delayed ERA5 track), while separately auditing
   short-lag reanalysis RH/radiation (`OBS_SAMEHOUR_BACKTEST`) and ex-post ERA5 variable-by-variable.
2. Strict dispatch seam isolation: `sub_train` ends on `2023-06-29` so all training target hours
   complete before the first `sub_tune` (`2023-07-01`) dispatch at `2023-06-30 10:00`.
3. Same-exam-day, matched-sample-size (`N_train = 723`), 5-seed random-split leakage experiment
   isolating future-neighbor interpolation without changing evaluation dates.
4. Complete 2x2 factorial interaction test (`{Obs-Lag Temp, GFS Forecast Temp} x {Linear T, Quadratic T+T^2}`)
   with paired daily difference-in-differences HLN-DM & 7-day Block Bootstrap CIs.
5. Train-tuned regional degree-day thresholds `(T_heat*, T_cool*)` selected strictly on
   `2022-01..2023-06 -> 2023-07..2023-12` (zero 2024 access) alongside fixed `18/22C`, `T+T^2`,
   and 5-uniform-knot cubic B-splines, plus temperature-bin error diagnostics.
6. Strictly nested load-history comparison (`PURE_168H` vs `COMPACT_ALIGNED` vs `NESTED_168H_PLUS_ALIGNED`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.config import load_config, resolve_project_path
from src.evaluation.metrics import (
    compute_insample_seasonal_naive_mae,
    evaluate_forecast,
    mae,
)
from src.evaluation.statistical_tests import (
    diebold_mariano_test,
    paired_block_bootstrap_ci,
)
from src.features.pipeline import (
    AuxWeatherMode,
    FoldFeaturePipeline,
    LoadHistoryMode,
    WeatherFeatureSpec,
    WeatherInfoMode,
)
from src.models.regularized_linear import (
    DirectRegularizedForecaster,
    tune_regularized_forecaster,
)
from src.models.seasonal_naive import DayAheadSeasonalNaive
from src.splits.rolling_origin import (
    DayAheadDispatchSchedule,
    assert_disjoint_schedules,
    build_day_ahead_dispatch_schedule,
    filter_schedule_by_complete_columns,
    slice_schedule_by_date,
)

GFS_TEMP_COLS = ("fcst_temp_d1_c", "fcst_temp_d2_c")


def _daily_mae_series(y_true_2d: np.ndarray, y_pred_2d: np.ndarray) -> np.ndarray:
    n_days = y_true_2d.shape[0]
    daily_err = np.full(n_days, np.nan, dtype=float)
    for i in range(n_days):
        yt, yp = y_true_2d[i], y_pred_2d[i]
        v = np.isfinite(yt) & np.isfinite(yp)
        if np.any(v):
            daily_err[i] = float(np.mean(np.abs(yt[v] - yp[v])))
    return daily_err


def _compare_paired_series(loss_cand: np.ndarray, loss_ref: np.ndarray) -> dict[str, float]:
    dm = diebold_mariano_test(loss_cand, loss_ref, horizon_lag=1, hac_max_lag=6)
    bb = paired_block_bootstrap_ci(loss_cand, loss_ref, block_size=7, n_boot=2000, seed=42)
    return {
        "delta_mae_mw": round(dm["mean_diff"], 2),
        "ci95_low_mw": round(bb["ci_low"], 2),
        "ci95_high_mw": round(bb["ci_high"], 2),
        "hln_dm_stat": round(dm["hln_dm_stat"], 3),
        "hln_dm_p": round(dm["p_value"], 4),
        "boot_p": round(bb["p_boot"], 4),
    }


def _compare_paired(
    y_true_2d: np.ndarray,
    pred_candidate_2d: np.ndarray,
    pred_ref_2d: np.ndarray,
) -> dict[str, float]:
    return _compare_paired_series(
        _daily_mae_series(y_true_2d, pred_candidate_2d),
        _daily_mae_series(y_true_2d, pred_ref_2d),
    )


def _run_tuned_model(
    df: pd.DataFrame,
    sub_train_s: DayAheadDispatchSchedule,
    sub_tune_s: DayAheadDispatchSchedule,
    full_train_s: DayAheadDispatchSchedule,
    eval_s: DayAheadDispatchSchedule,
    penalty: str = "ridge",
    n_trials: int = 12,
    **kwargs: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    tuning = tune_regularized_forecaster(
        df=df,
        train_schedule=sub_train_s,
        tune_schedule=sub_tune_s,
        penalty=penalty,  # type: ignore[arg-type]
        n_trials=n_trials,
        **kwargs,
    )
    model = DirectRegularizedForecaster(
        penalty=penalty,  # type: ignore[arg-type]
        alpha=tuning.best_alpha,
        **kwargs,
    ).fit(df, full_train_s)
    preds, lat_ms = model.predict_schedule(df, eval_s)
    meta = {
        "best_alpha": round(tuning.best_alpha, 6),
        "tuning_sec": round(tuning.tuning_time_sec, 3),
        "fit_sec": round(model.fit_time_sec_, 3),
        "infer_ms_per_day": round(lat_ms, 3),
        "n_features": len(model.feature_names_),
    }
    return preds, meta


def _tune_regional_hdd_cdd_thresholds(
    df: pd.DataFrame,
    sub_train_s: DayAheadDispatchSchedule,
    sub_tune_s: DayAheadDispatchSchedule,
    aux_mode: AuxWeatherMode,
    weather_spec: WeatherFeatureSpec = WeatherFeatureSpec.PHYSICAL_HDD_CDD,
) -> tuple[float, float, float]:
    """Select `(T_heat*, T_cool*, alpha*)` strictly on `sub_train -> sub_tune` (zero 2024 access!)."""
    heat_grid = (10.0, 13.0, 15.0, 18.0, 20.0)
    cool_grid = (15.0, 18.0, 20.0, 22.0, 24.0)
    best_score = float("inf")
    best_tuple = (18.0, 22.0, 1.0)

    for th in heat_grid:
        for tc in cool_grid:
            if th > tc:
                continue
            tr = tune_regularized_forecaster(
                df=df,
                train_schedule=sub_train_s,
                tune_schedule=sub_tune_s,
                penalty="ridge",
                n_trials=6,
                include_calendar=True,
                weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
                aux_weather_mode=aux_mode,
                weather_feature_spec=weather_spec,
                load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
                hdd_base_temp_c=th,
                cdd_base_temp_c=tc,
            )
            score = min(tr.val_mae_by_alpha.values())
            if score < best_score:
                best_score = score
                best_tuple = (th, tc, tr.best_alpha)
    return best_tuple


def _run_exp1_audit_for_grid(
    df: pd.DataFrame,
    sub_train_s: DayAheadDispatchSchedule,
    sub_tune_s: DayAheadDispatchSchedule,
    full_train_s: DayAheadDispatchSchedule,
    eval_s: DayAheadDispatchSchedule,
    y_eval_raw: np.ndarray,
    y_naive_eval: np.ndarray,
    insample_naive_mae: float,
) -> dict[str, Any]:
    """Unconfounded Exp 1: Variable-isolated ex-post weather decomposition + same-exam random split."""
    rows: list[dict[str, Any]] = []

    # 0. ERA5-lag-compliant baseline: GFS forecast temperature + >=120h (5-day) lagged ERA5 RH/radiation
    base_kw = dict(
        include_calendar=True,
        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
        aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
        weather_feature_spec=WeatherFeatureSpec.QUADRATIC,
        load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
        nwp_delivery_lag_hours=5,
    )
    preds_base, meta_base = _run_tuned_model(df, sub_train_s, sub_tune_s, full_train_s, eval_s, **base_kw)
    m_base = evaluate_forecast(y_eval_raw, preds_base, y_naive_eval, insample_naive_mae)

    def _add_row(proto: str, desc: str, preds: np.ndarray, alpha_val: float) -> None:
        m = evaluate_forecast(y_eval_raw, preds, y_naive_eval, insample_naive_mae)
        st = _compare_paired(y_eval_raw, preds, preds_base) if proto != "0_Baseline_GFS_Temp_ERA5_5dAux" else {
            "delta_mae_mw": 0.0, "ci95_low_mw": 0.0, "ci95_high_mw": 0.0, "hln_dm_p": 1.0
        }
        rows.append(
            {
                "protocol": proto,
                "mechanism": desc,
                "mae_mw": round(m["mae"], 2),
                "rmse_mw": round(m["rmse"], 2),
                "mase": round(m["mase"], 4),
                "delta_vs_base_mw": round(m["mae"] - m_base["mae"], 2),
                "delta_vs_base_pct": round(100.0 * (m["mae"] - m_base["mae"]) / m_base["mae"], 2),
                "ci95_low_mw": st["ci95_low_mw"],
                "ci95_high_mw": st["ci95_high_mw"],
                "hln_dm_p": st["hln_dm_p"],
                "best_alpha": alpha_val,
            }
        )

    _add_row(
        "0_Baseline_GFS_Temp_ERA5_5dAux",
        "Historical backtest respecting 2h EIA load buffer, 5h GFS lag, and 5d ERA5 RH/rad lag",
        preds_base,
        meta_base["best_alpha"],
    )

    # 1a. Swap ONLY Temperature to Ex-Post ERA5 (keep 5d-lag ERA5 RH/radiation constant!)
    p_1a, m_1a = _run_tuned_model(
        df, sub_train_s, sub_tune_s, full_train_s, eval_s,
        **dict(base_kw, weather_info_mode=WeatherInfoMode.ORACLE_REALIZED_ERA5, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG),
    )
    _add_row("1a_ExPost_Temp_Only", "Ex-post target ERA5 temperature ONLY (RH/rad kept at 5d ERA5 lag)", p_1a, m_1a["best_alpha"])

    # 1b. Swap ONLY RH & Radiation to Ex-Post ERA5 (keep GFS forecast temperature constant!)
    p_1b, m_1b = _run_tuned_model(
        df, sub_train_s, sub_tune_s, full_train_s, eval_s,
        **dict(base_kw, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.EXPOST_ERA5),
    )
    _add_row("1b_ExPost_RH_Rad_Only", "Ex-post target ERA5 RH & radiation ONLY (temperature kept at GFS forecast)", p_1b, m_1b["best_alpha"])

    # 1c. Swap ALL THREE (Temp + RH + Radiation) to Ex-Post ERA5
    p_1c, m_1c = _run_tuned_model(
        df, sub_train_s, sub_tune_s, full_train_s, eval_s,
        **dict(base_kw, weather_info_mode=WeatherInfoMode.ORACLE_REALIZED_ERA5, aux_weather_mode=AuxWeatherMode.EXPOST_ERA5),
    )
    _add_row("1c_ExPost_Temp_And_RH_Rad", "Ex-post target ERA5 for temperature, RH, AND radiation jointly", p_1c, m_1c["best_alpha"])

    # 1d. Near-real-time reanalysis approximation (3–26h lagged ERA5 RH/rad instead of 5d lag)
    p_1d, m_1d = _run_tuned_model(
        df, sub_train_s, sub_tune_s, full_train_s, eval_s,
        **dict(base_kw, aux_weather_mode=AuxWeatherMode.OBS_SAMEHOUR_BACKTEST),
    )
    _add_row("1d_ShortLag_ERA5_RH_Rad_Approx", "GFS temp + 3–26h lagged ERA5 RH/rad (simulated station-obs approximation)", p_1d, m_1d["best_alpha"])

    # 2. Ignored 2h EIA load buffer & 5h GFS NWP delivery lag
    sched_unbuf = filter_schedule_by_complete_columns(
        df,
        build_day_ahead_dispatch_schedule(df, local_dispatch_hour=10, load_pub_buffer_hours=0, min_history_hours=360),
        GFS_TEMP_COLS,
    )
    st_u = slice_schedule_by_date(sched_unbuf, "2022-01-01", "2023-06-29")
    tu_u = slice_schedule_by_date(sched_unbuf, "2023-07-01", "2023-12-31")
    ft_u = slice_schedule_by_date(sched_unbuf, "2022-01-01", "2023-12-31")
    ev_u = slice_schedule_by_date(sched_unbuf, "2024-02-01", "2024-12-31")
    p_2, m_2 = _run_tuned_model(
        df, st_u, tu_u, ft_u, ev_u, **dict(base_kw, nwp_delivery_lag_hours=-24)
    )
    _add_row("2_Ignored_Load_And_NWP_Buffers", "0h EIA load buffer (09:00 load) + unbuffered GFS d1 across all 24h", p_2, m_2["best_alpha"])

    # 3. Global pre-split scaling across 2022–2024
    H = eval_s.target_indices_2d.shape[1]
    preds_gscale = np.empty_like(y_eval_raw)
    full_22_24_end = int(eval_s.target_indices_2d.max()) + 1
    df_22_24 = df.iloc[:full_22_24_end]
    for h in range(H):
        pipe_g = FoldFeaturePipeline(freq="h", **base_kw).fit(df_22_24)
        m_tr = pipe_g.build_dispatch_step_xy(
            df, full_train_s.load_avail_indices, full_train_s.dispatch_indices,
            full_train_s.target_indices_2d[:, h], horizon_step=h + 1,
        )
        m_ev = pipe_g.build_dispatch_step_xy(
            df, eval_s.load_avail_indices, eval_s.dispatch_indices,
            eval_s.target_indices_2d[:, h], horizon_step=h + 1,
        )
        v_tr = m_tr.y_valid_mask
        g_x_scaler = StandardScaler().fit(np.vstack([m_tr.X[v_tr], m_ev.X]))
        y_tr_sc = pipe_g.scale_target(m_tr.y_raw[v_tr])
        est = Ridge(alpha=meta_base["best_alpha"], random_state=42)
        est.fit(g_x_scaler.transform(m_tr.X[v_tr]), y_tr_sc)
        preds_gscale[:, h] = pipe_g.inverse_scale_target(est.predict(g_x_scaler.transform(m_ev.X)))
    _add_row("3_Global_PreSplit_Scaling", "Feature & target scalers fitted across full 2022–2024 timeline", preds_gscale, meta_base["best_alpha"])

    # 4. Unconfounded Same-Exam-Day, Matched-N_train (723 days), 5-Seed Random Day Split Experiment!
    # For each seed: randomly hold out 50% of 2024 days (167 days) as the FIXED exam paper;
    # compare Chronological Train (723 past days in 2022–2023) vs. Interleaved Random Train
    # (557 random days from 2022–2023 + the remaining 166 interleaved 2024 days = exact 723 days!).
    n_train_target = len(full_train_s)
    n_eval = len(eval_s)
    n_exam = n_eval // 2 + 1  # 167 fixed 2024 exam days per seed
    n_2024_in_train = n_eval - n_exam  # 166 interleaved 2024 days

    chrono_maes, random_maes, diffs = [], [], []
    for sd in (42, 102, 202, 302, 402):
        rng = np.random.default_rng(sd)
        perm_24 = rng.permutation(n_eval)
        exam_idx_24 = np.sort(perm_24[:n_exam])
        leak_idx_24 = np.sort(perm_24[n_exam:])
        keep_past = np.sort(rng.choice(n_train_target, size=n_train_target - n_2024_in_train, replace=False))

        exam_sched = DayAheadDispatchSchedule(
            target_dates=tuple(eval_s.target_dates[i] for i in exam_idx_24),
            dispatch_indices=eval_s.dispatch_indices[exam_idx_24],
            load_avail_indices=eval_s.load_avail_indices[exam_idx_24],
            target_indices_2d=eval_s.target_indices_2d[exam_idx_24],
            local_dispatch_hour=eval_s.local_dispatch_hour,
            load_pub_buffer_hours=eval_s.load_pub_buffer_hours,
            skipped_dst_or_partial_dates=eval_s.skipped_dst_or_partial_dates,
        )
        interleaved_train = DayAheadDispatchSchedule(
            target_dates=tuple(full_train_s.target_dates[i] for i in keep_past)
            + tuple(eval_s.target_dates[i] for i in leak_idx_24),
            dispatch_indices=np.concatenate([full_train_s.dispatch_indices[keep_past], eval_s.dispatch_indices[leak_idx_24]]),
            load_avail_indices=np.concatenate([full_train_s.load_avail_indices[keep_past], eval_s.load_avail_indices[leak_idx_24]]),
            target_indices_2d=np.vstack([full_train_s.target_indices_2d[keep_past], eval_s.target_indices_2d[leak_idx_24]]),
            local_dispatch_hour=eval_s.local_dispatch_hour,
            load_pub_buffer_hours=eval_s.load_pub_buffer_hours,
            skipped_dst_or_partial_dates=eval_s.skipped_dst_or_partial_dates,
        )
        assert len(interleaved_train) == len(full_train_s)

        y_exam = y_eval_raw[exam_idx_24]
        v_exam = np.isfinite(y_exam)
        p_chrono_exam = preds_base[exam_idx_24]
        mod_rand = DirectRegularizedForecaster(
            penalty="ridge", alpha=meta_base["best_alpha"], **base_kw
        ).fit(df, interleaved_train)
        p_rand_exam, _ = mod_rand.predict_schedule(df, exam_sched)

        c_mae = mae(y_exam[v_exam], p_chrono_exam[v_exam])
        r_mae = mae(y_exam[v_exam], p_rand_exam[v_exam])
        chrono_maes.append(c_mae)
        random_maes.append(r_mae)
        diffs.append(r_mae - c_mae)

    same_exam_summary = {
        "n_seeds": 5,
        "n_train_days_matched": int(n_train_target),
        "n_2024_exam_days_per_seed": int(n_exam),
        "chrono_mae_mean_mw": round(float(np.mean(chrono_maes)), 2),
        "chrono_mae_std_mw": round(float(np.std(chrono_maes, ddof=1)), 2),
        "interleaved_random_mae_mean_mw": round(float(np.mean(random_maes)), 2),
        "interleaved_random_mae_std_mw": round(float(np.std(random_maes, ddof=1)), 2),
        "paired_delta_mae_mean_mw": round(float(np.mean(diffs)), 2),
        "paired_delta_mae_std_mw": round(float(np.std(diffs, ddof=1)), 2),
        "paired_delta_pct_mean": round(float(100.0 * np.mean(diffs) / np.mean(chrono_maes)), 2),
    }

    return {"table": rows, "controlled_same_exam_random_split": same_exam_summary}


def _run_rq1_for_grid(
    df: pd.DataFrame,
    sub_train_s: DayAheadDispatchSchedule,
    sub_tune_s: DayAheadDispatchSchedule,
    full_train_s: DayAheadDispatchSchedule,
    eval_s: DayAheadDispatchSchedule,
    y_eval_raw: np.ndarray,
    y_naive_eval: np.ndarray,
    insample_naive_mae: float,
    n_trials: int = 12,
) -> dict[str, Any]:
    preds_store: dict[str, np.ndarray] = {"I0_Seasonal_Naive_168h": y_naive_eval}
    records: list[dict[str, Any]] = []

    m_naive = evaluate_forecast(y_eval_raw, y_naive_eval, y_naive_eval, insample_naive_mae)
    records.append(
        {
            "group": "Baseline",
            "experiment_id": "I0_Seasonal_Naive_168h",
            "description": "Weekly Seasonal Naive (t - 168h <= 07:00 avail)",
            "mae_mw": round(m_naive["mae"], 2),
            "rmse_mw": round(m_naive["rmse"], 2),
            "smape_pct": round(m_naive["smape"], 3),
            "mase": round(m_naive["mase"], 4),
            "peak_under_mae_mw": round(m_naive["peak_underforecast_mae"], 2),
            "skill_vs_naive_pct": 0.0,
            "best_alpha": None,
            "n_features": 1,
            "extra": "",
        }
    )

    # Pre-select train-tuned regional degree-day thresholds STRICTLY on 2022–2023 (zero 2024 access!)
    th_pure, tc_pure, _ = _tune_regional_hdd_cdd_thresholds(
        df, sub_train_s, sub_tune_s, aux_mode=AuxWeatherMode.ERA5_5D_LAG, weather_spec=WeatherFeatureSpec.PHYSICAL_HDD_CDD
    )
    th_int, tc_int, _ = _tune_regional_hdd_cdd_thresholds(
        df, sub_train_s, sub_tune_s, aux_mode=AuxWeatherMode.ERA5_5D_LAG, weather_spec=WeatherFeatureSpec.PHYSICAL_HDD_CDD_INTERACT
    )
    print(f"  [Train-Tuned Thresholds 2022–2023] Pure HDD/CDD=({th_pure}C, {tc_pure}C); Interact=({th_int}C, {tc_int}C)")

    specs: list[tuple[str, str, str, str, dict[str, Any], str]] = [
        # --- RQ1A: Information Ladder (ERA5-5d-lag compliant + Pure Temp-Only comparison) ---
        (
            "RQ1A_Info_Ladder", "I1_Load_Only",
            "Compact target-aligned + recency load lags only", "ridge",
            dict(include_calendar=False, weather_info_mode=WeatherInfoMode.NONE, aux_weather_mode=AuxWeatherMode.NONE, weather_feature_spec=WeatherFeatureSpec.NONE, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        (
            "RQ1A_Info_Ladder", "I2_Load_Calendar",
            "Load lags + U.S. federal holidays & Fourier calendar", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.NONE, aux_weather_mode=AuxWeatherMode.NONE, weather_feature_spec=WeatherFeatureSpec.NONE, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        (
            "RQ1A_Info_Ladder", "I3a_ERA5_5dLag_Linear",
            "Load + Calendar + ERA5 weather (>=120h release lag, Linear T)", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.HIST_ERA5_5D, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.RAW_LINEAR, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        (
            "RQ1A_Info_Ladder", "I3b_ERA5_5dLag_Quadratic",
            "Load + Calendar + ERA5 weather (>=120h release lag, Quadratic T+T^2)", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.HIST_ERA5_5D, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.QUADRATIC, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        # --- RQ1B: Complete 2x2 Factorial (Obs-Lag vs GFS Forecast) x (Linear vs Quadratic) ---
        # First with ERA5_5D_LAG auxiliary RH/rad (no short-lag ERA5 violation!):
        (
            "RQ1B_2x2_Interaction_5dAux", "J1_ObsLagTemp_Linear_5dAux",
            "Same-hour lag temp (<=07:00 backtest) + Linear T + 5d-lag RH/rad", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.HIST_OBS_LAG, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.RAW_LINEAR, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        (
            "RQ1B_2x2_Interaction_5dAux", "J2_ObsLagTemp_Quadratic_5dAux",
            "Same-hour lag temp (<=07:00 backtest) + Quadratic T+T^2 + 5d-lag RH/rad", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.HIST_OBS_LAG, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.QUADRATIC, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        (
            "RQ1B_2x2_Interaction_5dAux", "J3_GFSTemp_Linear_5dAux",
            "Archived GFS forecast temp + Linear T + 5d-lag RH/rad", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.RAW_LINEAR, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        (
            "RQ1B_2x2_Interaction_5dAux", "J4_GFSTemp_Quadratic_5dAux",
            "Archived GFS forecast temp + Quadratic T+T^2 + 5d-lag RH/rad", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.QUADRATIC, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        # Second with AuxWeatherMode.NONE (100% pure temperature-only, ZERO ERA5 dependency at all!):
        (
            "RQ1B_2x2_Pure_TempOnly", "T1_ObsLagTemp_Linear_Pure",
            "Pure temperature-only (no RH/rad): Same-hour lag temp + Linear T", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.HIST_OBS_LAG, aux_weather_mode=AuxWeatherMode.NONE, weather_feature_spec=WeatherFeatureSpec.RAW_LINEAR, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        (
            "RQ1B_2x2_Pure_TempOnly", "T2_ObsLagTemp_Quadratic_Pure",
            "Pure temperature-only (no RH/rad): Same-hour lag temp + Quadratic T+T^2", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.HIST_OBS_LAG, aux_weather_mode=AuxWeatherMode.NONE, weather_feature_spec=WeatherFeatureSpec.QUADRATIC, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        (
            "RQ1B_2x2_Pure_TempOnly", "T3_GFSTemp_Linear_Pure",
            "Pure temperature-only (no RH/rad): Archived GFS forecast temp + Linear T", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.NONE, weather_feature_spec=WeatherFeatureSpec.RAW_LINEAR, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        (
            "RQ1B_2x2_Pure_TempOnly", "T4_GFSTemp_Quadratic_Pure",
            "Pure temperature-only (no RH/rad): Archived GFS forecast temp + Quadratic T+T^2", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.NONE, weather_feature_spec=WeatherFeatureSpec.QUADRATIC, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        (
            "RQ1B_2x2_Pure_TempOnly", "T5_GFSTemp_Spline_Pure",
            "Pure temperature-only (no RH/rad): Archived GFS forecast temp + 5-uniform-knot Cubic B-Spline", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.NONE, weather_feature_spec=WeatherFeatureSpec.SPLINE, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        (
            "RQ1B_2x2_Pure_TempOnly", "T6_ExPostERA5Temp_Quadratic_Pure",
            "Pure temperature-only (no RH/rad): Ex-post target ERA5 temp + Quadratic T+T^2", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ORACLE_REALIZED_ERA5, aux_weather_mode=AuxWeatherMode.NONE, weather_feature_spec=WeatherFeatureSpec.QUADRATIC, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "",
        ),
        # --- RQ1C: Thermal Curve & Train-Tuned Threshold Comparison (GFS Temp + 5d-Lag Aux) ---
        (
            "RQ1C_Curve_And_Thresholds", "F2_GFS_Uniform5Knot_Spline_5dAux",
            "GFS temp + 5-uniform-knot Cubic B-Spline(T) + 5d-lag RH/rad", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.SPLINE, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "5 uniform knots on train [min, max]",
        ),
        (
            "RQ1C_Curve_And_Thresholds", "F3a_GFS_Fixed_18_22_HDD_CDD_5dAux",
            "GFS temp + Fixed HDD(18C) & CDD(22C) + 5d-lag RH/rad", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.PHYSICAL_HDD_CDD, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, hdd_base_temp_c=18.0, cdd_base_temp_c=22.0),
            "Fixed (18.0C, 22.0C)",
        ),
        (
            "RQ1C_Curve_And_Thresholds", "F3b_GFS_TrainTuned_HDD_CDD_5dAux",
            f"GFS temp + Train-tuned HDD({th_pure}C) & CDD({tc_pure}C) + 5d-lag RH/rad", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.PHYSICAL_HDD_CDD, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, hdd_base_temp_c=th_pure, cdd_base_temp_c=tc_pure),
            f"Train-tuned ({th_pure}C, {tc_pure}C)",
        ),
        (
            "RQ1C_Curve_And_Thresholds", "F4a_GFS_Fixed18_22_Interact_5dAux",
            "GFS temp + Fixed 18/22C HDD/CDD + squares + CDD*RH + Wknd + 5d-lag RH/rad", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.PHYSICAL_HDD_CDD_INTERACT, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, hdd_base_temp_c=18.0, cdd_base_temp_c=22.0),
            "Fixed (18.0C, 22.0C)",
        ),
        (
            "RQ1C_Curve_And_Thresholds", "F4b_GFS_TrainTuned_Interact_5dAux",
            f"GFS temp + Train-tuned ({th_int}C/{tc_int}C) HDD/CDD + Interact + 5d-lag RH/rad", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.PHYSICAL_HDD_CDD_INTERACT, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED, hdd_base_temp_c=th_int, cdd_base_temp_c=tc_int),
            f"Train-tuned ({th_int}C, {tc_int}C)",
        ),
        # --- RQ1D: Strictly Nested Load-History & L1 Sparsity Check ---
        (
            "RQ1D_Nested_History", "H1_Pure168h_RawLags_Quadratic",
            "Pure 168 raw hourly lags ONLY (no 2w lag or rolling stats) + Calendar + GFS T+T^2 (5dAux)", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.QUADRATIC, load_history_mode=LoadHistoryMode.PURE_168H),
            "168 raw lags",
        ),
        (
            "RQ1D_Nested_History", "H2_Nested168h_Plus_Compact_Quadratic",
            "Strict superset (168 raw lags + all Compact features) + Calendar + GFS T+T^2 (5dAux)", "ridge",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.QUADRATIC, load_history_mode=LoadHistoryMode.NESTED_168H_PLUS_ALIGNED),
            "Strict superset of J4 & H1",
        ),
        (
            "RQ1D_Nested_History", "H3_Compact_Spline_LASSO_5dAux",
            "Compact aligned lags + Calendar + GFS 5-knot Spline + 5dAux (LASSO)", "lasso",
            dict(include_calendar=True, weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS, aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG, weather_feature_spec=WeatherFeatureSpec.SPLINE, load_history_mode=LoadHistoryMode.COMPACT_ALIGNED),
            "Scaled-target L1",
        ),
    ]

    for grp, exp_id, desc, pen, kw, extra_note in specs:
        print(f"  [RQ1] Running {exp_id} ({pen})...")
        preds, meta = _run_tuned_model(
            df, sub_train_s, sub_tune_s, full_train_s, eval_s,
            penalty=pen, n_trials=n_trials, **kw,
        )
        preds_store[exp_id] = preds
        m = evaluate_forecast(y_eval_raw, preds, y_naive_eval, insample_naive_mae)
        records.append(
            {
                "group": grp,
                "experiment_id": exp_id,
                "description": desc,
                "mae_mw": round(m["mae"], 2),
                "rmse_mw": round(m["rmse"], 2),
                "smape_pct": round(m["smape"], 3),
                "mase": round(m["mase"], 4),
                "peak_under_mae_mw": round(m["peak_underforecast_mae"], 2),
                "skill_vs_naive_pct": round(m["skill_vs_naive_mae_pct"], 2),
                "best_alpha": meta["best_alpha"],
                "n_features": meta["n_features"],
                "extra": extra_note,
            }
        )

    # Paired statistical tests (note: exploratory dev-period p-values, unadjusted for multiplicity)
    paired_tests = [
        ("Calendar vs Load-Only", "I2_Load_Calendar", "I1_Load_Only"),
        ("ERA5 5d-Lag Weather (T+T^2) vs No-Weather", "I3b_ERA5_5dLag_Quadratic", "I2_Load_Calendar"),
        ("Pure Obs-Lag Temp (T+T^2) vs No-Weather", "T2_ObsLagTemp_Quadratic_Pure", "I2_Load_Calendar"),
        ("Pure GFS Forecast Temp (Linear) vs No-Weather", "T3_GFSTemp_Linear_Pure", "I2_Load_Calendar"),
        ("Pure GFS Forecast Temp (T+T^2) vs No-Weather", "T4_GFSTemp_Quadratic_Pure", "I2_Load_Calendar"),
        ("Pure Ex-Post ERA5 Temp vs Pure GFS Forecast Temp (T+T^2)", "T6_ExPostERA5Temp_Quadratic_Pure", "T4_GFSTemp_Quadratic_Pure"),
        ("5d-Lag RH/Rad addition over Pure GFS Temp (T+T^2)", "J4_GFSTemp_Quadratic_5dAux", "T4_GFSTemp_Quadratic_Pure"),
        ("Quadratic (T+T^2) vs Linear T [under GFS + 5dAux]", "J4_GFSTemp_Quadratic_5dAux", "J3_GFSTemp_Linear_5dAux"),
        ("Quadratic (T+T^2) vs Linear T [under Obs-Lag + 5dAux]", "J2_ObsLagTemp_Quadratic_5dAux", "J1_ObsLagTemp_Linear_5dAux"),
        ("Fixed 18/22C HDD/CDD vs Quadratic (T+T^2) [5dAux]", "F3a_GFS_Fixed_18_22_HDD_CDD_5dAux", "J4_GFSTemp_Quadratic_5dAux"),
        ("Train-Tuned Regional HDD/CDD vs Fixed 18/22C [5dAux]", "F3b_GFS_TrainTuned_HDD_CDD_5dAux", "F3a_GFS_Fixed_18_22_HDD_CDD_5dAux"),
        ("Train-Tuned Regional HDD/CDD vs Quadratic (T+T^2) [5dAux]", "F3b_GFS_TrainTuned_HDD_CDD_5dAux", "J4_GFSTemp_Quadratic_5dAux"),
        ("5-Uniform-Knot Spline vs Quadratic (T+T^2) [5dAux]", "F2_GFS_Uniform5Knot_Spline_5dAux", "J4_GFSTemp_Quadratic_5dAux"),
        ("5-Uniform-Knot Spline vs Train-Tuned Interact [5dAux]", "F2_GFS_Uniform5Knot_Spline_5dAux", "F4b_GFS_TrainTuned_Interact_5dAux"),
        ("Strict Superset (168h+Compact) vs Compact Aligned", "H2_Nested168h_Plus_Compact_Quadratic", "J4_GFSTemp_Quadratic_5dAux"),
        ("Strict Superset (168h+Compact) vs Pure 168h Raw Lags", "H2_Nested168h_Plus_Compact_Quadratic", "H1_Pure168h_RawLags_Quadratic"),
    ]

    hypothesis_results: list[dict[str, Any]] = []
    for label, cand_id, ref_id in paired_tests:
        stat_res = _compare_paired(y_eval_raw, preds_store[cand_id], preds_store[ref_id])
        hypothesis_results.append(
            {"comparison": label, "candidate": cand_id, "reference": ref_id, **stat_res}
        )

    # Explicit 2x2 Difference-in-Differences Interaction Contrast on additive daily MAE scale:
    # Delta_int = (MAE[GFS, Quad] - MAE[GFS, Lin]) - (MAE[ObsLag, Quad] - MAE[ObsLag, Lin])
    for tag, g_q, g_l, o_q, o_l in [
        (
            "2x2_Interaction_Pure_TempOnly",
            "T4_GFSTemp_Quadratic_Pure", "T3_GFSTemp_Linear_Pure",
            "T2_ObsLagTemp_Quadratic_Pure", "T1_ObsLagTemp_Linear_Pure",
        ),
        (
            "2x2_Interaction_With_5dLag_Aux",
            "J4_GFSTemp_Quadratic_5dAux", "J3_GFSTemp_Linear_5dAux",
            "J2_ObsLagTemp_Quadratic_5dAux", "J1_ObsLagTemp_Linear_5dAux",
        ),
    ]:
        gain_gfs = _daily_mae_series(y_eval_raw, preds_store[g_q]) - _daily_mae_series(y_eval_raw, preds_store[g_l])
        gain_obs = _daily_mae_series(y_eval_raw, preds_store[o_q]) - _daily_mae_series(y_eval_raw, preds_store[o_l])
        st_int = _compare_paired_series(gain_gfs, gain_obs)
        hypothesis_results.append(
            {
                "comparison": f"Additive DiD Interaction ({tag}): [Quad-Lin | GFS] minus [Quad-Lin | ObsLag]",
                "candidate": f"{g_q} - {g_l}",
                "reference": f"{o_q} - {o_l}",
                **st_int,
            }
        )

    # Temperature-bin diagnostic (<18C, 18-22C, >22C) comparing Fixed 18/22C, Train-Tuned HDD/CDD, and Quadratic
    lead_2d = eval_s.target_indices_2d - eval_s.dispatch_indices[:, None]
    use_d1 = lead_2d <= (24 - 5)
    t_gfs_2d = np.where(
        use_d1,
        df["fcst_temp_d1_c"].to_numpy(dtype=float)[eval_s.target_indices_2d],
        df["fcst_temp_d2_c"].to_numpy(dtype=float)[eval_s.target_indices_2d],
    )
    temp_bins: list[dict[str, Any]] = []
    for bin_name, mask_fn in [
        ("<18C", lambda t: t < 18.0),
        ("18_to_22C", lambda t: (t >= 18.0) & (t <= 22.0)),
        (">22C", lambda t: t > 22.0),
    ]:
        bm = mask_fn(t_gfs_2d) & np.isfinite(y_eval_raw)
        n_h = int(np.sum(bm))
        if n_h > 0:
            temp_bins.append(
                {
                    "gfs_temp_bin": bin_name,
                    "n_hours": n_h,
                    "share_pct": round(100.0 * n_h / int(np.sum(np.isfinite(y_eval_raw))), 2),
                    "fixed_18_22_mae_mw": round(mae(y_eval_raw[bm], preds_store["F3a_GFS_Fixed_18_22_HDD_CDD_5dAux"][bm]), 2),
                    "train_tuned_hdd_cdd_mae_mw": round(mae(y_eval_raw[bm], preds_store["F3b_GFS_TrainTuned_HDD_CDD_5dAux"][bm]), 2),
                    "quadratic_mae_mw": round(mae(y_eval_raw[bm], preds_store["J4_GFSTemp_Quadratic_5dAux"][bm]), 2),
                    "spline_5knot_mae_mw": round(mae(y_eval_raw[bm], preds_store["F2_GFS_Uniform5Knot_Spline_5dAux"][bm]), 2),
                }
            )

    return {
        "n_eval_days": int(len(eval_s)),
        "eval_date_range": [eval_s.target_dates[0], eval_s.target_dates[-1]],
        "train_tuned_thresholds_c": {
            "pure_hdd_cdd": [th_pure, tc_pure],
            "interact_hdd_cdd": [th_int, tc_int],
        },
        "records": records,
        "paired_statistical_tests": hypothesis_results,
        "temperature_bin_diagnostics": temp_bins,
    }


def run_station2_experiments(config_path: str | Path | None = None) -> Path:
    cfg = load_config(config_path)
    proc_dir = resolve_project_path(cfg["data"]["processed_dir"])
    out_dir = resolve_project_path("results/station2")
    out_dir.mkdir(parents=True, exist_ok=True)

    disp_cfg = cfg["dispatch"]
    n_trials = int(cfg["tuning"]["symmetric_budget_trials"])

    full_summary: dict[str, Any] = {
        "protocol_note": (
            "Station 2 (Revised) development-period analysis on 2022–2024. "
            "Hyperparameter tuning: 2022-01-01..2023-06-29 -> 2023-07-01..2023-12-31 "
            "(>=1-day dispatch seam gap enforced). Locked refit: 2022-01-01..2023-12-31. "
            "Evaluation: 2024-02-01..2024-12-31 (333 complete 24h days). "
            "2025 load forecast errors were not used for training, tuning, or evaluation "
            "(descriptive 2025 data-quality checks from Station 1 are disclosed)."
        ),
        "grids": {},
    }

    exp1_rows_out, same_exam_out, rq1_rows_out, stat_rows_out, bin_rows_out = [], [], [], [], []

    for ba in ("ISNE", "ERCO"):
        print(f"\n==================== STATION 2 (REVISED): {ba} (2024 Dev Window) ====================")
        df = pd.read_csv(proc_dir / f"{ba.lower()}_hourly_2021_2025.csv")
        sched_all = build_day_ahead_dispatch_schedule(
            df,
            local_dispatch_hour=int(disp_cfg["local_dispatch_hour"]),
            load_pub_buffer_hours=int(disp_cfg["load_publication_buffer_hours"]),
            min_history_hours=360,
        )
        sched = filter_schedule_by_complete_columns(df, sched_all, GFS_TEMP_COLS)

        # Strict >=1-day gap between sub_train (ends 2023-06-29) and sub_tune (starts 2023-07-01)
        sub_train_s = slice_schedule_by_date(sched, "2022-01-01", "2023-06-29")
        sub_tune_s = slice_schedule_by_date(sched, "2023-07-01", "2023-12-31")
        full_train_s = slice_schedule_by_date(sched, "2022-01-01", "2023-12-31")
        eval_s = slice_schedule_by_date(sched, "2024-02-01", "2024-12-31")

        assert_disjoint_schedules(sub_train_s, sub_tune_s, require_targets_before_next_avail=True)
        assert_disjoint_schedules(full_train_s, eval_s, require_targets_before_next_avail=True)

        max_train_row = int(full_train_s.target_indices_2d.max()) + 1
        train_raw_series = df.iloc[:max_train_row]["load_mw"].to_numpy(dtype=float)
        insample_naive_mae = compute_insample_seasonal_naive_mae(train_raw_series, seasonal_period=168)

        y_eval_raw = df["load_mw"].to_numpy(dtype=float)[eval_s.target_indices_2d]
        y_naive_eval = DayAheadSeasonalNaive("weekly_168").fit(df.iloc[:max_train_row]).predict_schedule(df, eval_s)

        print(f"  [Exp 1] Running variable-isolated weather & same-exam random-split audit on {ba}...")
        exp1_res = _run_exp1_audit_for_grid(
            df, sub_train_s, sub_tune_s, full_train_s, eval_s,
            y_eval_raw, y_naive_eval, insample_naive_mae,
        )
        for r in exp1_res["table"]:
            exp1_rows_out.append({"grid": ba, **r})
        same_exam_out.append({"grid": ba, **exp1_res["controlled_same_exam_random_split"]})

        rq1_res = _run_rq1_for_grid(
            df, sub_train_s, sub_tune_s, full_train_s, eval_s,
            y_eval_raw, y_naive_eval, insample_naive_mae, n_trials=n_trials,
        )
        for r in rq1_res["records"]:
            rq1_rows_out.append({"grid": ba, **r})
        for r in rq1_res["paired_statistical_tests"]:
            stat_rows_out.append({"grid": ba, **r})
        for r in rq1_res["temperature_bin_diagnostics"]:
            bin_rows_out.append({"grid": ba, **r})

        full_summary["grids"][ba] = {
            "insample_weekly_naive_mae_mw": round(insample_naive_mae, 2),
            "exp1": exp1_res,
            "rq1": rq1_res,
        }

    pd.DataFrame(exp1_rows_out).to_csv(out_dir / "exp1_leakage_audit_2024.csv", index=False)
    pd.DataFrame(same_exam_out).to_csv(out_dir / "exp1_same_exam_random_split_2024.csv", index=False)
    pd.DataFrame(rq1_rows_out).to_csv(out_dir / "rq1_ablation_metrics_2024.csv", index=False)
    pd.DataFrame(stat_rows_out).to_csv(out_dir / "rq1_statistical_tests_2024.csv", index=False)
    pd.DataFrame(bin_rows_out).to_csv(out_dir / "rq1_temperature_bin_diagnostics_2024.csv", index=False)

    summary_path = out_dir / "station2_summary_2024.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)

    print(f"\n[Station 2 Revised] Complete! Saved all tables to {out_dir}")
    return summary_path


if __name__ == "__main__":
    run_station2_experiments()
