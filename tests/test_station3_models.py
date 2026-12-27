"""Unit tests for unified splits, hourly prediction saving, and Station 3 model causality."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_project_path
from src.evaluation.hourly_diagnostics import (
    apply_causal_error_correction,
    build_hourly_prediction_frame,
    evaluate_peak_and_overall,
    paired_peak_conditional_test,
    save_hourly_predictions,
    summarize_worst_days,
)
from src.features.pipeline import AuxWeatherMode, WeatherFeatureSpec, WeatherInfoMode
from src.models.dhr_arima import HourwiseSARIMAXForecaster
from src.models.gbdt import DirectHistGBForecaster
from src.models.regularized_linear import DirectDifferencedRidgeForecaster
from src.splits.rolling_origin import (
    build_day_ahead_dispatch_schedule,
    build_unified_grid_splits,
    slice_schedule_by_date,
)
from tests.test_leakage_guards import _make_synthetic_hourly


def test_unified_config_splits_match_station2_and_seal_2025() -> None:
    cfg = load_config()
    isne_path = resolve_project_path("data/processed/isne_hourly_2021_2025.csv")
    if not isne_path.exists():
        pytest.skip(f"Processed dataset not included in lightweight public copy: {isne_path}")
    df = pd.read_csv(isne_path)
    splits = build_unified_grid_splits(df, cfg)

    assert len(splits.dev_train) == 723
    assert len(splits.dev_eval) == 333
    assert len(splits.final_test_2025) == 363
    assert splits.sub_train.target_dates[-1] <= "2023-06-29"
    assert splits.dev_eval.target_dates[0] == "2024-02-01"
    assert all(d.startswith("2025-") for d in splits.final_test_2025.target_dates)


def test_hourly_prediction_saving_and_peak_diagnostics(tmp_path: Path) -> None:
    df = _make_synthetic_hourly(n_days=35, seed=11)
    sched = build_day_ahead_dispatch_schedule(
        df, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )
    ev_s = slice_schedule_by_date(sched, "2024-01-25", "2024-02-02")
    y_true = df["load_mw"].to_numpy(dtype=float)[ev_s.target_indices_2d]
    # Deliberately under-forecast by 300 MW everywhere
    y_pred = np.where(np.isfinite(y_true), y_true - 300.0, 12000.0)

    metrics = evaluate_peak_and_overall(y_true, y_pred, peak_quantile=0.80)
    assert np.isclose(metrics["mae"], 300.0)
    assert np.isclose(metrics["peak20_mae_mw"], 300.0)
    assert np.isclose(metrics["peak20_under_mean_mw"], 300.0)
    assert np.isclose(metrics["peak20_over_mean_mw"], 0.0)
    assert np.isclose(metrics["peak20_under_rate_pct"], 100.0)
    assert np.isclose(metrics["peak5_under_mean_mw"], 300.0)
    assert np.isclose(metrics["peak1_under_mean_mw"], 300.0)

    # Check exact denominator alignment in paired_peak_conditional_test
    y_pred_ref = np.where(np.isfinite(y_true), y_true - 100.0, 12000.0)
    m_ref = evaluate_peak_and_overall(y_true, y_pred_ref, peak_quantile=0.80)
    pt = paired_peak_conditional_test(y_true, y_pred, y_pred_ref, peak_quantile=0.80, loss_type="under", n_boot=200)
    assert np.isclose(
        pt["delta_peak_hour_mean_mw"],
        metrics["peak20_under_mean_mw"] - m_ref["peak20_under_mean_mw"],
        atol=1e-10,
    )

    frame = build_hourly_prediction_frame(
        df, ev_s, y_pred, grid="ISNE", model_id="TestModel", info_tier="TierC"
    )
    saved = save_hourly_predictions(frame, tmp_path, "test_hourly.csv")
    assert saved.exists()
    reloaded = pd.read_csv(saved)
    assert len(reloaded) == len(ev_s) * 24
    worst = summarize_worst_days(reloaded, top_k=3)
    assert len(worst) == 3


def test_sarimax_gbdt_and_lstm_publication_delay_canary() -> None:
    """Mutating ALL rows > load_avail_idx on test day D-1 & D MUST leave SARIMAX, GBDT, and LSTM predictions identical."""
    df_a = _make_synthetic_hourly(n_days=45, seed=21)
    # Remove injected NaNs in synthetic tail so all 24 test hours are clean
    df_a["load_mw"] = df_a["load_mw"].ffill()

    sched = build_day_ahead_dispatch_schedule(
        df_a, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )
    tr_s = slice_schedule_by_date(sched, "2024-01-17", "2024-02-08")
    te_s = slice_schedule_by_date(sched, "2024-02-12", "2024-02-12")  # Single target day

    avail_te = int(te_s.load_avail_indices[0])
    df_b = df_a.copy()
    # Corrupt ALL load observations strictly after 07:00 on D-1 (including 08:00..23:00 on D-1 AND all of D!)
    df_b.loc[avail_te + 1 :, "load_mw"] = 9.99e8
    # Corrupt ALL ERA5 weather within the 5-day (120h) release lag window!
    disp_te = int(te_s.dispatch_indices[0])
    df_b.loc[disp_te - 119 :, ["temperature_c", "relative_humidity_pct", "radiation_total"]] = -999.0

    common_kw = dict(
        include_calendar=True,
        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
        aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
        weather_feature_spec=WeatherFeatureSpec.QUADRATIC,
    )

    # 1. SARIMAX canary
    sar = HourwiseSARIMAXForecaster(
        sarimax_spec={"order": (1, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"},
        maxiter=15,
        **common_kw,
    ).fit(df_a, tr_s)
    p_sar_a, _ = sar.predict_schedule(df_a, te_s)
    p_sar_b, _ = sar.predict_schedule(df_b, te_s)
    np.testing.assert_allclose(p_sar_a, p_sar_b, rtol=0, atol=1e-9)

    # 2. HistGradientBoosting canary
    gb = DirectHistGBForecaster(
        gbdt_params={"loss": "absolute_error", "max_leaf_nodes": 15, "max_iter": 30},
        **common_kw,
    ).fit(df_a, tr_s)
    p_gb_a, _ = gb.predict_schedule(df_a, te_s)
    p_gb_b, _ = gb.predict_schedule(df_b, te_s)
    np.testing.assert_array_equal(p_gb_a, p_gb_b)

    # 3. PyTorch LSTM canary (including refit_full_train=True parity check!)
    pytest.importorskip("torch", reason="LSTM causality canary requires PyTorch (SARIMAX and HistGB canaries above already passed).")
    from src.models.lstm_forecaster import DayAheadLSTMForecaster

    lstm = DayAheadLSTMForecaster(
        lstm_params={"hidden_size": 24, "num_layers": 1, "dropout": 0.0, "lr": 3e-3, "weight_decay": 1e-4, "loss": "l1", "batch_size": 16},
        max_epochs=6,
        refit_full_train=True,
        seed=42,
        **common_kw,
    ).fit(df_a, tr_s)
    assert lstm.n_param_train_days_ == len(tr_s)
    p_ls_a, _ = lstm.predict_schedule(df_a, te_s)
    p_ls_b, _ = lstm.predict_schedule(df_b, te_s)
    np.testing.assert_array_equal(p_ls_a, p_ls_b)

    # 4. Formal DirectDifferencedRidgeForecaster canary
    dr = DirectDifferencedRidgeForecaster(
        alpha=10.0,
        include_calendar=True,
        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
        weather_feature_spec=WeatherFeatureSpec.QUADRATIC,
    ).fit(df_a, tr_s)
    p_dr_a, _ = dr.predict_schedule(df_a, te_s)
    p_dr_b, _ = dr.predict_schedule(df_b, te_s)
    np.testing.assert_array_equal(p_dr_a, p_dr_b)

    # 5. SARIMAX strict_schedule_mask & FGLS outer/inner convergence audit canary
    sar_mask = HourwiseSARIMAXForecaster(
        sarimax_spec={"order": (1, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"},
        maxiter=15,
        estimator_mode="mle",
        strict_schedule_mask=True,
        **common_kw,
    ).fit(df_a, tr_s)
    assert sar_mask.n_observed_train_days_ == len(tr_s)
    assert len(sar_mask.convergence_audit_) == 24
    assert sar_mask.convergence_summary_["estimator_used"] == "mle"
    assert "n_outer_converged" in sar_mask.convergence_summary_
    assert "n_inner_final_converged" in sar_mask.convergence_summary_
    p_sm_a, _ = sar_mask.predict_schedule(df_a, te_s)
    p_sm_b, _ = sar_mask.predict_schedule(df_b, te_s)
    np.testing.assert_allclose(p_sm_a, p_sm_b, rtol=0, atol=1e-9)

    sar_fgls = HourwiseSARIMAXForecaster(
        sarimax_spec={"order": (1, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"},
        maxiter=20,
        gls_max_iter=10,
        estimator_mode="fgls",
        **common_kw,
    ).fit(df_a, tr_s)
    assert sar_fgls.convergence_summary_["gls_max_iter"] == 10
    assert all("outer_converged" in a and "inner_final_converged" in a for a in sar_fgls.convergence_audit_)


def test_causal_error_correction_publication_delay_canary() -> None:
    """Mutating realized y_true strictly after D-1 07:00 MUST NOT change day D error correction."""
    df = _make_synthetic_hourly(n_days=55, seed=31)
    df["load_mw"] = df["load_mw"].ffill()
    sched = build_day_ahead_dispatch_schedule(
        df, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )
    ev_s = slice_schedule_by_date(sched, "2024-01-17", "2024-02-24")
    y_true = df["load_mw"].to_numpy(dtype=float)[ev_s.target_indices_2d]
    # Systematic -500 MW under-forecast on every hour
    y_pred = y_true - 500.0
    frame_a = build_hourly_prediction_frame(
        df, ev_s, y_pred, grid="ERCO", model_id="TestBias", info_tier="TierC"
    )
    target_day = ev_s.target_dates[-1]
    disp_target = pd.to_datetime(frame_a.loc[frame_a["local_date"] == target_day, "dispatch_utc"].iloc[0], utc=True)
    avail_cut = disp_target - pd.Timedelta(hours=3)

    frame_b = frame_a.copy()
    t_utc = pd.to_datetime(frame_b["target_utc"], utc=True)
    # Corrupt ALL realized loads strictly after D-1 07:00 (including D-1 08:00..23:00 and all of D!)
    frame_b.loc[t_utc > avail_cut, "y_true_mw"] = 9.99e7

    for rule in (
        "latest_avail_same_hour",
        "median_14d_complete",
        "median_28d_complete",
        "temp_weighted_28d_complete",
        "expanding_all_complete",
        "static_feb_1_28",
        "median_14d_avail",
    ):
        ca = apply_causal_error_correction(
            frame_a, rule=rule, load_pub_buffer_hours=2,
            static_cal_start="2024-01-17", static_cal_end="2024-02-13", min_complete_days=14,
        )
        cb = apply_causal_error_correction(
            frame_b, rule=rule, load_pub_buffer_hours=2,
            static_cal_start="2024-01-17", static_cal_end="2024-02-13", min_complete_days=14,
        )
        sub_a = ca[ca["local_date"] == target_day]["correction_mw"].to_numpy()
        sub_b = cb[cb["local_date"] == target_day]["correction_mw"].to_numpy()
        np.testing.assert_array_equal(sub_a, sub_b)
        assert np.allclose(sub_a, 500.0)


def test_complete_day_missing_data_and_cold_start_rules() -> None:
    """Verify 0, 1, 27, 28 complete-day transition boundaries and partial/48h outage exclusions uniformly across all 24h."""
    df = _make_synthetic_hourly(n_days=65, seed=37)
    df["load_mw"] = df["load_mw"].ffill()
    sched = build_day_ahead_dispatch_schedule(
        df, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )
    ev_s = slice_schedule_by_date(sched, "2024-01-17", "2024-03-04")
    n_days = len(ev_s)
    assert n_days >= 36

    y_true = df["load_mw"].to_numpy(dtype=float)[ev_s.target_indices_2d].copy()
    # Set early days [0..4] residual = +100 MW, later days [5..] residual = +400 MW
    resid_by_day = np.where(np.arange(n_days)[:, None] < 5, 100.0, 400.0)
    y_pred = y_true - resid_by_day

    frame = build_hourly_prediction_frame(
        df, ev_s, y_pred, grid="ERCO", model_id="TestMissing", info_tier="TierC"
    )
    # Inject partial outage (3 missing afternoon hours ONLY) on day index 20,
    # and a full 48h outage (analogous to ERCO 2025-12-04..05) on day indices 21 and 22!
    d_partial = ev_s.target_dates[20]
    d_out1, d_out2 = ev_s.target_dates[21], ev_s.target_dates[22]
    frame.loc[(frame["local_date"] == d_partial) & (frame["local_hour"].isin([14, 15, 16])), "y_true_mw"] = np.nan
    frame.loc[frame["local_date"].isin([d_out1, d_out2]), "y_true_mw"] = np.nan

    corr_cs = apply_causal_error_correction(
        frame, rule="median_28d_complete", load_pub_buffer_hours=2, cold_start_fill_zero=True
    )

    # Boundary k = 0 (day indices 0 and 1 have 0 complete days <= D-2): MUST be 0.0 and is_cold_start_uncorrected == 1
    for idx0 in (0, 1):
        d0 = corr_cs[corr_cs["local_date"] == ev_s.target_dates[idx0]]
        assert np.all(d0["is_cold_start_uncorrected"].to_numpy() == 1)
        assert np.all(d0["is_warmup_partial_window"].to_numpy() == 0)
        assert np.all(d0["n_hist_errors_used"].to_numpy() == 0)
        assert np.all(d0["correction_mw"].to_numpy() == 0.0)

    # Boundary k = 1 (day index 2 has exactly 1 complete day: day index 0 with residual +100 MW)
    d_k1 = corr_cs[corr_cs["local_date"] == ev_s.target_dates[2]]
    assert np.all(d_k1["is_cold_start_uncorrected"].to_numpy() == 0)
    assert np.all(d_k1["is_warmup_partial_window"].to_numpy() == 1)
    assert np.all(d_k1["n_hist_errors_used"].to_numpy() == 1)
    assert np.allclose(d_k1["correction_mw"].to_numpy(), 100.0)

    # Boundary k = 27 (with 3 incomplete days at indices 20, 21, 22, day index 31 has D-2 = index 29 ->
    # 30 calendar days minus 3 incomplete = exactly 27 complete days: 5 of +100 MW and 22 of +400 MW -> median = +400 MW!)
    d_k27 = corr_cs[corr_cs["local_date"] == ev_s.target_dates[31]]
    assert np.all(d_k27["is_cold_start_uncorrected"].to_numpy() == 0)
    assert np.all(d_k27["is_warmup_partial_window"].to_numpy() == 1)
    assert len(set(d_k27["n_hist_errors_used"].tolist())) == 1  # Uniform across all 24h (partial day excluded for AM too!)
    assert int(d_k27["n_hist_errors_used"].iloc[0]) == 27
    assert np.allclose(d_k27["correction_mw"].to_numpy(), 400.0)

    # Boundary k = 28 (day index 32 has D-2 = index 30 -> 31 minus 3 incomplete = exactly 28 complete days -> steady state!)
    d_k28 = corr_cs[corr_cs["local_date"] == ev_s.target_dates[32]]
    assert np.all(d_k28["is_cold_start_uncorrected"].to_numpy() == 0)
    assert np.all(d_k28["is_warmup_partial_window"].to_numpy() == 0)
    assert np.all(d_k28["n_hist_errors_used"].to_numpy() == 28)
    assert np.allclose(d_k28["correction_mw"].to_numpy(), 400.0)

    # Verify mean_28d_complete differs numerically from median_28d_complete at k = 27:
    # (5 * 100 + 22 * 400) / 27 = 9300 / 27 = 344.44 MW!
    corr_mean = apply_causal_error_correction(
        frame, rule="mean_28d_complete", load_pub_buffer_hours=2, cold_start_fill_zero=True
    )
    dm_k27 = corr_mean[corr_mean["local_date"] == ev_s.target_dates[31]]
    assert np.all(dm_k27["n_hist_errors_used"].to_numpy() == 27)
    assert np.allclose(dm_k27["correction_mw"].to_numpy(), round(9300.0 / 27.0, 2))

    # Verify S2 temp_weighted_28d_complete obeys exact 0 / 1 / 27 / 28 cold-start boundaries and exclude_history_dates
    corr_s2 = apply_causal_error_correction(
        frame, rule="temp_weighted_28d_complete", load_pub_buffer_hours=2,
        cold_start_fill_zero=True, temp_weight_tau_c=4.0,
    )
    assert np.all(corr_s2[corr_s2["local_date"] == ev_s.target_dates[0]]["is_cold_start_uncorrected"].to_numpy() == 1)
    assert np.all(corr_s2[corr_s2["local_date"] == ev_s.target_dates[2]]["n_hist_errors_used"].to_numpy() == 1)
    assert np.all(corr_s2[corr_s2["local_date"] == ev_s.target_dates[31]]["n_hist_errors_used"].to_numpy() == 27)
    assert np.all(corr_s2[corr_s2["local_date"] == ev_s.target_dates[32]]["n_hist_errors_used"].to_numpy() == 28)

    # Verify exclude_history_dates removes specified dates from reference pool without dropping them from evaluated output
    d_excl = ev_s.target_dates[10]
    corr_ex = apply_causal_error_correction(
        frame, rule="median_28d_complete", load_pub_buffer_hours=2,
        cold_start_fill_zero=True, exclude_history_dates={d_excl},
    )
    assert len(corr_ex) == len(frame)
    # Day index 32 now has 27 complete days instead of 28 because day index 10 was isolated from history pool
    assert np.all(corr_ex[corr_ex["local_date"] == ev_s.target_dates[32]]["n_hist_errors_used"].to_numpy() == 27)
    assert np.all(corr_ex[corr_ex["local_date"] == ev_s.target_dates[33]]["n_hist_errors_used"].to_numpy() == 28)


def test_similar_day_forecaster_causality_and_holiday_fallback() -> None:
    """Perturbing loads strictly after D-1 07:00 MUST NOT change Similar-Day prediction for day D; holiday fallback works cleanly."""
    from src.models.similar_day import CausalSimilarDayForecaster

    df_a = _make_synthetic_hourly(n_days=65, seed=41)
    df_a["load_mw"] = df_a["load_mw"].ffill()
    # Mark exactly 2 historical holidays + 1 target holiday to exercise Tier 3 (HOLIDAY + SUNDAY) fallback (<5 holidays)
    df_a.loc[df_a["local_date"].isin(["2024-01-20", "2024-02-05", "2024-03-03"]), "is_holiday"] = 1
    sched = build_day_ahead_dispatch_schedule(
        df_a, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )
    tr_s = slice_schedule_by_date(sched, "2024-01-17", "2024-02-20")
    ev_s = slice_schedule_by_date(sched, "2024-02-22", "2024-03-03")
    full_s = slice_schedule_by_date(sched, "2024-01-17", "2024-03-03")

    target_day = ev_s.target_dates[-1]  # 2024-03-03 (HOLIDAY)
    disp_idx = int(ev_s.dispatch_indices[-1])
    avail_idx = int(ev_s.load_avail_indices[-1])

    df_b = df_a.copy()
    # Corrupt ALL loads strictly after avail_idx (D-1 07:00 local)
    df_b.loc[avail_idx + 1 :, "load_mw"] = 9.99e8
    assert disp_idx > avail_idx

    model_a = CausalSimilarDayForecaster(k_neighbors=5, use_expanding_library=True).fit(df_a, tr_s)
    preds_a, _ = model_a.predict_schedule(df_a, ev_s, full_causal_schedule=full_s)

    model_b = CausalSimilarDayForecaster(k_neighbors=5, use_expanding_library=True).fit(df_b, tr_s)
    preds_b, _ = model_b.predict_schedule(df_b, ev_s, full_causal_schedule=full_s)

    np.testing.assert_allclose(preds_a[-1], preds_b[-1], rtol=0, atol=1e-12)
    diag_last = model_a.last_diagnostics_[-1]
    assert diag_last["local_date"] == target_day
    assert diag_last["day_type"] == "HOLIDAY"
    assert diag_last["fallback_tier"] == 3  # Fewer than 5 historical holidays -> fell back to HOLIDAY + SUNDAY
    assert diag_last["k_used"] == 5
