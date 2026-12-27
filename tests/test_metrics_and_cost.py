"""Unit tests for metrics (incl. MASE), exact Conformal order stats, Newsvendor, DM & Bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.decision_impact import (
    BalancingCostParams,
    calibrate_conformal_radius,
    calibrate_newsvendor_shift,
    evaluate_decision_impact,
    evaluate_prediction_interval,
    run_asymmetry_sensitivity,
)
from src.evaluation.metrics import (
    aggregate_seed_metrics,
    compute_insample_seasonal_naive_mae,
    evaluate_forecast,
    theils_u2,
)
from src.evaluation.statistical_tests import (
    diebold_mariano_test,
    holm_bonferroni_adjust,
    paired_block_bootstrap_ci,
)


def test_replay_saved_primary_results() -> None:
    """Recompute the eight frozen comparisons from saved hourly pairs, without training."""
    import pandas as pd

    from src.config import load_config, resolve_project_path
    from src.evaluation.hourly_diagnostics import (
        compute_daily_mae_series, paired_peak_conditional_test, pivot_hourly_frame_2d,
    )
    from src.experiments.v4_static_spec import load_frozen_station4_spec_static

    spec = load_frozen_station4_spec_static()

    root = resolve_project_path("results/station4/final_2025")
    saved = pd.read_csv(root / "station4_primary_p1_p8_holm.csv", float_precision="round_trip")
    family = spec["primary_confirmatory_family_p1_p8"]
    assert saved["id"].tolist() == [item["id"] for item in family] == [f"P{i}" for i in range(1, 9)]
    cfg = load_config()
    stats = cfg["statistics"]
    boot = dict(block_size=stats["bootstrap_block_days"], n_boot=stats["bootstrap_n_resamples"], seed=42)
    p_values = []
    for item, row in zip(family, saved.to_dict("records")):
        assert all(row[k] == v for k, v in item.items()), item["id"]
        window = spec["windows"][item["window"]]
        frames = []
        for side in ("cand", "ref"):
            name = "__".join([item["grid"], item[f"{side}_model"], item[f"{side}_rule"]]).lower()
            frame = pd.read_csv(root / "hourly_predictions" / f"{name}.csv")
            frame = frame[frame.local_date.between(window["start"], window["end"])]
            frame = frame.sort_values(["local_date", "local_hour"]).reset_index(drop=True)
            assert frame.target_utc.is_unique and not frame.duplicated(["local_date", "local_hour"]).any()
            frames.append(frame)
        keys = ["local_date", "local_hour", "target_utc", "y_true_mw"]
        pd.testing.assert_frame_equal(frames[0][keys], frames[1][keys], check_exact=True)
        dates = frames[0].local_date.unique().tolist()
        (y, cand), (_, ref) = [pivot_hourly_frame_2d(f, dates) for f in frames]
        if item["test_method"] == "two_sided_peak_ratio_block_bootstrap":
            peak = paired_peak_conditional_test(
                y, cand, ref, peak_quantile=cfg["tasks"]["hourly"]["peak_load_quantile"],
                loss_type="under", **boot,
            )
            delta, p, n = peak["delta_peak_hour_mean_mw"], peak["boot_p"], peak["n_peak_hours"]
            low, high = peak["boot_ci95_low_mw"], peak["boot_ci95_high_mw"]
        else:
            assert item["test_method"] == "two_sided_hln_dm"
            a, b = (compute_daily_mae_series(y, pred) for pred in (cand, ref))
            dm = diebold_mariano_test(a, b, horizon_lag=1, hac_max_lag=6)
            ci = paired_block_bootstrap_ci(a, b, **boot)
            delta, p, n = dm["mean_diff"], dm["p_value"], dm["n_obs"]
            low, high = ci["ci_low"], ci["ci_high"]
        assert n == row["n_eval_units"]
        assert [round(x, 2) for x in (delta, low, high)] == [
            row["delta_cand_minus_ref_mw"], row["ci95_low_mw"], row["ci95_high_mw"]
        ], item["id"]
        p_values.append(p)
    holm = holm_bonferroni_adjust(np.asarray(p_values), alpha=stats["alpha"])
    np.testing.assert_allclose(p_values, saved.p_raw_exact, rtol=1e-8, atol=1e-13)
    np.testing.assert_allclose(holm["p_holm"], saved.p_holm_exact, rtol=1e-8, atol=1e-13)
    np.testing.assert_array_equal(holm["reject_h0"], saved.reject_h0_holm_005)


def test_v4_frozen_manifest_static_without_pytorch() -> None:
    """Verify all 8 V4 SHA-256 digests and 10 hyperparameter checks statically without PyTorch."""
    from src.experiments.v4_static_spec import verify_v4_frozen_manifest_static

    res = verify_v4_frozen_manifest_static()
    assert res["all_ok"] is True, f"V4 static check failed: {res}"
    assert res["digests_passed"] == 8
    assert res["params_passed"] == 10


def test_metrics_mase_peak_underforecast_and_missing_target_exclusion() -> None:
    y_train = np.array([100.0, 120.0, 110.0, 130.0, 105.0, 125.0, 115.0, 135.0])
    insample_mae = compute_insample_seasonal_naive_mae(y_train, seasonal_period=2)
    assert insample_mae > 0.0

    y_true = np.array([100.0, 200.0, np.nan, 400.0, 500.0])
    y_naive = np.array([110.0, 190.0, 300.0, 390.0, 510.0])
    y_model = np.array([105.0, 195.0, 305.0, 395.0, 495.0])

    res = evaluate_forecast(y_true, y_model, y_naive=y_naive, insample_naive_mae=insample_mae)
    assert res["n_evaluated"] == 4.0
    assert res["missing_target_rate"] == pytest.approx(0.20)
    assert res["mae"] == pytest.approx(5.0)
    assert res["theils_u2"] == pytest.approx(0.5)
    assert res["mase"] == pytest.approx(5.0 / insample_mae)
    assert res["peak_underforecast_mae"] == pytest.approx(5.0)
    assert res["skill_vs_naive_mae_pct"] == pytest.approx(50.0)


def test_multi_seed_aggregation() -> None:
    runs = [{"mae": 80.0}, {"mae": 84.0}, {"mae": 88.0}]
    agg = aggregate_seed_metrics(runs)
    assert agg["n_seeds"] == 3
    assert agg["mae_mean"] == pytest.approx(84.0)
    assert agg["mae_std"] == pytest.approx(4.0)


def test_exact_finite_sample_conformal_order_statistic_82_of_90() -> None:
    """Verify exact finite-sample split conformal quantile: n=90, alpha=0.10 -> 82nd order stat."""
    y_cal_true = np.arange(1.0, 91.0)
    y_cal_pred = np.zeros(90)
    rad = calibrate_conformal_radius(y_cal_true, y_cal_pred, alpha=0.10, per_horizon=False)
    # ceil((90 + 1) * 0.90) = ceil(81.9) = 82 -> exact value 82.0 (NOT 83.0!)
    assert rad == pytest.approx(82.0)


def test_per_horizon_conformal_and_newsvendor_distinguish_marginal_vs_joint_coverage() -> None:
    rng = np.random.default_rng(123)
    n_cal, n_test, H = 150, 150, 24
    # Heteroscedastic error std growing from 100 MW at h=1 to 600 MW at h=24
    sigmas = np.linspace(100.0, 600.0, H)
    y_cal_true = np.full((n_cal, H), 15000.0)
    y_cal_pred = y_cal_true + rng.normal(0.0, sigmas[None, :], size=(n_cal, H))

    y_test_true = np.full((n_test, H), 15000.0)
    y_test_pred = y_test_true + rng.normal(0.0, sigmas[None, :], size=(n_test, H))

    radii = calibrate_conformal_radius(y_cal_true, y_cal_pred, alpha=0.10, per_horizon=True)
    assert radii.shape == (H,)
    assert radii[-1] > 3.0 * radii[0]  # Per-horizon radii track heteroscedasticity!

    iv = evaluate_prediction_interval(y_test_true, y_test_pred, radius=radii, alpha=0.10)
    assert 85.0 <= iv["empirical_marginal_coverage_pct"] <= 95.0
    # Joint 24h path coverage for independent steps is strictly much lower than marginal 90%
    assert iv["joint_path_coverage_pct"] < iv["empirical_marginal_coverage_pct"]

    # Per-horizon Newsvendor shift reduces asymmetric cost
    params = BalancingCostParams(under_forecast_cost_per_mwh=90.0, over_forecast_cost_per_mwh=45.0)
    shifts = calibrate_newsvendor_shift(y_cal_true, y_cal_pred, params=params, per_horizon=True)
    assert shifts.shape == (H,)
    assert shifts[-1] > shifts[0]
    raw_cost = evaluate_decision_impact(y_test_true, y_test_pred, params=params)["total_cost_usd"]
    cal_cost = evaluate_decision_impact(y_test_true, y_test_pred + shifts[None, :], params=params)["total_cost_usd"]
    assert cal_cost < raw_cost


def test_hln_diebold_mariano_and_paired_block_bootstrap() -> None:
    rng = np.random.default_rng(7)
    T = 200
    base_loss = 500.0 + rng.normal(0.0, 40.0, T)
    # Significantly better model (lower by 60 MW on average)
    better_loss = base_loss - 60.0 + rng.normal(0.0, 20.0, T)
    # Exact zero-mean differential (symmetric noise centered at 0)
    noise = rng.normal(0.0, 20.0, T)
    tied_loss = base_loss + (noise - noise.mean())

    dm_sig = diebold_mariano_test(better_loss, base_loss, horizon_lag=1, hac_max_lag=6)
    assert dm_sig["mean_diff"] < -40.0
    assert dm_sig["p_value"] < 0.001

    bb_sig = paired_block_bootstrap_ci(better_loss, base_loss, block_size=7, n_boot=1000, seed=42)
    assert bb_sig["ci_high"] < 0.0
    assert bb_sig["p_boot"] < 0.01

    dm_tie = diebold_mariano_test(tied_loss, base_loss, horizon_lag=1, hac_max_lag=6)
    assert dm_tie["mean_diff"] == pytest.approx(0.0, abs=1e-10)
    assert dm_tie["p_value"] == pytest.approx(1.0, abs=1e-6)


def test_asymmetry_sensitivity_monotonic_for_under_forecasts() -> None:
    y_true = np.array([18000.0, 19000.0, 17500.0])
    y_pred = np.array([17200.0, 18100.0, 17600.0])
    sweep = run_asymmetry_sensitivity(y_true, y_pred, step_hours=1.0, ratios=(1.0, 1.5, 2.0, 3.0))
    costs = [r["total_cost_usd"] for r in sweep]
    assert costs == sorted(costs)
    assert costs[-1] > costs[0]


def test_holm_bonferroni_unrounded_stepdown_on_synthetic_data() -> None:
    """Verify exact Holm-Bonferroni step-down monotonicity, unrounded tie-breaking, and rejection rules."""
    # Exact textbook check: m = 8 primary hypotheses
    # Sorted raw p: [0.0001, 0.004, 0.011, 0.0124, 0.0126, 0.04, 0.20, 0.80]
    # Multipliers:  [     8,     7,     6,      5,      4,    3,    2,    1]
    # Scaled:       [0.0008, 0.028, 0.066,  0.062, 0.0504, 0.12, 0.40, 0.80]
    # Step-down cummax -> [0.0008, 0.028, 0.066, 0.066, 0.066, 0.12, 0.40, 0.80]
    # Notice: even though 0.0126 * 4 = 0.0504 and 0.0124 * 5 = 0.062 < 0.066, step-down cummax enforces 0.066!
    p_raw = np.array([0.04, 0.0001, 0.80, 0.0126, 0.004, 0.20, 0.011, 0.0124], dtype=np.float64)
    res = holm_bonferroni_adjust(p_raw, alpha=0.05)

    expected_adj = np.array([0.12, 0.0008, 0.80, 0.066, 0.028, 0.40, 0.066, 0.066], dtype=np.float64)
    np.testing.assert_allclose(res["p_holm"], expected_adj, rtol=0, atol=1e-12)
    expected_rej = np.array([False, True, False, False, True, False, False, False])
    np.testing.assert_array_equal(res["reject_h0"], expected_rej)

    # Verify unrounded precision matters at boundary: 0.006249 * 8 = 0.049992 <= 0.05 (reject),
    # whereas premature rounding to 4 decimals (0.0062 vs 0.0063) could flip decisions!
    p_edge = np.array([0.006249, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    res_edge = holm_bonferroni_adjust(p_edge, alpha=0.05)
    assert bool(res_edge["reject_h0"][0]) is True
    assert res_edge["p_holm"][0] == pytest.approx(0.049992, abs=1e-12)


def _make_synthetic_calibration_hourly(n_days: int = 75) -> tuple[object, object, object]:
    """Build synthetic multi-day hourly frames with distinct median_28d and S2 predictions."""
    import pandas as pd
    from src.evaluation.hourly_diagnostics import apply_causal_error_correction

    rng = np.random.default_rng(2024)
    rows = []
    start_day = pd.Timestamp("2024-02-01")
    for d_i in range(n_days):
        day = start_day + pd.Timedelta(days=d_i)
        d_str = day.strftime("%Y-%m-%d")
        # Vary daily mean temperature strongly so S2 weights differ sharply from uniform median_28d
        base_temp = 10.0 + 18.0 * np.sin(2.0 * np.pi * d_i / 14.0)
        # Temperature-dependent residual bias so S2 != median_28d
        bias_d = 400.0 + 80.0 * (base_temp - 10.0)
        disp_utc = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=16)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for h in range(24):
            t_utc = (day + pd.Timedelta(hours=6 + h)).strftime("%Y-%m-%dT%H:%M:%SZ")
            t_h = base_temp + 3.0 * np.sin(2.0 * np.pi * h / 24.0)
            y_true = 45000.0 + 4000.0 * np.sin(2.0 * np.pi * h / 24.0) + rng.normal(0.0, 200.0)
            y_pred = y_true - bias_d + rng.normal(0.0, 120.0)
            rows.append(
                {
                    "dispatch_utc": disp_utc,
                    "target_utc": t_utc,
                    "local_date": d_str,
                    "local_hour": h,
                    "gfs_forecast_temp_c": round(float(t_h), 2),
                    "y_true_mw": round(float(y_true), 2),
                    "y_pred_mw": round(float(y_pred), 2),
                }
            )
    fr_none = pd.DataFrame(rows)
    fr_med = apply_causal_error_correction(fr_none, rule="median_28d_complete", load_pub_buffer_hours=2)
    fr_s2 = apply_causal_error_correction(
        fr_none, rule="temp_weighted_28d_complete", load_pub_buffer_hours=2, temp_weight_tau_c=4.0
    )
    return fr_none, fr_med, fr_s2


def test_assert_matched_calibration_residuals_catches_swap_duplication_and_corrupt_hour_grid() -> None:
    """Negative tests for hardened assert_matched_calibration_residuals."""
    import pandas as pd
    from src.evaluation.hourly_diagnostics import assert_matched_calibration_residuals

    fr_none, fr_med, fr_s2 = _make_synthetic_calibration_hourly(n_days=75)
    cal_start, cal_end, exp_days = "2024-03-03", "2024-04-11", 40

    # 1. Positive control: valid matched frames pass
    matched = assert_matched_calibration_residuals(
        {"none": fr_none, "median_28d_complete": fr_med, "temp_weighted_28d_complete": fr_s2},
        cal_start=cal_start,
        cal_end=cal_end,
        expected_complete_days=exp_days,
    )
    assert set(matched.keys()) == {"none", "median_28d_complete", "temp_weighted_28d_complete"}
    assert matched["median_28d_complete"][0].shape == (exp_days, 24)

    # 2. Negative test A: swapped median_28d_complete <-> temp_weighted_28d_complete
    with pytest.raises(AssertionError, match="provenance mismatch"):
        assert_matched_calibration_residuals(
            {"none": fr_none, "median_28d_complete": fr_s2, "temp_weighted_28d_complete": fr_med},
            cal_start=cal_start,
            cal_end=cal_end,
            expected_complete_days=exp_days,
        )

    # 3. Negative test B: swapped median_28d <-> S2 even WITH FORGED metadata labels (caught by recomputation!)
    forged_med = fr_s2.copy()
    forged_med["correction_rule_applied"] = "median_28d_complete"
    forged_s2 = fr_med.copy()
    forged_s2["correction_rule_applied"] = "temp_weighted_28d_complete"
    forged_s2["temp_weight_tau_c"] = 4.0
    with pytest.raises(AssertionError, match="Mathematical rule provenance mismatch"):
        assert_matched_calibration_residuals(
            {"none": fr_none, "median_28d_complete": forged_med, "temp_weighted_28d_complete": forged_s2},
            cal_start=cal_start,
            cal_end=cal_end,
            expected_complete_days=exp_days,
        )

    # 4. Negative test C: duplicate predictions across two non-'none' rules (median_28d == S2)
    dup_s2 = fr_med.copy()
    dup_s2["correction_rule_applied"] = "temp_weighted_28d_complete"
    dup_s2["temp_weight_tau_c"] = 4.0
    with pytest.raises(AssertionError, match="Duplicate calibration predictions"):
        assert_matched_calibration_residuals(
            {"none": fr_none, "median_28d_complete": fr_med, "temp_weighted_28d_complete": dup_s2},
            cal_start=cal_start,
            cal_end=cal_end,
            expected_complete_days=exp_days,
        )

    # 5. Negative test D: simultaneous duplicate hour + missing hour in ALL rules keeping row count constant!
    def _corrupt_dup_and_missing_hour(df_in: pd.DataFrame) -> pd.DataFrame:
        d = df_in.copy()
        drop_idx = d[(d["local_date"] == "2024-03-10") & (d["local_hour"] == 6)].index
        dup_row = d[(d["local_date"] == "2024-03-10") & (d["local_hour"] == 5)].copy()
        return pd.concat([d.drop(index=drop_idx), dup_row], ignore_index=True)

    with pytest.raises(AssertionError, match="Duplicate \\(local_date, local_hour\\)"):
        assert_matched_calibration_residuals(
            {
                "none": _corrupt_dup_and_missing_hour(fr_none),
                "median_28d_complete": _corrupt_dup_and_missing_hour(fr_med),
                "temp_weighted_28d_complete": _corrupt_dup_and_missing_hour(fr_s2),
            },
            cal_start=cal_start,
            cal_end=cal_end,
            expected_complete_days=exp_days,
        )

    # 6. Negative test E: missing provenance column when require_rule_provenance=True
    no_prov = fr_med.drop(columns=["correction_rule_applied"])
    with pytest.raises(AssertionError, match="Missing 'correction_rule_applied'"):
        assert_matched_calibration_residuals(
            {"none": fr_none, "median_28d_complete": no_prov},
            cal_start=cal_start,
            cal_end=cal_end,
            expected_complete_days=exp_days,
            require_rule_provenance=True,
        )


def _install_isolated_pre_unlock_results_env(tmp_path, monkeypatch):
    """Redirect Station 4's `results/` audit root to an isolated pre-unlock sandbox in `tmp_path`.

    Preserves real read-only references to V4-frozen config, events, code, Station 3 comparison CSV,
    and 2024 SARIMAX MLE calibration CSVs—without deleting or mutating formal 2025 results on disk!
    """
    import pandas as pd
    pytest.importorskip("torch", reason="Importing station4_final_2025 requires PyTorch; use verify_public_results.py for PyTorch-free V4 audit.")
    from src.config import resolve_project_path as real_resolve
    from src.experiments import station4_final_2025 as s4

    sandbox_results = tmp_path / "results_sandbox"
    (sandbox_results / "station3").mkdir(parents=True, exist_ok=True)
    (sandbox_results / "station4" / "rehearsal_synthetic").mkdir(parents=True, exist_ok=True)

    # Seed date-bearing <=2024 real summary sample so disk-date scanner exercises real <=2024 CSV checks
    pd.DataFrame(
        {
            "local_date": ["2024-02-01", "2024-12-30", "2024-12-31"],
            "local_hour": [0, 12, 23],
            "y_true_mw": [12000.0, 13500.0, 14000.0],
        }
    ).to_csv(sandbox_results / "station3" / "sample_2024_check.csv", index=False)

    real_manifest_path = real_resolve("results/station4/frozen_manifest.json")
    sandbox_manifest_path = sandbox_results / "station4" / "frozen_manifest.json"
    if real_manifest_path.exists():
        sandbox_manifest_path.write_bytes(real_manifest_path.read_bytes())

    pinned_real_relpaths = {
        "results/station3/rq2_model_comparison_2024.csv",
        "results/station3/hourly_predictions/isne__tierc_gfs_nonlinear__sarimax_strictmask_mle_2024.csv",
        "results/station3/hourly_predictions/erco__tierc_gfs_nonlinear__sarimax_strictmask_mle_2024.csv",
    }

    def _sandboxed_resolve(rel: str | object):
        rel_norm = str(rel).replace("\\", "/")
        if rel_norm in pinned_real_relpaths:
            return real_resolve(rel_norm)
        if rel_norm == "results":
            return sandbox_results
        if rel_norm.startswith("results/"):
            return sandbox_results / rel_norm[len("results/") :]
        return real_resolve(rel_norm)

    monkeypatch.setattr(s4, "resolve_project_path", _sandboxed_resolve)
    return s4, sandbox_results, sandbox_manifest_path


def test_station4_authorization_lock_and_verifiable_seal_audit(tmp_path, monkeypatch) -> None:
    """Verify Station 4 unlock lock, P6 bootstrap spec, live V4 fingerprint parity, and isolated pre-unlock seal."""
    pytest.importorskip("torch", reason="Full Station 4 unlock-runner audit imports PyTorch; use test_v4_frozen_manifest_static_without_pytorch for PyTorch-free V4 checks.")
    from src.experiments import station4_final_2025 as s4_live

    # 1. Verify live workspace STILL preserves 8/8 V4 SHA-256 fingerprints & 10/10 Station 3 params
    live_audit = s4_live.verify_seal_and_freeze_integrity()
    assert live_audit["fingerprint_verification"]["all_fingerprints_match_baseline"] is True
    assert live_audit["parameter_freeze_verification"]["all_hyperparams_match_station3_disk_record"] is True
    assert live_audit["parameter_freeze_verification"]["n_checks_passed"] == 10

    # 2. Verify authorization lock & pre-unlock seal audit inside isolated pre-unlock sandbox
    s4, sandbox_results, _ = _install_isolated_pre_unlock_results_env(tmp_path, monkeypatch)

    with pytest.raises(PermissionError):
        s4.run_station4_final_2025()
    with pytest.raises(PermissionError):
        s4.run_station4_final_2025(authorize_unlock_2025=True, unlock_confirmation_token="WRONG_TOKEN")

    p6 = [x for x in s4.FROZEN_STATION4_SPEC["primary_confirmatory_family_p1_p8"] if x["id"] == "P6"][0]
    assert p6["test_method"] == "two_sided_peak_ratio_block_bootstrap"
    assert len(s4.FROZEN_STATION4_SPEC["primary_confirmatory_family_p1_p8"]) == 8

    audit = s4.verify_seal_and_freeze_integrity()
    assert audit["parameter_freeze_verification"]["all_hyperparams_match_station3_disk_record"] is True
    assert audit["parameter_freeze_verification"]["n_checks_passed"] == 10
    assert audit["seal_2025_disk_audit"]["seal_2025_intact"] is True
    assert audit["seal_2025_disk_audit"]["rows_ge_2025_in_real_csvs"] == 0
    assert audit["seal_2025_disk_audit"]["max_local_date_in_real_outputs"] <= "2024-12-31"
    assert audit["fingerprint_verification"]["all_fingerprints_match_baseline"] is True
    assert audit["ready_for_locked_unlock"] is True

    # 3. Verify that once any >=2025 output exists in results/, seal flips False & blocks re-unlock!
    import pandas as pd

    (sandbox_results / "station4" / "final_2025").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"local_date": ["2025-01-01"], "y_pred_mw": [12000.0]}).to_csv(
        sandbox_results / "station4" / "final_2025" / "dummy_2025.csv", index=False
    )
    post_audit = s4.verify_seal_and_freeze_integrity()
    assert post_audit["seal_2025_disk_audit"]["seal_2025_intact"] is False
    assert post_audit["ready_for_locked_unlock"] is False
    with pytest.raises(RuntimeError, match="2025 disk seal is NOT intact"):
        s4.run_station4_final_2025(
            authorize_unlock_2025=True,
            unlock_confirmation_token=s4.UNLOCK_TOKEN_REQUIRED,
        )


def test_single_missing_hour_does_not_trigger_sudden_outage_shock() -> None:
    """Negative test: missing load hours mark data_quality_missing_load ONLY, never sudden_outage_shock."""
    import pandas as pd
    pytest.importorskip("torch", reason="Importing _build_event_date_table from V4-frozen station4_final_2025 requires PyTorch.")
    from src.experiments.station4_final_2025 import _build_event_date_table
    from src.splits.rolling_origin import build_day_ahead_dispatch_schedule, slice_schedule_by_date

    utc_dt = pd.date_range("2024-12-01T00:00:00Z", "2025-02-15T12:00:00Z", freq="h", tz="UTC")
    local_dt = utc_dt.tz_convert("America/Chicago")
    n = len(utc_dt)
    rng = np.random.default_rng(77)
    df = pd.DataFrame(
        {
            "utc_timestamp": utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "load_mw": 48000.0 + rng.normal(0.0, 500.0, n),
            "fcst_temp_d2_c": 15.0 + rng.normal(0.0, 2.0, n),
            "local_date": local_dt.strftime("%Y-%m-%d"),
            "local_hour": local_dt.hour.to_numpy(dtype=int),
            "local_dayofweek": local_dt.dayofweek.to_numpy(dtype=int),
            "local_dayofyear": local_dt.dayofyear.to_numpy(dtype=int),
            "is_weekend": (local_dt.dayofweek >= 5).astype(int),
            "is_holiday": np.zeros(n, dtype=int),
        }
    )
    # Inject 1 single missing hour on 2025-01-10 AND 24 missing hours on 2025-01-15 (NO official outage event!)
    df.loc[(df["local_date"] == "2025-01-10") & (df["local_hour"] == 14), "load_mw"] = np.nan
    df.loc[df["local_date"] == "2025-01-15", "load_mw"] = np.nan

    sched = build_day_ahead_dispatch_schedule(df, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=240)
    tr_s = slice_schedule_by_date(sched, "2024-12-15", "2024-12-30")
    te_s = slice_schedule_by_date(sched, "2025-01-01", "2025-01-31")

    events_cfg = {
        "official_events": [
            {
                "event_id": "TEST_OFFICIAL_OUTAGE",
                "grid": "ERCO",
                "start_date": "2025-01-20",
                "end_date": "2025-01-20",
                "labels": ["sudden_supply_and_outage_shocks"],
            }
        ]
    }
    tbl = _build_event_date_table(df, tr_s, te_s, grid="ERCO", events_cfg=events_cfg)

    r_1h = tbl[tbl["local_date"] == "2025-01-10"].iloc[0]
    assert int(r_1h["data_quality_missing_load"]) == 1
    assert int(r_1h["n_missing_load_hours"]) == 1
    assert int(r_1h["sudden_outage_shock"]) == 0

    r_24h = tbl[tbl["local_date"] == "2025-01-15"].iloc[0]
    assert int(r_24h["data_quality_missing_load"]) == 1
    assert int(r_24h["n_missing_load_hours"]) == 24
    assert int(r_24h["sudden_outage_shock"]) == 0

    r_off = tbl[tbl["local_date"] == "2025-01-20"].iloc[0]
    assert int(r_off["data_quality_missing_load"]) == 0
    assert int(r_off["sudden_outage_shock"]) == 1


def test_station4_freeze_manifest_blocks_fingerprint_drift_and_silent_overwrite(tmp_path, monkeypatch) -> None:
    """Negative test in isolated sandbox: fingerprint drift blocks unlock even when Station 3 10-param check passes, and silent overwrite fails."""
    import copy

    s4, _, _ = _install_isolated_pre_unlock_results_env(tmp_path, monkeypatch)

    # 1. Mint a clean temporary baseline manifest inside isolated pre-unlock sandbox
    tmp_manifest = tmp_path / "frozen_manifest_test.json"
    s4.write_final_frozen_manifest(manifest_path=tmp_manifest, allow_overwrite=False)

    # 2. Attempting silent overwrite MUST raise FileExistsError
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        s4.write_final_frozen_manifest(manifest_path=tmp_manifest, allow_overwrite=False)

    # 3. Tamper an auxiliary parameter (s2_temp_weight_tau_c: 4.0 -> 5.0) NOT in the 10 Station 3 param checks!
    orig_spec = copy.deepcopy(s4.FROZEN_STATION4_SPEC)
    try:
        s4.FROZEN_STATION4_SPEC["s2_temp_weight_tau_c"] = 5.0
        audit_drifted = s4.verify_seal_and_freeze_integrity(manifest_path=tmp_manifest)
        # Station 3 10-param check STILL passes, yet fingerprint verification CATCHES drift & blocks unlock!
        assert audit_drifted["parameter_freeze_verification"]["all_hyperparams_match_station3_disk_record"] is True
        assert audit_drifted["fingerprint_verification"]["all_fingerprints_match_baseline"] is False
        assert "frozen_station4_spec_sha256" in audit_drifted["fingerprint_verification"]["hash_changes"]
        assert audit_drifted["ready_for_locked_unlock"] is False

        with pytest.raises(RuntimeError, match="Frozen SHA-256 fingerprint drift detected"):
            s4.run_station4_final_2025(
                authorize_unlock_2025=True,
                unlock_confirmation_token=s4.UNLOCK_TOKEN_REQUIRED,
                manifest_path=tmp_manifest,
            )
    finally:
        s4.FROZEN_STATION4_SPEC.clear()
        s4.FROZEN_STATION4_SPEC.update(orig_spec)


def test_sarimax_strict_schedule_mask_zero_weight_on_21day_gfs_gap() -> None:
    """Verify strict_schedule_mask=True assigns exact zero weight to a 21-day missing-GFS block."""
    import pandas as pd
    from src.features.pipeline import AuxWeatherMode, WeatherFeatureSpec, WeatherInfoMode
    from src.models.dhr_arima import HourwiseSARIMAXForecaster
    from src.splits.rolling_origin import (
        build_day_ahead_dispatch_schedule,
        filter_schedule_by_complete_columns,
        slice_schedule_by_date,
    )

    utc_dt = pd.date_range("2023-08-01T00:00:00Z", "2024-03-20T12:00:00Z", freq="h", tz="UTC")
    local_dt = utc_dt.tz_convert("America/Chicago")
    n = len(utc_dt)
    rng = np.random.default_rng(123)
    hr = local_dt.hour.to_numpy(dtype=int)
    temp = 18.0 + 8.0 * np.sin(2.0 * np.pi * np.arange(n) / (24.0 * 180.0)) + rng.normal(0.0, 1.5, n)
    load = 45000.0 + 5000.0 * np.sin(2.0 * np.pi * hr / 24.0) + 120.0 * temp + rng.normal(0.0, 300.0, n)

    df = pd.DataFrame(
        {
            "utc_timestamp": utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "load_mw": load,
            "temperature_c": temp,
            "relative_humidity_pct": np.full(n, 55.0),
            "radiation_total": np.maximum(0.0, 400.0 * np.sin(2.0 * np.pi * (hr - 6) / 24.0)),
            "fcst_temp_d1_c": temp + rng.normal(0.0, 0.5, n),
            "fcst_temp_d2_c": temp + rng.normal(0.0, 0.7, n),
            "local_date": local_dt.strftime("%Y-%m-%d"),
            "local_hour": hr,
            "local_dayofweek": local_dt.dayofweek.to_numpy(dtype=int),
            "local_dayofyear": local_dt.dayofyear.to_numpy(dtype=int),
            "is_weekend": (local_dt.dayofweek >= 5).astype(int),
            "is_holiday": np.zeros(n, dtype=int),
        }
    )
    # Inject a continuous 21-day GFS archive gap (2023-12-30..2024-01-19) with REAL load still present!
    gap_mask = (df["local_date"] >= "2023-12-30") & (df["local_date"] <= "2024-01-19")
    df.loc[gap_mask, ["fcst_temp_d1_c", "fcst_temp_d2_c"]] = np.nan

    # Create a twin dataframe where load_mw inside the 21-day gap is perturbed by +50,000 MW!
    df_perturbed = df.copy()
    df_perturbed.loc[gap_mask, "load_mw"] = df_perturbed.loc[gap_mask, "load_mw"] + 50000.0

    sa = build_day_ahead_dispatch_schedule(df, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360)
    sg = filter_schedule_by_complete_columns(df, sa, ("fcst_temp_d1_c", "fcst_temp_d2_c"))
    tr_s = slice_schedule_by_date(sg, "2023-09-01", "2024-02-20")
    te_s = slice_schedule_by_date(sg, "2024-02-22", "2024-03-05")

    kw = dict(
        sarimax_spec={"order": (1, 1, 1), "seasonal_order": (0, 0, 0, 7), "trend": "n"},
        include_calendar=True,
        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
        aux_weather_mode=AuxWeatherMode.NONE,
        weather_feature_spec=WeatherFeatureSpec.QUADRATIC,
        estimator_mode="mle",
        mle_method="lbfgs",
        strict_schedule_mask=True,
        maxiter=150,
    )
    m1 = HourwiseSARIMAXForecaster(**kw).fit(df, tr_s)
    m2 = HourwiseSARIMAXForecaster(**kw).fit(df_perturbed, tr_s)
    p1, _ = m1.predict_schedule(df, te_s)
    p2, _ = m2.predict_schedule(df_perturbed, te_s)

    assert m1.n_observed_train_days_ == len(tr_s)
    assert m1.n_masked_out_of_schedule_days_ >= 21
    # Mathematical invariance proof: perturbing all 504 gap hours by +50,000 MW changes predictions by EXACTLY 0.0 MW!
    np.testing.assert_allclose(p1, p2, rtol=0, atol=1e-6)


def test_bidirectional_breakeven_ratio_and_post_unlock_consistency() -> None:
    """Verify both directions of asymmetric cost break-even ratio r* and strict RFC-8259 JSON / DID consistency."""
    import json
    import pandas as pd
    from src.config import resolve_project_path
    from src.experiments.station4_post_unlock_decision_analysis import (
        compute_breakeven_asymmetry_ratio,
        compute_complete24_all_hour_worsening_mask,
        verify_post_unlock_result_consistency,
    )

    # Verify a 23-valid-hour day (1 missing hour, all 23 valid hours worsening) is excluded from all-24h worsening
    yt_syn = np.full((3, 24), 1000.0)
    yt_syn[1, 5] = np.nan  # 23-valid-hour day
    pr_syn = np.full((3, 24), 990.0)   # |err| = 10
    pc_syn = np.full((3, 24), 970.0)   # |err| = 30 (>10 on all finite hours)
    pc_syn[2, 0] = 995.0               # day 2 improves at hour 0 -> NOT all-24h worsened
    c24_mask, a24_w = compute_complete24_all_hour_worsening_mask(yt_syn, pc_syn, pr_syn)
    assert c24_mask.tolist() == [True, False, True]
    assert a24_w.tolist() == [True, False]

    # Direction 1: lower MAE (dMAE = -11.58), higher under-forecasting (dU = +74.18, dO = -85.75) -> cost worsens above r* = 1.156
    d1 = compute_breakeven_asymmetry_ratio(d_under_mw=74.1763, d_over_mw=-85.7524)
    assert d1["crossover_direction"] == "cost_worsens_above_r_star"
    assert abs(float(d1["r_star"]) - 1.156) < 1e-3

    # Direction 2 (reverse crossover): higher MAE (dMAE = +20.0), lower under-forecasting (dU = -50.0, dO = +70.0) -> cost improves above r* = 1.400
    d2 = compute_breakeven_asymmetry_ratio(d_under_mw=-50.0, d_over_mw=70.0)
    assert d2["crossover_direction"] == "cost_improves_above_r_star"
    assert abs(float(d2["r_star"]) - 1.400) < 1e-3

    # Dominance cases: no positive r* sign reversal
    assert compute_breakeven_asymmetry_ratio(-100.0, -20.0)["r_star"] is None
    assert compute_breakeven_asymmetry_ratio(30.0, 10.0)["r_star"] is None

    # If post_unlock_decision_value artifacts exist, verify strict RFC-8259 JSON (no NaN) & cross-table parity
    out_dir = resolve_project_path("results/station4/post_unlock_decision_value")
    json_path = out_dir / "post_unlock_review_verifications.json"
    if json_path.exists():
        raw_txt = json_path.read_text(encoding="utf-8")
        mg_path = out_dir / "exp_post_matched_ridge_sarimax_gaps.csv"
        fr_path = out_dir / "exp_post_correction_failure_risk.csv"
        hac_path = out_dir / "exp_post_p1_p8_hac_sensitivity.csv"
        av15_path = out_dir / "exp_post_erco_w3_15day_avoided_all24h.csv"
        p6d_path = out_dir / "exp_post_p6_peak_decomposition.csv"
        eia_path = out_dir / "exp_post_w3_common_eia930_alignment.csv"
        cap5_path = out_dir / "exp_post_5dim_capability_and_level_decomp.csv"
        msed_path = out_dir / "exp_post_mse_orthogonal_decomposition.csv"
        rmp_path = out_dir / "exp_post_ramp_stratification_and_max_hour.csv"
        sep_path = out_dir / "exp_post_separated_shape_shrinkage_lambda.csv"
        gwx_path = out_dir / "exp_post_gfs_weather_splice_input_diagnostic.csv"
        pkd_path = out_dir / "exp_post_directional_peak_audit.csv"
        a24t_path = out_dir / "exp_post_all24h_worsening_transitions.csv"
        gxy_path = out_dir / "exp_post_gfs_cross_year_weather_splice_2022_2025.csv"
        res = verify_post_unlock_result_consistency(
            boot_df=pd.read_csv(out_dir / "exp_mod3_paired_cost_bootstrap.csv"),
            did_df=pd.read_csv(out_dir / "exp_mod3_interaction_did_tests.csv"),
            window_df=pd.read_csv(out_dir / "exp_post_cross_year_window_alignment.csv"),
            json_text=raw_txt,
            matched_gap_df=pd.read_csv(mg_path) if mg_path.exists() else None,
            failure_risk_df=pd.read_csv(fr_path) if fr_path.exists() else None,
            hac_sens_df=pd.read_csv(hac_path) if hac_path.exists() else None,
            avoid15_df=pd.read_csv(av15_path) if av15_path.exists() else None,
            p6_decomp_df=pd.read_csv(p6d_path) if p6d_path.exists() else None,
            eia930_w3_df=pd.read_csv(eia_path) if eia_path.exists() else None,
            cap5_df=pd.read_csv(cap5_path) if cap5_path.exists() else None,
            mse_decomp_df=pd.read_csv(msed_path) if msed_path.exists() else None,
            ramp_strat_df=pd.read_csv(rmp_path) if rmp_path.exists() else None,
            sep_lam_df=pd.read_csv(sep_path) if sep_path.exists() else None,
            gfs_wx_df=pd.read_csv(gwx_path) if gwx_path.exists() else None,
            peak_dir_df=pd.read_csv(pkd_path) if pkd_path.exists() else None,
            all24_trans_df=pd.read_csv(a24t_path) if a24t_path.exists() else None,
            gfs_xy_df=pd.read_csv(gxy_path) if gxy_path.exists() else None,
        )
        assert res["strict_json_rfc8259_valid"] is True
        assert res["window_label_ndays_parity_passed"] is True
        assert res["did_algebraic_identity_passed"] is True
        assert res["matched_gap_algebraic_identity_passed"] is True
        assert res["failure_risk_partition_identity_passed"] is True
        assert res["extra_review_checks_passed"] is True
        assert res["mse_orthogonal_identity_passed"] is True
        assert res["sep_shrinkage_and_ramp_checks_passed"] is True
        assert res["part9_peak_all24h_weather_checks_passed"] is True
        # Double-check parse_constant failure if NaN were present
        with pytest.raises(ValueError):
            json.loads('{"bad": NaN}', parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(tok)))

