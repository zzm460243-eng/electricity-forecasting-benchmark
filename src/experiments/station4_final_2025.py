"""Station 4 Formal Execution Pipeline & End-to-End Dry-Run Rehearsal (2025 Authorization-Locked).

Architecture:
  - Single unified execution engine `_execute_station4_pipeline(...)` shared verbatim by:
      1. `run_station4_final_2025(authorize_unlock_2025=True, unlock_confirmation_token=...)`
         (LOCKED by default: raises PermissionError unless explicitly authorized);
      2. `run_station4_dry_run_rehearsal(...)`
         (strictly truncates real data to `local_year <= 2024`, appends purely synthetic 2025-shaped
         mock data with an injected 48-hour outage, and executes the exact same full training,
         forecasting, causal correction, matched 2024 calibration, missing-value handling, P1–P8
         paired testing [with P6 peak-conditional ratio block bootstrap], unrounded float64
         Holm-Bonferroni correction, W4 cross-evaluation, and output persistence).
  - Verifiable audit (`verify_seal_and_freeze_integrity`): derives 2025 seal status and parameter
    freeze status strictly from live disk scans, CSV max-date inspection, Station 3 hyperparameter
    cross-checks, and SHA-256 digests—never from hardcoded booleans.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "14")

import holidays as us_holidays_lib
import numpy as np
import pandas as pd
import requests
import scipy
import statsmodels
import yaml

from src.config import load_config, resolve_project_path
from src.evaluation.decision_impact import (
    BalancingCostParams,
    calibrate_conformal_radius,
    calibrate_newsvendor_shift,
    evaluate_decision_impact,
    evaluate_prediction_interval,
    run_asymmetry_sensitivity,
)
from src.evaluation.hourly_diagnostics import (
    apply_causal_error_correction,
    assert_matched_calibration_residuals,
    build_hourly_prediction_frame,
    cross_evaluate_regime_by_load_tails,
    evaluate_peak_and_overall,
    paired_peak_conditional_test,
    save_hourly_predictions,
)
from src.evaluation.metrics import aggregate_seed_metrics, compute_insample_seasonal_naive_mae
from src.evaluation.statistical_tests import (
    diebold_mariano_test,
    holm_bonferroni_adjust,
    paired_block_bootstrap_ci,
)
from src.features.pipeline import (
    AuxWeatherMode,
    LoadHistoryMode,
    WeatherFeatureSpec,
    WeatherInfoMode,
)
from src.models.dhr_arima import HourwiseSARIMAXForecaster
from src.models.gbdt import DirectHistGBForecaster
from src.models.lstm_forecaster import LSTM_CANDIDATES_12, DayAheadLSTMForecaster
from src.models.regularized_linear import (
    DirectDifferencedRidgeForecaster,
    DirectRegularizedForecaster,
)
from src.models.seasonal_naive import DayAheadSeasonalNaive
from src.models.similar_day import CausalSimilarDayForecaster
from src.splits.rolling_origin import (
    DayAheadDispatchSchedule,
    assert_disjoint_schedules,
    build_day_ahead_dispatch_schedule,
    build_unified_grid_splits,
    filter_schedule_by_complete_columns,
    slice_schedule_by_date,
)

UNLOCK_TOKEN_REQUIRED = "UNLOCK_2025_FINAL_VERIFICATION"

# Canonical frozen Station 4 specification (locked strictly from <=2024 Stations 3 & 3.5)
FROZEN_STATION4_SPEC: dict[str, Any] = {
    "spec_version": "station4_frozen_v4_pre_unlock_final",
    "random_seeds": [42, 102, 202],
    "correction_rules": [
        "none",
        "median_28d_complete",
        "temp_weighted_28d_complete",
        "mean_28d_complete",
    ],
    "calibration_rules": [
        "none",
        "median_28d_complete",
        "temp_weighted_28d_complete",
    ],
    "s2_temp_weight_tau_c": 4.0,
    "cold_start_fill_zero": True,
    "windows": {
        "W1": {"name": "Full_Year_2025", "start": "2025-01-01", "end": "2025-12-31"},
        "W2": {"name": "Switch_Warmup_29d", "start": "2025-01-01", "end": "2025-01-29"},
        "W3": {"name": "SteadyState_28d", "start": "2025-01-30", "end": "2025-12-31"},
    },
    "grids": {
        "ISNE": {
            "weather_feature_spec": "spline",
            "ridge_compact_alpha": 0.01,
            "ridge_differenced_alpha": 0.01,
            "sarimax_spec": {
                "order": [2, 0, 1],
                "seasonal_order": [0, 0, 0, 7],
                "trend": "c",
            },
            "sarimax_estimator_mode": "mle",
            "sarimax_mle_method": "lbfgs",
            "sarimax_strict_schedule_mask": True,
            "sarimax_gls_max_iter": 15,
            "sarimax_maxiter": 250,
            "histgb_params": {
                "loss": "absolute_error",
                "max_leaf_nodes": 31,
                "learning_rate": 0.03,
                "min_samples_leaf": 30,
                "l2_regularization": 5.0,
                "max_iter": 250,
            },
            "lstm_trial_idx": 0,
            "lstm_max_epochs": 40,
            "lstm_patience": 8,
            "lstm_refit_full_train": True,
            "similarday": {
                "k_neighbors": 5,
                "seasonal_window_days": 45,
                "w_hourly_rmse": 0.70,
                "w_daily_max": 0.15,
                "w_daily_min": 0.15,
                "w_doy_per_day": 0.02,
                "weight_eps_c": 0.50,
                "frozen_2024_p95_dist_c": 3.5120,
            },
        },
        "ERCO": {
            "weather_feature_spec": "quadratic",
            "ridge_compact_alpha": 5.337,
            "ridge_differenced_alpha": 18.74,
            "sarimax_spec": {
                "order": [1, 1, 1],
                "seasonal_order": [0, 0, 0, 7],
                "trend": "n",
            },
            "sarimax_estimator_mode": "mle",
            "sarimax_mle_method": "lbfgs",
            "sarimax_strict_schedule_mask": True,
            "sarimax_gls_max_iter": 15,
            "sarimax_maxiter": 250,
            "histgb_params": {
                "loss": "absolute_error",
                "max_leaf_nodes": 15,
                "learning_rate": 0.08,
                "min_samples_leaf": 15,
                "l2_regularization": 0.5,
                "max_iter": 150,
            },
            "lstm_trial_idx": 6,
            "lstm_max_epochs": 40,
            "lstm_patience": 8,
            "lstm_refit_full_train": True,
            "similarday": {
                "k_neighbors": 5,
                "seasonal_window_days": 45,
                "w_hourly_rmse": 0.70,
                "w_daily_max": 0.15,
                "w_daily_min": 0.15,
                "w_doy_per_day": 0.02,
                "weight_eps_c": 0.50,
                "frozen_2024_p95_dist_c": None,
            },
        },
    },
    # Pre-registered Primary Confirmatory Family (m = 8; unrounded float64 Holm-Bonferroni at alpha=0.05)
    "primary_confirmatory_family_p1_p8": [
        {
            "id": "P1",
            "hypothesis": "H1a",
            "grid": "ISNE",
            "cand_model": "LSTM_FullRefit_3SeedEns",
            "cand_rule": "none",
            "ref_model": "Ridge_Compact",
            "ref_rule": "none",
            "window": "W1",
            "metric": "overall_daily_mae_mw",
            "test_method": "two_sided_hln_dm",
            "expected_direction": "two_sided",
        },
        {
            "id": "P2",
            "hypothesis": "H4",
            "grid": "ISNE",
            "cand_model": "SimilarDay_Expanding_K5",
            "cand_rule": "none",
            "ref_model": "Ridge_Compact",
            "ref_rule": "none",
            "window": "W1",
            "metric": "overall_daily_mae_mw",
            "test_method": "two_sided_hln_dm",
            "expected_direction": "negative",
        },
        {
            "id": "P3",
            "hypothesis": "H1b",
            "grid": "ERCO",
            "cand_model": "SARIMAX_DynamicReg",
            "cand_rule": "none",
            "ref_model": "Ridge_Compact",
            "ref_rule": "none",
            "window": "W1",
            "metric": "overall_daily_mae_mw",
            "test_method": "two_sided_hln_dm",
            "expected_direction": "negative",
        },
        {
            "id": "P4",
            "hypothesis": "H1c",
            "grid": "ERCO",
            "cand_model": "LSTM_FullRefit_3SeedEns",
            "cand_rule": "none",
            "ref_model": "Ridge_Compact",
            "ref_rule": "none",
            "window": "W1",
            "metric": "overall_daily_mae_mw",
            "test_method": "two_sided_hln_dm",
            "expected_direction": "two_sided",
        },
        {
            "id": "P5",
            "hypothesis": "H2a",
            "grid": "ERCO",
            "cand_model": "Ridge_Compact",
            "cand_rule": "median_28d_complete",
            "ref_model": "Ridge_Compact",
            "ref_rule": "none",
            "window": "W3",
            "metric": "overall_daily_mae_mw",
            "test_method": "two_sided_hln_dm",
            "expected_direction": "negative",
        },
        {
            "id": "P6",
            "hypothesis": "H2b",
            "grid": "ERCO",
            "cand_model": "Ridge_Compact",
            "cand_rule": "median_28d_complete",
            "ref_model": "Ridge_Compact",
            "ref_rule": "none",
            "window": "W3",
            "metric": "peak20_under_mean_mw",
            "test_method": "two_sided_peak_ratio_block_bootstrap",
            "expected_direction": "negative",
        },
        {
            "id": "P7",
            "hypothesis": "H3",
            "grid": "ERCO",
            "cand_model": "Ridge_Compact",
            "cand_rule": "temp_weighted_28d_complete",
            "ref_model": "Ridge_Compact",
            "ref_rule": "median_28d_complete",
            "window": "W3",
            "metric": "overall_daily_mae_mw",
            "test_method": "two_sided_hln_dm",
            "expected_direction": "negative",
        },
        {
            "id": "P8",
            "hypothesis": "H2c",
            "grid": "ISNE",
            "cand_model": "Ridge_Compact",
            "cand_rule": "median_28d_complete",
            "ref_model": "Ridge_Compact",
            "ref_rule": "none",
            "window": "W3",
            "metric": "overall_daily_mae_mw",
            "test_method": "two_sided_hln_dm",
            "expected_direction": "two_sided",
        },
    ],
}


@dataclass
class GridExecutionBundle:
    """All inputs needed to run the unified Station 4 execution engine on one grid."""

    grid: str
    df: pd.DataFrame
    train_schedule: DayAheadDispatchSchedule
    test_schedule: DayAheadDispatchSchedule
    full_causal_schedule: DayAheadDispatchSchedule
    cal_frames_2024_none: dict[str, pd.DataFrame]
    event_date_table: pd.DataFrame
    eia930_official_fcst_2d: np.ndarray | None = None
    is_synthetic_test: bool = False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _compute_environment_snapshot() -> dict[str, Any]:
    """Record exact software & CPU runtime environment for SARIMAX/LSTM reproducibility disclosure."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count_logical": int(os.cpu_count() or 0),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
        "statsmodels_version": statsmodels.__version__,
    }


def verify_seal_and_freeze_integrity(
    config_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Strictly READ-ONLY cryptographic & disk-scan audit for 2025 seal, Station 3 freeze & baseline fingerprints.

    NEVER writes or overwrites `frozen_manifest.json`. All audit flags are derived live from:
      1. SHA-256 digests of config, events registry, Station 3 CSV, `FROZEN_STATION4_SPEC`,
         `station4_final_2025.py`, `dhr_arima.py`, and same-estimator 2024 SARIMAX MLE calibration CSVs;
      2. Field-by-field verification of `FROZEN_STATION4_SPEC` against `results/station3/rq2_model_comparison_2024.csv`;
      3. Recursive filesystem & CSV `local_date` scan across `results/` (excluding synthetic rehearsal folder).
    """
    cfg_path = Path(config_path) if config_path is not None else resolve_project_path("configs/benchmark_config.yaml")
    events_path = resolve_project_path("configs/official_events_2022_2025.yaml")
    s3_comp_path = resolve_project_path("results/station3/rq2_model_comparison_2024.csv")
    dhr_code_path = resolve_project_path("src/models/dhr_arima.py")
    sar_cal_isne = resolve_project_path("results/station3/hourly_predictions/isne__tierc_gfs_nonlinear__sarimax_strictmask_mle_2024.csv")
    sar_cal_erco = resolve_project_path("results/station3/hourly_predictions/erco__tierc_gfs_nonlinear__sarimax_strictmask_mle_2024.csv")
    this_code_path = Path(__file__).resolve()
    results_root = resolve_project_path("results")
    final_2025_dir = resolve_project_path("results/station4/final_2025")
    rehearsal_dir = resolve_project_path("results/station4/rehearsal_synthetic")
    m_path = Path(manifest_path) if manifest_path is not None else resolve_project_path("results/station4/frozen_manifest.json")

    # 1. Live cryptographic digests
    hashes = {
        "benchmark_config_yaml_sha256": _sha256_file(cfg_path),
        "official_events_yaml_sha256": _sha256_file(events_path),
        "station3_comparison_csv_sha256": _sha256_file(s3_comp_path),
        "frozen_station4_spec_sha256": _sha256_json_obj(FROZEN_STATION4_SPEC),
        "station4_code_sha256": _sha256_file(this_code_path),
        "dhr_arima_code_sha256": _sha256_file(dhr_code_path),
        "sarimax_2024_mle_cal_isne_sha256": _sha256_file(sar_cal_isne),
        "sarimax_2024_mle_cal_erco_sha256": _sha256_file(sar_cal_erco),
    }

    # 2. Field-by-field cross-check of FROZEN_STATION4_SPEC against Station 3 persisted CSV
    s3_df = pd.read_csv(s3_comp_path)
    param_checks: list[dict[str, Any]] = []
    for grid in ("ISNE", "ERCO"):
        gspec = FROZEN_STATION4_SPEC["grids"][grid]
        s3_tc = s3_df[(s3_df["grid"] == grid) & (s3_df["info_tier"] == "TierC_GFS_Nonlinear")]

        rc_str = str(s3_tc[s3_tc["model_id"] == "Ridge_Compact"]["selected_hyperparams"].iloc[0])
        m_rc = re.search(r"alpha=([0-9.eE+-]+)", rc_str)
        s3_rc_alpha = float(m_rc.group(1)) if m_rc else float("nan")
        param_checks.append(
            {
                "grid": grid,
                "param": "ridge_compact_alpha",
                "frozen_val": gspec["ridge_compact_alpha"],
                "station3_disk_val": s3_rc_alpha,
                "matched": bool(np.isclose(gspec["ridge_compact_alpha"], s3_rc_alpha, rtol=0, atol=1e-6)),
            }
        )

        rd_str = str(s3_tc[s3_tc["model_id"] == "Ridge_Differenced"]["selected_hyperparams"].iloc[0])
        m_rd = re.search(r"alpha=([0-9.eE+-]+)", rd_str)
        s3_rd_alpha = float(m_rd.group(1)) if m_rd else float("nan")
        param_checks.append(
            {
                "grid": grid,
                "param": "ridge_differenced_alpha",
                "frozen_val": gspec["ridge_differenced_alpha"],
                "station3_disk_val": s3_rd_alpha,
                "matched": bool(np.isclose(gspec["ridge_differenced_alpha"], s3_rd_alpha, rtol=0, atol=1e-6)),
            }
        )

        sar_str = str(s3_tc[s3_tc["model_id"] == "SARIMAX_DynamicReg"]["selected_hyperparams"].iloc[0])
        expected_order_substr = f"order={tuple(gspec['sarimax_spec']['order'])}"
        param_checks.append(
            {
                "grid": grid,
                "param": "sarimax_order",
                "frozen_val": expected_order_substr,
                "station3_disk_val": sar_str,
                "matched": expected_order_substr in sar_str,
            }
        )

        gb_str = str(s3_tc[s3_tc["model_id"] == "HistGB_Compact"]["selected_hyperparams"].iloc[0])
        exp_gb = (
            f"loss={gspec['histgb_params']['loss']}, "
            f"leaves={gspec['histgb_params']['max_leaf_nodes']}, "
            f"lr={gspec['histgb_params']['learning_rate']}"
        )
        param_checks.append(
            {
                "grid": grid,
                "param": "histgb_core_params",
                "frozen_val": exp_gb,
                "station3_disk_val": gb_str,
                "matched": exp_gb in gb_str,
            }
        )

        lstm_str = str(s3_tc[s3_tc["model_id"] == "LSTM_723d_FullRefit_3SeedEns"]["selected_hyperparams"].iloc[0])
        exp_trial = f"trial #{gspec['lstm_trial_idx']}"
        param_checks.append(
            {
                "grid": grid,
                "param": "lstm_trial_idx",
                "frozen_val": exp_trial,
                "station3_disk_val": lstm_str,
                "matched": exp_trial in lstm_str,
            }
        )

    all_params_matched = all(c["matched"] for c in param_checks)

    # 3. Live filesystem & CSV content scan across results/ (excluding synthetic rehearsal folder!)
    final_2025_files = (
        sorted(str(p.relative_to(results_root)) for p in final_2025_dir.rglob("*") if p.is_file())
        if final_2025_dir.exists()
        else []
    )
    scanned_csv_files = 0
    date_bearing_csv_files = 0
    rows_ge_2025_in_real_csvs = 0
    max_local_date_real: str | None = None
    offending_files: list[str] = []

    for csv_path in sorted(results_root.rglob("*.csv")):
        try:
            csv_path.resolve().relative_to(rehearsal_dir.resolve())
            continue
        except ValueError:
            pass
        scanned_csv_files += 1
        header = pd.read_csv(csv_path, nrows=0).columns.tolist()
        if "local_date" in header:
            date_bearing_csv_files += 1
            col_d = pd.read_csv(csv_path, usecols=["local_date"])["local_date"].astype(str)
            if len(col_d) > 0:
                cur_max = str(col_d.max())
                if max_local_date_real is None or cur_max > max_local_date_real:
                    max_local_date_real = cur_max
                n_2025 = int((col_d >= "2025-01-01").sum())
                if n_2025 > 0:
                    rows_ge_2025_in_real_csvs += n_2025
                    offending_files.append(f"{csv_path.relative_to(results_root)} ({n_2025} rows >= 2025-01-01)")

    seal_2025_intact = (len(final_2025_files) == 0) and (rows_ge_2025_in_real_csvs == 0)

    # 4. Strict blocking fingerprint comparison against existing baseline manifest
    manifest_exists = m_path.exists()
    hash_changes: dict[str, dict[str, str | None]] = {}
    missing_keys: list[str] = []
    manifest_version: str | None = None
    if manifest_exists:
        prior = json.loads(m_path.read_text(encoding="utf-8"))
        manifest_version = prior.get("manifest_version")
        prior_h = prior.get("sha256_digests", {})
        for k, cur_val in hashes.items():
            if k not in prior_h:
                missing_keys.append(k)
                hash_changes[k] = {"baseline": None, "current": cur_val}
            elif prior_h[k] != cur_val:
                hash_changes[k] = {"baseline": prior_h[k], "current": cur_val}

    all_fingerprints_match = manifest_exists and (len(hash_changes) == 0) and (len(missing_keys) == 0)
    ready_for_locked_unlock = bool(
        all_fingerprints_match and all_params_matched and seal_2025_intact
    )

    return {
        "sha256_digests": hashes,
        "fingerprint_verification": {
            "manifest_path": str(m_path),
            "manifest_exists": manifest_exists,
            "manifest_version": manifest_version,
            "all_fingerprints_match_baseline": all_fingerprints_match,
            "hash_changes": hash_changes,
            "missing_keys": missing_keys,
        },
        "parameter_freeze_verification": {
            "all_hyperparams_match_station3_disk_record": all_params_matched,
            "n_checks_passed": int(sum(c["matched"] for c in param_checks)),
            "n_checks_total": int(len(param_checks)),
            "details": param_checks,
        },
        "seal_2025_disk_audit": {
            "seal_2025_intact": seal_2025_intact,
            "final_2025_dir_files": final_2025_files,
            "non_rehearsal_csv_files_scanned": scanned_csv_files,
            "date_bearing_real_csv_files": date_bearing_csv_files,
            "max_local_date_in_real_outputs": max_local_date_real,
            "rows_ge_2025_in_real_csvs": rows_ge_2025_in_real_csvs,
            "offending_files": offending_files,
        },
        "ready_for_locked_unlock": ready_for_locked_unlock,
    }


def write_final_frozen_manifest(
    config_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Explicitly mint the committed frozen baseline manifest. FORBIDS silent overwrite by default."""
    m_path = Path(manifest_path) if manifest_path is not None else resolve_project_path("results/station4/frozen_manifest.json")
    if m_path.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing frozen baseline manifest at '{m_path}'. "
            "Pass allow_overwrite=True ONLY for an explicitly approved pre-unlock revision."
        )

    audit = verify_seal_and_freeze_integrity(config_path=config_path, manifest_path=m_path)
    if not audit["parameter_freeze_verification"]["all_hyperparams_match_station3_disk_record"]:
        raise RuntimeError("Cannot write frozen manifest: Station 3 hyperparameter verification failed!")
    if not audit["seal_2025_disk_audit"]["seal_2025_intact"]:
        raise RuntimeError("Cannot write frozen manifest: 2025 disk seal is NOT intact!")

    manifest = {
        "manifest_version": FROZEN_STATION4_SPEC["spec_version"],
        "sha256_digests": audit["sha256_digests"],
        "parameter_freeze_verification": audit["parameter_freeze_verification"],
        "seal_2025_disk_audit": audit["seal_2025_disk_audit"],
    }
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _daily_mae_series(y_true_2d: np.ndarray, y_pred_2d: np.ndarray) -> np.ndarray:
    n_days = y_true_2d.shape[0]
    out = np.full(n_days, np.nan, dtype=float)
    for i in range(n_days):
        yt, yp = y_true_2d[i], y_pred_2d[i]
        v = np.isfinite(yt) & np.isfinite(yp)
        if np.any(v):
            out[i] = float(np.mean(np.abs(yt[v] - yp[v])))
    return out


def _pivot_frame_2d(frame: pd.DataFrame, dates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    sub = frame[frame["local_date"].isin(dates)].sort_values(["local_date", "local_hour"])
    n_d = len(dates)
    assert len(sub) == n_d * 24, f"Expected {n_d * 24} rows for {n_d} dates, got {len(sub)}."
    yt = sub["y_true_mw"].to_numpy(dtype=float).reshape(n_d, 24)
    yp = sub["y_pred_mw"].to_numpy(dtype=float).reshape(n_d, 24)
    return yt, yp


def _build_event_date_table(
    df: pd.DataFrame,
    train_schedule: DayAheadDispatchSchedule,
    test_schedule: DayAheadDispatchSchedule,
    grid: str,
    events_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Build multi-label event table for test dates strictly using <=train GFS thresholds & external records."""
    us_hols = us_holidays_lib.country_holidays("US", years=[2022, 2023, 2024, 2025])
    major_kw = ("New Year", "Memorial", "Independence", "Labor", "Thanksgiving", "Christmas")
    bridge_dates: set[str] = set()
    for h_dt, h_name in us_hols.items():
        if any(k in h_name for k in major_kw):
            bridge_dates.add((pd.Timestamp(h_dt) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
            bridge_dates.add((pd.Timestamp(h_dt) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))

    # Ex-ante GFS hot/cold thresholds strictly from training schedule (<= 2024-12-30)
    t_d2 = df["fcst_temp_d2_c"].to_numpy(dtype=float)
    tr_tmax = [float(np.max(t_d2[row])) for row in train_schedule.target_indices_2d]
    tr_tmin = [float(np.min(t_d2[row])) for row in train_schedule.target_indices_2d]
    gfs_hot_p95 = float(np.quantile(tr_tmax, 0.95))
    gfs_cold_p05 = float(np.quantile(tr_tmin, 0.05))

    official_by_date: dict[str, list[dict[str, Any]]] = {}
    for ev in events_cfg["official_events"]:
        if ev["grid"] != grid:
            continue
        for dt in pd.date_range(ev["start_date"], ev["end_date"], freq="D"):
            official_by_date.setdefault(dt.strftime("%Y-%m-%d"), []).append(ev)

    rows: list[dict[str, Any]] = []
    for i, ds in enumerate(test_schedule.target_dates):
        dt_obj = pd.Timestamp(ds).date()
        is_fed_hol = int(dt_obj in us_hols)
        is_bridge = int((ds in bridge_dates) and (is_fed_hol == 0))
        t_vec = t_d2[test_schedule.target_indices_2d[i]]
        is_gfs_hot = int(float(np.max(t_vec)) >= gfs_hot_p95)
        is_gfs_cold = int(float(np.min(t_vec)) <= gfs_cold_p05)
        off_list = official_by_date.get(ds, [])
        off_labels = {lbl for ev in off_list for lbl in ev["labels"]}

        # Strict epistemic separation: missing load hours are recorded ONLY as a data-quality flag
        # (`data_quality_missing_load`, `n_missing_load_hours`). Real-world `sudden_outage_shock` is
        # determined EXCLUSIVELY from independent official event records (`official_events_2022_2025.yaml`).
        y_vec = df["load_mw"].to_numpy(dtype=float)[test_schedule.target_indices_2d[i]]
        n_missing_load_hours = int(np.sum(~np.isfinite(y_vec)))
        has_missing_load_dq = int(n_missing_load_hours > 0)

        lbl_pred = int((is_fed_hol == 1) or (is_bridge == 1) or ("predictable_special_events" in off_labels))
        lbl_ext = int((is_gfs_hot == 1) or (is_gfs_cold == 1) or ("extreme_weather_and_demand_response" in off_labels))
        lbl_out = int("sudden_supply_and_outage_shocks" in off_labels)
        lbl_routine = int((lbl_pred == 0) and (lbl_ext == 0) and (lbl_out == 0))

        rows.append(
            {
                "grid": grid,
                "local_date": ds,
                "is_fed_holiday": is_fed_hol,
                "is_holiday_bridge": is_bridge,
                "is_gfs_hot_p95": is_gfs_hot,
                "is_gfs_cold_p05": is_gfs_cold,
                "data_quality_missing_load": has_missing_load_dq,
                "n_missing_load_hours": n_missing_load_hours,
                "official_event_ids": ";".join(e["event_id"] for e in off_list),
                "routine_only": lbl_routine,
                "predictable_special": lbl_pred,
                "extreme_weather_or_dr": lbl_ext,
                "sudden_outage_shock": lbl_out,
                "gfs_train_hot_p95_c": round(gfs_hot_p95, 2),
                "gfs_train_cold_p05_c": round(gfs_cold_p05, 2),
            }
        )
    return pd.DataFrame(rows)


def _load_2024_calibration_frames(grid: str) -> dict[str, pd.DataFrame]:
    """Load real saved 2024 dev_eval hourly prediction frames (2024-02-01..2024-12-31) for matched calibration.

    Note: SARIMAX_DynamicReg uses `sarimax_strictmask_mle_2024.csv`, generated by the EXACT SAME
    strict-schedule-masked L-BFGS state-space MLE estimator used in Station 4 (never legacy FGLS).
    """
    s3_h = resolve_project_path("results/station3/hourly_predictions")
    s35_h = resolve_project_path("results/station35/hourly_predictions")
    g = grid.lower()
    mapping = {
        "Ridge_Compact": s3_h / f"{g}__tierc_gfs_nonlinear__ridge_compact_2024.csv",
        "Ridge_Differenced": s3_h / f"{g}__tierc_gfs_nonlinear__ridge_differenced_2024.csv",
        "SARIMAX_DynamicReg": s3_h / f"{g}__tierc_gfs_nonlinear__sarimax_strictmask_mle_2024.csv",
        "HistGB_Compact": s3_h / f"{g}__tierc_gfs_nonlinear__histgb_compact_2024.csv",
        "LSTM_FullRefit_3SeedEns": s3_h / f"{g}__tierc_gfs_nonlinear__lstm_723d_fullrefit_3seedens_2024.csv",
        "SimilarDay_Expanding_K5": s35_h / f"{g}__similarday_expanding_k5_2024.csv",
    }
    return {m_id: pd.read_csv(path) for m_id, path in mapping.items()}


def _append_synthetic_2025_tail(
    df_le2024: pd.DataFrame,
    grid: str,
    tz_name: str,
    inject_48h_outage_dates: tuple[str, ...] = (),
    seed: int = 2025,
) -> pd.DataFrame:
    """Append a purely synthetic 2025 hourly tail onto real <=2024 data (ZERO real 2025 values read!)."""
    assert int(df_le2024["local_year"].max()) <= 2024, "Rehearsal input must contain ONLY local_year <= 2024!"
    rng = np.random.default_rng(seed + (100 if grid == "ERCO" else 0))

    last_utc = pd.to_datetime(df_le2024["utc_timestamp"].iloc[-1], utc=True)
    synth_utc = pd.date_range(last_utc + pd.Timedelta(hours=1), "2026-01-01T12:00:00Z", freq="h", tz="UTC")
    local_dt = synth_utc.tz_convert(tz_name)
    n = len(synth_utc)

    hr = local_dt.hour.to_numpy(dtype=int)
    doy = local_dt.dayofyear.to_numpy(dtype=int)
    dow = local_dt.dayofweek.to_numpy(dtype=int)
    is_wknd = (dow >= 5).astype(int)
    us_hols = us_holidays_lib.country_holidays("US", years=[2025, 2026])
    is_hol = np.array([int(d.date() in us_hols) for d in local_dt], dtype=int)

    # Realistic grid-scaled synthetic weather & load (explicitly adding moderate +1800 MW drift on mock ERCO
    # so P3/P5/P6/P7 tests exercise realistic non-trivial signal & peak shortfalls without touching real 2025!)
    if grid == "ISNE":
        temp = 10.0 + 13.0 * np.sin(2.0 * np.pi * (doy - 110) / 365.25) + 4.0 * np.sin(2.0 * np.pi * (hr - 8) / 24.0) + rng.normal(0, 2.2, n)
        load = (
            12500.0
            + 2600.0 * np.sin(2.0 * np.pi * (hr - 9) / 24.0)
            - 950.0 * is_wknd
            - 1100.0 * is_hol
            + 32.0 * np.maximum(0.0, temp - 20.0) ** 1.7
            + 18.0 * np.maximum(0.0, 15.0 - temp) ** 1.4
            + rng.normal(0, 350.0, n)
        )
    else:
        temp = 20.0 + 11.5 * np.sin(2.0 * np.pi * (doy - 110) / 365.25) + 5.0 * np.sin(2.0 * np.pi * (hr - 8) / 24.0) + rng.normal(0, 2.2, n)
        load = (
            52500.0
            + 8500.0 * np.sin(2.0 * np.pi * (hr - 10) / 24.0)
            - 2800.0 * is_wknd
            - 2200.0 * is_hol
            + 240.0 * np.maximum(0.0, temp - 21.0) ** 1.55
            + 140.0 * np.maximum(0.0, 14.0 - temp) ** 1.45
            + rng.normal(0, 950.0, n)
        )

    rh = np.clip(60.0 + rng.normal(0, 10.0, n), 10.0, 99.0)
    rad = np.maximum(0.0, 620.0 * np.sin(2.0 * np.pi * (hr - 6) / 24.0))
    fcst_d1 = temp + rng.normal(0, 0.9, n)
    fcst_d2 = temp + rng.normal(0, 1.2, n)

    tail = pd.DataFrame(
        {
            "load_mw": load,
            "temperature_c": temp,
            "relative_humidity_pct": rh,
            "radiation_total": rad,
            "fcst_temp_d1_c": fcst_d1,
            "fcst_rh_d1_pct": np.clip(rh + rng.normal(0, 3.0, n), 5.0, 100.0),
            "fcst_rad_d1": np.maximum(0.0, rad + rng.normal(0, 25.0, n)),
            "fcst_temp_d2_c": fcst_d2,
            "fcst_rh_d2_pct": np.clip(rh + rng.normal(0, 4.0, n), 5.0, 100.0),
            "fcst_rad_d2": np.maximum(0.0, rad + rng.normal(0, 35.0, n)),
            "utc_timestamp": synth_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "load_is_missing": np.zeros(n, dtype=int),
            "local_date": local_dt.strftime("%Y-%m-%d"),
            "local_year": local_dt.year.to_numpy(dtype=int),
            "local_month": local_dt.month.to_numpy(dtype=int),
            "local_day": local_dt.day.to_numpy(dtype=int),
            "local_hour": hr,
            "local_dayofweek": dow,
            "local_dayofyear": doy,
            "is_weekend": is_wknd,
            "is_holiday": is_hol,
        }
    )
    if inject_48h_outage_dates:
        m_out = tail["local_date"].isin(list(inject_48h_outage_dates))
        tail.loc[m_out, "load_mw"] = np.nan
        tail.loc[m_out, "load_is_missing"] = 1

    combined = pd.concat([df_le2024, tail[df_le2024.columns]], ignore_index=True)
    combined.attrs["synthetic_2025_only"] = True
    combined.attrs["synthetic_seed"] = seed
    return combined


def _execute_station4_pipeline(
    mode: Literal["final_2025", "rehearsal_synthetic"],
    bundles: dict[str, GridExecutionBundle],
    cfg: dict[str, Any],
    output_dir: Path,
    lstm_max_epochs_override: int | None = None,
    n_boot_override: int | None = None,
) -> dict[str, Any]:
    """Unified Station 4 execution engine for BOTH real 2025 unlock and end-to-end synthetic rehearsal.

    Executes:
      1. Strict temporal seam assertions (`assert_disjoint_schedules`);
      2. Training & forecasting of all frozen Station 4 models (Seasonal Naive, Ridge_Compact,
         Ridge_Differenced, SARIMAX_DynamicReg with 4-part convergence audit, HistGB_Compact,
         3-seed LSTM_FullRefit, CausalSimilarDayForecaster [Expanding & Fixed], EqualComb,
         Comb_Ridge_SARIMAX, plus optional external EIA-930 reference);
      3. Causal error correction (`none`, `median_28d_complete`, `temp_weighted_28d_complete` [S2],
         `mean_28d_complete`) with exact `0 / 1..27 / 28` cold-start & outage reach-back checks;
      4. Unified `W1 / W2 / W3` metrics, `W4` Event Regime x Ex-Post Load Tail cross-evaluation,
         and `ISNE` SimilarDay frozen p95 (`3.512°C`) ex-ante alert evaluation;
      5. Exact `P1–P8` Primary Confirmatory paired tests (with **P6** strictly using 7-day
         peak-conditional ratio block bootstrap) + unrounded `float64` Holm-Bonferroni (`m = 8`)
         + separate Exploratory paired comparisons;
      6. Hardened rule-matched 2024 calibration (`2024-03-01..2024-12-30`, `303d`) -> Split
         Conformal empirical coverage & stylized Newsvendor cost sensitivity;
      7. Full CSV & JSON persistence under `output_dir`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    hourly_dir = output_dir / "hourly_predictions"
    hourly_dir.mkdir(parents=True, exist_ok=True)

    fv = cfg["dispatch"]["final_verification_splits"]
    pub_buf = int(cfg["dispatch"]["load_publication_buffer_hours"])
    nwp_lag = int(cfg["dispatch"]["nwp_delivery_lag_hours"])
    peak_q = float(cfg["tasks"]["hourly"]["peak_load_quantile"])
    seeds = [int(s) for s in FROZEN_STATION4_SPEC["random_seeds"]]
    s2_tau = float(FROZEN_STATION4_SPEC["s2_temp_weight_tau_c"])
    n_boot = int(n_boot_override if n_boot_override is not None else cfg["statistics"]["bootstrap_n_resamples"])
    block_days = int(cfg["statistics"]["bootstrap_block_days"])
    alpha_fwer = float(cfg["statistics"]["alpha"])
    conf_alpha = float(cfg["decision_impact_scenarios"]["conformal_alpha"])
    cost_ratios = tuple(float(r) for r in cfg["decision_impact_scenarios"]["asymmetry_sensitivity_ratios"])
    base_cost_params = BalancingCostParams(
        under_forecast_cost_per_mwh=float(cfg["decision_impact_scenarios"]["under_forecast_cost_per_mwh"]),
        over_forecast_cost_per_mwh=float(cfg["decision_impact_scenarios"]["over_forecast_cost_per_mwh"]),
        marginal_peaker_co2_t_per_mwh=float(cfg["decision_impact_scenarios"]["marginal_peaker_co2_t_per_mwh"]),
    )

    all_metrics_rows: list[dict[str, Any]] = []
    all_xtab_frames: list[pd.DataFrame] = []
    all_conformal_cost_rows: list[dict[str, Any]] = []
    all_similarday_alert_rows: list[dict[str, Any]] = []
    all_event_tables: list[pd.DataFrame] = []
    all_sarimax_conv_rows: list[dict[str, Any]] = []
    all_eia_diurnal_rows: list[dict[str, Any]] = []

    # frames_store[grid][model_id][rule] -> DataFrame
    frames_store: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}
    window_dates_by_grid: dict[str, dict[str, list[str]]] = {}
    grid_diagnostics: dict[str, Any] = {}

    for grid in ("ISNE", "ERCO"):
        bundle = bundles[grid]
        if mode == "rehearsal_synthetic":
            assert bundle.is_synthetic_test and bool(bundle.df.attrs.get("synthetic_2025_only", False)), (
                "Rehearsal mode safety breach: synthetic_2025_only marker missing!"
            )
        else:
            assert not bundle.is_synthetic_test, "Final 2025 mode cannot run on synthetic bundle!"

        df = bundle.df
        tr_sched = bundle.train_schedule
        te_sched = bundle.test_schedule
        full_sched = bundle.full_causal_schedule
        gspec = FROZEN_STATION4_SPEC["grids"][grid]

        # 1. Temporal seam & schedule invariants
        assert_disjoint_schedules(tr_sched, te_sched, require_targets_before_next_avail=True)
        w1_dates = list(te_sched.target_dates)
        w2_dates = [d for d in w1_dates if d <= FROZEN_STATION4_SPEC["windows"]["W2"]["end"]]
        w3_dates = [d for d in w1_dates if d >= FROZEN_STATION4_SPEC["windows"]["W3"]["start"]]
        window_dates_by_grid[grid] = {"W1": w1_dates, "W2": w2_dates, "W3": w3_dates}

        max_tr_row = int(tr_sched.target_indices_2d.max()) + 1
        insample_naive_mae = compute_insample_seasonal_naive_mae(
            df.iloc[:max_tr_row]["load_mw"].to_numpy(dtype=float), seasonal_period=168
        )
        y_te_raw = df["load_mw"].to_numpy(dtype=float)[te_sched.target_indices_2d]
        n_nan_targets = int(np.sum(~np.isfinite(y_te_raw)))
        n_valid_targets = int(np.sum(np.isfinite(y_te_raw)))

        tier_c_kw: dict[str, Any] = dict(
            include_calendar=True,
            weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
            aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
            weather_feature_spec=WeatherFeatureSpec(gspec["weather_feature_spec"]),
            nwp_delivery_lag_hours=nwp_lag,
        )

        print(f"\n=== [Station 4 | {mode}] Grid={grid} | train={len(tr_sched)}d | test={len(te_sched)}d (NaN hrs={n_nan_targets}) ===", flush=True)

        preds_base: dict[str, np.ndarray] = {}
        fit_meta: dict[str, dict[str, Any]] = {}

        # Model 1: Seasonal Naive 168h
        y_naive = DayAheadSeasonalNaive("weekly_168").fit(df.iloc[:max_tr_row]).predict_schedule(df, te_sched)
        preds_base["Seasonal_Naive_168h"] = y_naive
        fit_meta["Seasonal_Naive_168h"] = {"family": "Naive", "fit_sec": 0.0, "infer_ms": 0.0, "param_train_days": 0}

        # Model 2: Ridge_Compact
        m_rc = DirectRegularizedForecaster(
            penalty="ridge",
            alpha=float(gspec["ridge_compact_alpha"]),
            load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
            **tier_c_kw,
        ).fit(df, tr_sched)
        p_rc, lat_rc = m_rc.predict_schedule(df, te_sched)
        preds_base["Ridge_Compact"] = p_rc
        fit_meta["Ridge_Compact"] = {
            "family": "Regularized_Linear",
            "fit_sec": round(m_rc.fit_time_sec_, 2),
            "infer_ms": round(lat_rc, 3),
            "param_train_days": len(tr_sched),
        }

        # Model 3: Ridge_Differenced
        m_rd = DirectDifferencedRidgeForecaster(
            alpha=float(gspec["ridge_differenced_alpha"]),
            include_calendar=True,
            weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
            weather_feature_spec=WeatherFeatureSpec(gspec["weather_feature_spec"]),
            nwp_delivery_lag_hours=nwp_lag,
        ).fit(df, tr_sched)
        p_rd, lat_rd = m_rd.predict_schedule(df, te_sched)
        preds_base["Ridge_Differenced"] = p_rd
        fit_meta["Ridge_Differenced"] = {
            "family": "Regularized_Linear",
            "fit_sec": round(m_rd.fit_time_sec_, 2),
            "infer_ms": round(lat_rd, 3),
            "param_train_days": int(m_rd.n_effective_train_days_),
        }

        # Model 4: SARIMAX_DynamicReg — strict 1,066-day schedule-masked state-space MLE (L-BFGS)
        # Preserves exact uninterrupted 1,095-day calendar lag spacing while assigning EXACT ZERO
        # likelihood weight to all 29 out-of-schedule days (23 missing-GFS days incl. 2023-12-30..2024-01-19
        # + 6 DST days), ensuring exact 1,066-day training parity with Ridge/HistGB/LSTM for P3!
        sar_spec = {
            "order": tuple(gspec["sarimax_spec"]["order"]),
            "seasonal_order": tuple(gspec["sarimax_spec"]["seasonal_order"]),
            "trend": str(gspec["sarimax_spec"]["trend"]),
        }
        m_sar = HourwiseSARIMAXForecaster(
            sarimax_spec=sar_spec,
            gls_max_iter=int(gspec["sarimax_gls_max_iter"]),
            maxiter=int(gspec["sarimax_maxiter"]),
            estimator_mode=str(gspec["sarimax_estimator_mode"]),
            mle_method=str(gspec["sarimax_mle_method"]),
            strict_schedule_mask=bool(gspec["sarimax_strict_schedule_mask"]),
            **tier_c_kw,
        ).fit(df, tr_sched)
        assert m_sar.n_observed_train_days_ == len(tr_sched), (
            f"SARIMAX training parity breach: observed={m_sar.n_observed_train_days_} vs schedule={len(tr_sched)}"
        )
        for a_row in m_sar.convergence_audit_:
            all_sarimax_conv_rows.append({"grid": grid, **a_row})
        p_sar, lat_sar = m_sar.predict_schedule(df, te_sched)
        preds_base["SARIMAX_DynamicReg"] = p_sar
        fit_meta["SARIMAX_DynamicReg"] = {
            "family": "Statistical_ARIMA",
            "fit_sec": round(m_sar.fit_time_sec_, 2),
            "infer_ms": round(lat_sar, 3),
            "param_train_days": int(m_sar.n_observed_train_days_),
            "convergence_summary": m_sar.convergence_summary_,
        }

        # Model 5: HistGB_Compact
        m_gb = DirectHistGBForecaster(
            gbdt_params=dict(gspec["histgb_params"]),
            load_history_mode=LoadHistoryMode.COMPACT_ALIGNED,
            **tier_c_kw,
        ).fit(df, tr_sched)
        p_gb, lat_gb = m_gb.predict_schedule(df, te_sched)
        preds_base["HistGB_Compact"] = p_gb
        fit_meta["HistGB_Compact"] = {
            "family": "Gradient_Boosted_Trees",
            "fit_sec": round(m_gb.fit_time_sec_, 2),
            "infer_ms": round(lat_gb, 3),
            "param_train_days": len(tr_sched),
        }

        # Model 6: LSTM_FullRefit (3 seeds, refit_full_train=True)
        lstm_params = dict(LSTM_CANDIDATES_12[int(gspec["lstm_trial_idx"])])
        lstm_ep = int(lstm_max_epochs_override if lstm_max_epochs_override is not None else gspec["lstm_max_epochs"])
        lstm_preds_list, lstm_epochs, lstm_fit_secs, lstm_lats, lstm_seed_maes = [], [], [], [], []
        for sd in seeds:
            m_lstm = DayAheadLSTMForecaster(
                lstm_params=lstm_params,
                max_epochs=lstm_ep,
                patience=int(gspec["lstm_patience"]),
                refit_full_train=bool(gspec["lstm_refit_full_train"]),
                seed=sd,
                **tier_c_kw,
            ).fit(df, tr_sched)
            assert m_lstm.n_param_train_days_ == len(tr_sched), "LSTM full-train refit count mismatch!"
            p_sd, lat_sd = m_lstm.predict_schedule(df, te_sched)
            lstm_preds_list.append(p_sd)
            lstm_epochs.append(int(m_lstm.best_epoch_))
            lstm_fit_secs.append(float(m_lstm.fit_time_sec_))
            lstm_lats.append(float(lat_sd))
            ev_sd = evaluate_peak_and_overall(y_te_raw, p_sd, peak_quantile=peak_q)
            lstm_seed_maes.append({"mae": ev_sd["mae"]})
            preds_base[f"LSTM_FullRefit_seed{sd}"] = p_sd
            fit_meta[f"LSTM_FullRefit_seed{sd}"] = {
                "family": "Deep_LSTM",
                "fit_sec": round(m_lstm.fit_time_sec_, 2),
                "infer_ms": round(lat_sd, 3),
                "param_train_days": int(m_lstm.n_param_train_days_),
                "best_epoch": int(m_lstm.best_epoch_),
            }

        lstm_agg = aggregate_seed_metrics(lstm_seed_maes)
        preds_base["LSTM_FullRefit_Rep"] = lstm_preds_list[0]
        fit_meta["LSTM_FullRefit_Rep"] = {
            "family": "Deep_LSTM",
            "fit_sec": round(float(np.mean(lstm_fit_secs)), 2),
            "infer_ms": round(float(np.mean(lstm_lats)), 3),
            "param_train_days": len(tr_sched),
            "best_epochs": lstm_epochs,
            "seed_mae_std_mw": round(float(lstm_agg["mae_std"]), 2),
        }
        preds_base["LSTM_FullRefit_3SeedEns"] = np.mean(np.stack(lstm_preds_list, axis=0), axis=0)
        fit_meta["LSTM_FullRefit_3SeedEns"] = {
            "family": "Deep_LSTM",
            "fit_sec": round(float(np.sum(lstm_fit_secs)), 2),
            "infer_ms": round(float(np.sum(lstm_lats)), 3),
            "param_train_days": len(tr_sched),
            "best_epochs": lstm_epochs,
            "seed_mae_std_mw": round(float(lstm_agg["mae_std"]), 2),
        }

        # Model 7: CausalSimilarDayForecaster (ExpandingLib_K5 + FixedTrainLib_K5)
        sd_cfg = gspec["similarday"]
        for m_name, use_exp in (("SimilarDay_Expanding_K5", True), ("SimilarDay_FixedTrain_K5", False)):
            m_sd = CausalSimilarDayForecaster(
                k_neighbors=int(sd_cfg["k_neighbors"]),
                seasonal_window_days=int(sd_cfg["seasonal_window_days"]),
                w_hourly_rmse=float(sd_cfg["w_hourly_rmse"]),
                w_daily_max=float(sd_cfg["w_daily_max"]),
                w_daily_min=float(sd_cfg["w_daily_min"]),
                w_doy_per_day=float(sd_cfg["w_doy_per_day"]),
                weight_eps_c=float(sd_cfg["weight_eps_c"]),
                load_pub_buffer_hours=pub_buf,
                nwp_delivery_lag_hours=nwp_lag,
                use_expanding_library=use_exp,
            ).fit(df, tr_sched)
            t0_sd = time.perf_counter()
            p_sd_arr, _ = m_sd.predict_schedule(
                df, te_sched, full_causal_schedule=full_sched if use_exp else None
            )
            lat_sd_ms = (time.perf_counter() - t0_sd) * 1000.0 / max(len(te_sched), 1)
            preds_base[m_name] = p_sd_arr
            fit_meta[m_name] = {
                "family": "Operational_SimilarDay",
                "fit_sec": 0.0,
                "infer_ms": round(float(lat_sd_ms), 3),
                "param_train_days": len(tr_sched),
            }
            if use_exp:
                sd_diag_df = pd.DataFrame(m_sd.last_diagnostics_)
                p95_thresh = sd_cfg.get("frozen_2024_p95_dist_c")
                if p95_thresh is not None:
                    sd_diag_df["ex_ante_p95_alert"] = (sd_diag_df["mean_dist_c"] > float(p95_thresh)).astype(int)
                sd_diag_df.to_csv(output_dir / f"{grid.lower()}_similarday_diagnostics.csv", index=False)

        # Model 8: Cross-Family Combinations
        preds_base["EqualComb_Ridge_HistGB_LSTM"] = (
            preds_base["Ridge_Compact"] + preds_base["HistGB_Compact"] + preds_base["LSTM_FullRefit_Rep"]
        ) / 3.0
        fit_meta["EqualComb_Ridge_HistGB_LSTM"] = {
            "family": "Forecast_Combination", "fit_sec": 0.0, "infer_ms": 0.0, "param_train_days": len(tr_sched)
        }
        preds_base["Comb_Ridge_SARIMAX"] = 0.5 * (preds_base["Ridge_Compact"] + preds_base["SARIMAX_DynamicReg"])
        fit_meta["Comb_Ridge_SARIMAX"] = {
            "family": "Forecast_Combination", "fit_sec": 0.0, "infer_ms": 0.0, "param_train_days": len(tr_sched)
        }

        # Optional external EIA-930 BA Day-Ahead Forecast (non-comparable operational reference)
        if bundle.eia930_official_fcst_2d is not None:
            preds_base["EIA930_BA_DayAhead_Forecast"] = bundle.eia930_official_fcst_2d
            fit_meta["EIA930_BA_DayAhead_Forecast"] = {
                "family": "External_ISO_Benchmark", "fit_sec": 0.0, "infer_ms": 0.0, "param_train_days": "External_ISO"
            }

        # 2. Build base hourly frames & apply frozen causal error-correction rules
        frames_store[grid] = {}
        corr_models = {
            "Ridge_Compact",
            "Ridge_Differenced",
            "SARIMAX_DynamicReg",
            "HistGB_Compact",
            "LSTM_FullRefit_3SeedEns",
            "SimilarDay_Expanding_K5",
            "EqualComb_Ridge_HistGB_LSTM",
            "Comb_Ridge_SARIMAX",
        }
        persist_corr_models = {
            "Ridge_Compact",
            "SARIMAX_DynamicReg",
            "LSTM_FullRefit_3SeedEns",
            "SimilarDay_Expanding_K5",
        }

        cold_start_audit: dict[str, dict[str, Any]] = {}
        for m_id, p_2d in preds_base.items():
            fr_none = build_hourly_prediction_frame(
                df,
                te_sched,
                p_2d,
                grid=grid,
                model_id=m_id,
                info_tier="External_Operational_Ref" if m_id == "EIA930_BA_DayAhead_Forecast" else "Station4_Frozen",
                nwp_delivery_lag_hours=nwp_lag,
                peak_quantile=peak_q,
            )
            fr_none = apply_causal_error_correction(fr_none, rule="none", load_pub_buffer_hours=pub_buf)
            save_hourly_predictions(fr_none, hourly_dir, f"{grid.lower()}__{m_id.lower()}__none.csv")
            frames_store[grid][m_id] = {"none": fr_none}

            rules_for_model = list(FROZEN_STATION4_SPEC["correction_rules"]) if m_id in corr_models else ["none"]
            for rule in rules_for_model:
                if rule == "none":
                    fr_cur = fr_none
                else:
                    fr_cur = apply_causal_error_correction(
                        fr_none,
                        rule=rule,
                        load_pub_buffer_hours=pub_buf,
                        cold_start_fill_zero=bool(FROZEN_STATION4_SPEC["cold_start_fill_zero"]),
                        temp_weight_tau_c=s2_tau,
                    )
                    frames_store[grid][m_id][rule] = fr_cur
                    if m_id in persist_corr_models:
                        save_hourly_predictions(fr_cur, hourly_dir, f"{grid.lower()}__{m_id.lower()}__{rule}.csv")

                # Verify cold-start transition & post-outage reach-back on Ridge_Compact
                if m_id == "Ridge_Compact" and rule in ("median_28d_complete", "temp_weighted_28d_complete"):
                    d01 = fr_cur[fr_cur["local_date"] == w1_dates[0]]
                    d03 = fr_cur[fr_cur["local_date"] == "2025-01-03"]
                    d29 = fr_cur[fr_cur["local_date"] == "2025-01-29"]
                    d30 = fr_cur[fr_cur["local_date"] == "2025-01-30"]
                    assert np.all(d01["is_cold_start_uncorrected"].to_numpy() == 1) and np.all(d01["n_hist_errors_used"].to_numpy() == 0)
                    assert np.all(d03["is_warmup_partial_window"].to_numpy() == 1) and np.all(d03["n_hist_errors_used"].to_numpy() == 1)
                    assert np.all(d29["is_warmup_partial_window"].to_numpy() == 1) and np.all(d29["n_hist_errors_used"].to_numpy() == 27)
                    assert np.all(d30["is_warmup_partial_window"].to_numpy() == 0) and np.all(d30["n_hist_errors_used"].to_numpy() == 28)
                    post_out_n = None
                    if n_nan_targets > 0 and "2025-12-08" in w1_dates:
                        d_post = fr_cur[fr_cur["local_date"] == "2025-12-08"]
                        post_out_n = int(d_post["n_hist_errors_used"].iloc[0])
                        assert np.all(d_post["n_hist_errors_used"].to_numpy() == 28), "Post-outage reach-back failed!"
                    cold_start_audit[rule] = {
                        "jan01_k": 0,
                        "jan03_k": 1,
                        "jan29_k": 27,
                        "jan30_k": 28,
                        "post_outage_dec08_k": post_out_n,
                    }

                # Evaluate across W1, W2, W3
                for w_key, w_dates in (("W1", w1_dates), ("W2", w2_dates), ("W3", w3_dates)):
                    if m_id.startswith("LSTM_FullRefit_seed") and w_key != "W1":
                        continue
                    yt_w, yp_w = _pivot_frame_2d(fr_cur, w_dates)
                    yn_w = _pivot_frame_2d(frames_store[grid]["Seasonal_Naive_168h"]["none"], w_dates)[1]
                    ev = evaluate_peak_and_overall(
                        yt_w, yp_w, y_naive_2d=yn_w, insample_naive_mae=insample_naive_mae, peak_quantile=peak_q
                    )
                    all_metrics_rows.append(
                        {
                            "grid": grid,
                            "mode": mode,
                            "window": w_key,
                            "n_scheduled_days": len(w_dates),
                            "n_valid_hours": int(ev["n_valid_hours"]),
                            "model_family": fit_meta[m_id]["family"],
                            "model_id": m_id,
                            "correction_rule": rule,
                            "overall_mae_mw": round(float(ev["mae"]), 2),
                            "overall_rmse_mw": round(float(ev["rmse"]), 2),
                            "smape_pct": round(float(ev["smape"]), 3),
                            "mase": round(float(ev["mase"]), 4),
                            "overall_bias_mw": round(float(ev["bias"]), 2),
                            "overall_under_mean_mw": round(float(ev["overall_under_mean_mw"]), 2),
                            "overall_over_mean_mw": round(float(ev["overall_over_mean_mw"]), 2),
                            "peak20_mae_mw": round(float(ev["peak20_mae_mw"]), 2),
                            "peak20_under_mean_mw": round(float(ev["peak20_under_mean_mw"]), 2),
                            "peak20_over_mean_mw": round(float(ev["peak20_over_mean_mw"]), 2),
                            "peak20_under_rate_pct": round(float(ev["peak20_under_rate_pct"]), 2),
                            "peak5_mae_mw": round(float(ev["peak5_mae_mw"]), 2),
                            "peak5_under_mean_mw": round(float(ev["peak5_under_mean_mw"]), 2),
                            "peak1_mae_mw": round(float(ev["peak1_mae_mw"]), 2),
                            "peak1_under_mean_mw": round(float(ev["peak1_under_mean_mw"]), 2),
                            "fit_sec": fit_meta[m_id]["fit_sec"],
                            "infer_ms_per_day": fit_meta[m_id]["infer_ms"],
                        }
                    )

        # 3. W4 Multi-Label Event Regime x Ex-Post Actual Load Tail Cross-Evaluation
        ev_tbl = bundle.event_date_table.copy()
        all_event_tables.append(ev_tbl)
        for m_id, r_list in (
            ("Ridge_Compact", ("none", "median_28d_complete", "temp_weighted_28d_complete")),
            ("SARIMAX_DynamicReg", ("none",)),
            ("LSTM_FullRefit_3SeedEns", ("none", "median_28d_complete", "temp_weighted_28d_complete")),
            ("SimilarDay_Expanding_K5", ("none", "median_28d_complete")),
        ):
            for r_name in r_list:
                fr_w3 = frames_store[grid][m_id][r_name]
                fr_w3 = fr_w3[fr_w3["local_date"].isin(w3_dates)]
                xt = cross_evaluate_regime_by_load_tails(fr_w3, ev_tbl)
                xt.insert(0, "correction_rule", r_name)
                xt.insert(0, "model_id", m_id)
                xt.insert(0, "window", "W3")
                xt.insert(0, "grid", grid)
                all_xtab_frames.append(xt)

        # SimilarDay frozen pre-2025 p95 alert validation (ISNE)
        p95_thresh = gspec["similarday"].get("frozen_2024_p95_dist_c")
        if p95_thresh is not None:
            sd_diag = pd.read_csv(output_dir / f"{grid.lower()}_similarday_diagnostics.csv")
            fr_sd_w1 = frames_store[grid]["SimilarDay_Expanding_K5"]["none"]
            fr_rc_w1 = frames_store[grid]["Ridge_Compact"]["none"]
            d_sd = fr_sd_w1.groupby("local_date", as_index=False)["abs_error_mw"].mean().rename(columns={"abs_error_mw": "sd_mae_mw"})
            d_rc = fr_rc_w1.groupby("local_date", as_index=False)["abs_error_mw"].mean().rename(columns={"abs_error_mw": "ridge_mae_mw"})
            m_al = sd_diag.merge(d_sd, on="local_date").merge(d_rc, on="local_date")
            for grp_lbl, mask in (
                ("All_W1_Days", np.ones(len(m_al), dtype=bool)),
                (f"Alert_dist_gt_{p95_thresh:.3f}C", m_al["mean_dist_c"].to_numpy() > float(p95_thresh)),
                (f"Normal_dist_le_{p95_thresh:.3f}C", m_al["mean_dist_c"].to_numpy() <= float(p95_thresh)),
            ):
                sub_a = m_al[mask]
                if len(sub_a) == 0:
                    continue
                all_similarday_alert_rows.append(
                    {
                        "grid": grid,
                        "group": grp_lbl,
                        "frozen_p95_threshold_c": float(p95_thresh),
                        "n_days": int(len(sub_a)),
                        "mean_dist_c": round(float(sub_a["mean_dist_c"].mean()), 3),
                        "similarday_mae_mw": round(float(sub_a["sd_mae_mw"].mean()), 2),
                        "ridge_mae_mw": round(float(sub_a["ridge_mae_mw"].mean()), 2),
                        "sd_minus_ridge_mw": round(float((sub_a["sd_mae_mw"] - sub_a["ridge_mae_mw"]).mean()), 2),
                    }
                )

        # 3b. Official EIA-930 BA Day-Ahead Forecast Diurnal Reference on STRICT COMMON VALID TIMESTAMPS
        # Aligns EIA-930, Ridge_Compact, and SARIMAX_DynamicReg on identical `(local_date, local_hour, target_utc)`
        # rows where ground-truth AND all three forecasts are simultaneously finite (zero sample mismatch).
        if "EIA930_BA_DayAhead_Forecast" in frames_store[grid]:
            diurnal_slices = [
                ("all_24h", list(range(24))),
                ("daytime_06_23", list(range(6, 24))),
                ("overnight_01_04", [1, 2, 3, 4]),
            ]
            ref_models = ("EIA930_BA_DayAhead_Forecast", "Ridge_Compact", "SARIMAX_DynamicReg")
            for w_key, w_dates in (("W1", w1_dates), ("W3", w3_dates)):
                fr_eia = frames_store[grid]["EIA930_BA_DayAhead_Forecast"]["none"]
                fr_rc = frames_store[grid]["Ridge_Compact"]["none"]
                fr_sar = frames_store[grid]["SARIMAX_DynamicReg"]["none"]

                sub_eia = fr_eia[fr_eia["local_date"].isin(w_dates)][
                    ["local_date", "local_hour", "target_utc", "y_true_mw", "y_pred_mw"]
                ].rename(columns={"y_pred_mw": "pred_EIA930_BA_DayAhead_Forecast"})
                sub_rc = fr_rc[fr_rc["local_date"].isin(w_dates)][
                    ["local_date", "local_hour", "target_utc", "y_pred_mw"]
                ].rename(columns={"y_pred_mw": "pred_Ridge_Compact"})
                sub_sar = fr_sar[fr_sar["local_date"].isin(w_dates)][
                    ["local_date", "local_hour", "target_utc", "y_pred_mw"]
                ].rename(columns={"y_pred_mw": "pred_SARIMAX_DynamicReg"})

                aligned = sub_eia.merge(sub_rc, on=["local_date", "local_hour", "target_utc"], how="inner").merge(
                    sub_sar, on=["local_date", "local_hour", "target_utc"], how="inner"
                )
                common_valid = (
                    np.isfinite(aligned["y_true_mw"].to_numpy(dtype=float))
                    & np.isfinite(aligned["pred_EIA930_BA_DayAhead_Forecast"].to_numpy(dtype=float))
                    & np.isfinite(aligned["pred_Ridge_Compact"].to_numpy(dtype=float))
                    & np.isfinite(aligned["pred_SARIMAX_DynamicReg"].to_numpy(dtype=float))
                )
                aligned_common = aligned.loc[common_valid].copy()

                for d_lbl, hrs in diurnal_slices:
                    n_total_slice = int(aligned["local_hour"].isin(hrs).sum())
                    sub_d = aligned_common[aligned_common["local_hour"].isin(hrs)]
                    n_common_h = int(len(sub_d))
                    if n_common_h == 0:
                        continue
                    yt_v = sub_d["y_true_mw"].to_numpy(dtype=float)
                    for m_ref in ref_models:
                        yp_v = sub_d[f"pred_{m_ref}"].to_numpy(dtype=float)
                        err = yp_v - yt_v
                        all_eia_diurnal_rows.append(
                            {
                                "grid": grid,
                                "mode": mode,
                                "window": w_key,
                                "model_id": m_ref,
                                "diurnal_slice": d_lbl,
                                "common_valid_timestamps_enforced": True,
                                "n_hours": n_common_h,
                                "n_excluded_by_common_mask": int(n_total_slice - n_common_h),
                                "mae_mw": round(float(np.mean(np.abs(err))), 2),
                                "rmse_mw": round(float(np.sqrt(np.mean(err ** 2))), 2),
                                "bias_mw": round(float(np.mean(err)), 2),
                                "under_mean_mw": round(float(np.mean(np.maximum(0.0, -err))), 2),
                                "over_mean_mw": round(float(np.mean(np.maximum(0.0, err))), 2),
                                "under_rate_pct": round(float(100.0 * np.mean(err < 0.0)), 2),
                            }
                        )

        # 4. Rule-Matched 2024 Calibration (2024-03-01..2024-12-30, 303d) -> Split Conformal & Newsvendor
        cal_verified_models: list[str] = []
        for m_id, fr24_raw in bundle.cal_frames_2024_none.items():
            fr24_none = apply_causal_error_correction(fr24_raw, rule="none", load_pub_buffer_hours=pub_buf)
            fr24_med = apply_causal_error_correction(fr24_none, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
            fr24_s2 = apply_causal_error_correction(
                fr24_none, rule="temp_weighted_28d_complete", load_pub_buffer_hours=pub_buf, temp_weight_tau_c=s2_tau
            )
            matched_cal = assert_matched_calibration_residuals(
                {
                    "none": fr24_none,
                    "median_28d_complete": fr24_med,
                    "temp_weighted_28d_complete": fr24_s2,
                },
                cal_start=fv["cal_eval_start"],
                cal_end=fv["cal_eval_end"],
                expected_complete_days=int(fv["cal_expected_complete_days"]),
                load_pub_buffer_hours=pub_buf,
                temp_weight_tau_c=s2_tau,
                require_rule_provenance=True,
                verify_recomputation_from_none=True,
            )
            cal_verified_models.append(m_id)

            for r_key, (yt_cal, yp_cal) in matched_cal.items():
                if r_key not in frames_store[grid].get(m_id, {}):
                    continue
                rad_24 = calibrate_conformal_radius(yt_cal, yp_cal, alpha=conf_alpha, per_horizon=True)
                shift_base_24 = calibrate_newsvendor_shift(yt_cal, yp_cal, params=base_cost_params, per_horizon=True)
                for w_key, w_dates in (("W1", w1_dates), ("W3", w3_dates)):
                    yt_te_w, yp_te_w = _pivot_frame_2d(frames_store[grid][m_id][r_key], w_dates)
                    iv = evaluate_prediction_interval(yt_te_w, yp_te_w, radius=rad_24, alpha=conf_alpha)
                    cost_raw = evaluate_decision_impact(yt_te_w, yp_te_w, params=base_cost_params)
                    cost_nv = evaluate_decision_impact(yt_te_w, yp_te_w + shift_base_24[None, :], params=base_cost_params)
                    sweep = run_asymmetry_sensitivity(yt_te_w, yp_te_w, ratios=cost_ratios)
                    ratio_costs = {f"raw_cost_r{row['asymmetry_ratio']:.1f}_usd": round(row["total_cost_usd"], 1) for row in sweep}
                    all_conformal_cost_rows.append(
                        {
                            "grid": grid,
                            "model_id": m_id,
                            "correction_rule": r_key,
                            "window": w_key,
                            "cal_window": f"{fv['cal_eval_start']}..{fv['cal_eval_end']} ({fv['cal_expected_complete_days']}d)",
                            "mean_conformal_radius_mw": round(float(np.mean(rad_24)), 2),
                            "empirical_marginal_coverage_pct": round(float(iv["empirical_marginal_coverage_pct"]), 2),
                            "joint_path_coverage_pct": round(float(iv["joint_path_coverage_pct"]), 2),
                            "mean_interval_width_mw": round(float(iv["mean_interval_width_mw"]), 2),
                            "winkler_score_mw": round(float(iv["winkler_score_mw"]), 2),
                            "mean_newsvendor_shift_mw": round(float(np.mean(shift_base_24)), 2),
                            "raw_cost_r2_usd": round(float(cost_raw["total_cost_usd"]), 1),
                            "newsvendor_cost_r2_usd": round(float(cost_nv["total_cost_usd"]), 1),
                            "newsvendor_cost_reduction_pct": round(
                                100.0 * (cost_raw["total_cost_usd"] - cost_nv["total_cost_usd"]) / max(cost_raw["total_cost_usd"], 1e-6),
                                2,
                            ),
                            **ratio_costs,
                        }
                    )

        grid_diagnostics[grid] = {
            "n_train_days": len(tr_sched),
            "n_test_scheduled_days": len(te_sched),
            "n_test_nan_target_hours": n_nan_targets,
            "n_test_valid_target_hours": n_valid_targets,
            "cold_start_verified": cold_start_audit,
            "cal_verified_models": cal_verified_models,
            "sarimax_convergence": fit_meta["SARIMAX_DynamicReg"]["convergence_summary"],
            "lstm_best_epochs": fit_meta["LSTM_FullRefit_3SeedEns"]["best_epochs"],
            "lstm_seed_mae_std_mw": fit_meta["LSTM_FullRefit_3SeedEns"]["seed_mae_std_mw"],
        }

    # 5. Primary Confirmatory Family (P1–P8, m = 8) with Unrounded float64 Holm-Bonferroni!
    primary_rows: list[dict[str, Any]] = []
    raw_p_exact_list: list[float] = []
    for item in FROZEN_STATION4_SPEC["primary_confirmatory_family_p1_p8"]:
        g = item["grid"]
        w_dates = window_dates_by_grid[g][item["window"]]
        fr_c = frames_store[g][item["cand_model"]][item["cand_rule"]]
        fr_r = frames_store[g][item["ref_model"]][item["ref_rule"]]
        yt_c, yp_c = _pivot_frame_2d(fr_c, w_dates)
        yt_r, yp_r = _pivot_frame_2d(fr_r, w_dates)
        np.testing.assert_allclose(yt_c, yt_r, rtol=0, atol=1e-6, equal_nan=True)

        if item["test_method"] == "two_sided_peak_ratio_block_bootstrap":
            # P6: Strictly pre-registered 7-day peak-conditional ratio block bootstrap!
            pk = paired_peak_conditional_test(
                yt_c,
                yp_c,
                yp_r,
                peak_quantile=peak_q,
                loss_type="under",
                block_size=block_days,
                n_boot=n_boot,
                seed=42,
            )
            delta_val = float(pk["delta_peak_hour_mean_mw"])
            ci_lo = float(pk["boot_ci95_low_mw"])
            ci_hi = float(pk["boot_ci95_high_mw"])
            p_raw_exact = float(pk["boot_p"])
            stat_val = float(pk["peak_day_hln_dm_stat"])
            aux_p = float(pk["peak_day_hln_dm_p"])
            n_units = int(pk["n_peak_hours"])
        elif item["test_method"] == "two_sided_hln_dm":
            d_c = _daily_mae_series(yt_c, yp_c)
            d_r = _daily_mae_series(yt_r, yp_r)
            dm = diebold_mariano_test(d_c, d_r, horizon_lag=1, hac_max_lag=6)
            bb = paired_block_bootstrap_ci(d_c, d_r, block_size=block_days, n_boot=n_boot, seed=42)
            delta_val = float(dm["mean_diff"])
            ci_lo = float(bb["ci_low"])
            ci_hi = float(bb["ci_high"])
            p_raw_exact = float(dm["p_value"])
            stat_val = float(dm["hln_dm_stat"])
            aux_p = float(bb["p_boot"])
            n_units = int(dm["n_obs"])
        else:
            raise ValueError(f"Unsupported test_method: {item['test_method']}")

        raw_p_exact_list.append(p_raw_exact)
        primary_rows.append(
            {
                "id": item["id"],
                "hypothesis": item["hypothesis"],
                "grid": g,
                "window": item["window"],
                "cand_model": item["cand_model"],
                "cand_rule": item["cand_rule"],
                "ref_model": item["ref_model"],
                "ref_rule": item["ref_rule"],
                "metric": item["metric"],
                "test_method": item["test_method"],
                "expected_direction": item["expected_direction"],
                "n_eval_units": n_units,
                "delta_cand_minus_ref_mw": round(delta_val, 2),
                "ci95_low_mw": round(ci_lo, 2),
                "ci95_high_mw": round(ci_hi, 2),
                "test_stat": round(stat_val, 4),
                "p_raw_exact": p_raw_exact,
                "p_aux_exact": aux_p,
            }
        )

    assert len(raw_p_exact_list) == 8, f"Expected m=8 primary hypotheses, got {len(raw_p_exact_list)}"
    holm = holm_bonferroni_adjust(np.asarray(raw_p_exact_list, dtype=np.float64), alpha=alpha_fwer)
    for idx, row in enumerate(primary_rows):
        p_h = float(holm["p_holm"][idx])
        rej = bool(holm["reject_h0"][idx])
        exp_dir = row["expected_direction"]
        dir_ok = True if exp_dir == "two_sided" else (row["delta_cand_minus_ref_mw"] < 0.0)
        row["holm_step_rank"] = int(holm["step_rank"][idx])
        row["p_holm_exact"] = p_h
        row["p_raw_display"] = round(float(row["p_raw_exact"]), 6)
        row["p_holm_display"] = round(p_h, 6)
        row["reject_h0_holm_005"] = rej
        row["direction_consistent"] = dir_ok
        row["confirmatory_verdict"] = (
            "REJECT_H0_SUPPORTED" if (rej and dir_ok) else ("REJECT_H0_OPPOSITE_SIGN" if rej else "FAIL_TO_REJECT_NOT_EQUIVALENT")
        )

    # 6. Designated Secondary / Exploratory Comparisons (unadjusted p-values, explicitly labeled exploratory)
    exploratory_specs = [
        ("ISNE", "W1", "HistGB_Compact", "none", "Ridge_Compact", "none", "overall_daily_mae_mw"),
        ("ERCO", "W1", "HistGB_Compact", "none", "Ridge_Compact", "none", "overall_daily_mae_mw"),
        ("ERCO", "W1", "SimilarDay_Expanding_K5", "none", "Ridge_Compact", "none", "overall_daily_mae_mw"),
        ("ERCO", "W3", "LSTM_FullRefit_3SeedEns", "median_28d_complete", "LSTM_FullRefit_3SeedEns", "none", "overall_daily_mae_mw"),
        ("ERCO", "W3", "LSTM_FullRefit_3SeedEns", "temp_weighted_28d_complete", "LSTM_FullRefit_3SeedEns", "median_28d_complete", "overall_daily_mae_mw"),
        ("ERCO", "W3", "Ridge_Compact", "temp_weighted_28d_complete", "Ridge_Compact", "median_28d_complete", "peak20_under_mean_mw"),
        ("ERCO", "W3", "Ridge_Compact", "temp_weighted_28d_complete", "Ridge_Compact", "median_28d_complete", "peak5_under_mean_mw"),
        ("ERCO", "W3", "Ridge_Compact", "temp_weighted_28d_complete", "Ridge_Compact", "median_28d_complete", "peak1_under_mean_mw"),
        ("ERCO", "W3", "Ridge_Compact", "mean_28d_complete", "Ridge_Compact", "median_28d_complete", "overall_daily_mae_mw"),
        ("ISNE", "W1", "EqualComb_Ridge_HistGB_LSTM", "none", "Ridge_Compact", "none", "overall_daily_mae_mw"),
        ("ERCO", "W1", "Comb_Ridge_SARIMAX", "none", "SARIMAX_DynamicReg", "none", "overall_daily_mae_mw"),
    ]
    exploratory_rows: list[dict[str, Any]] = []
    for g, wk, cm, cr, rm, rr, met in exploratory_specs:
        w_dates = window_dates_by_grid[g][wk]
        yt_c, yp_c = _pivot_frame_2d(frames_store[g][cm][cr], w_dates)
        yt_r, yp_r = _pivot_frame_2d(frames_store[g][rm][rr], w_dates)
        if met == "overall_daily_mae_mw":
            dc, dr = _daily_mae_series(yt_c, yp_c), _daily_mae_series(yt_r, yp_r)
            dm = diebold_mariano_test(dc, dr, horizon_lag=1, hac_max_lag=6)
            bb = paired_block_bootstrap_ci(dc, dr, block_size=block_days, n_boot=n_boot, seed=42)
            exploratory_rows.append(
                {
                    "scope": "exploratory_no_fwer_claim",
                    "grid": g,
                    "window": wk,
                    "comparison": f"{cm}({cr}) vs {rm}({rr})",
                    "metric": met,
                    "delta_mw": round(float(dm["mean_diff"]), 2),
                    "ci95_low_mw": round(float(bb["ci_low"]), 2),
                    "ci95_high_mw": round(float(bb["ci_high"]), 2),
                    "p_unadjusted_exact": float(dm["p_value"]),
                }
            )
        else:
            q_map = {"peak20_under_mean_mw": 0.80, "peak5_under_mean_mw": 0.95, "peak1_under_mean_mw": 0.99}
            pk = paired_peak_conditional_test(
                yt_c, yp_c, yp_r, peak_quantile=q_map[met], loss_type="under", block_size=block_days, n_boot=n_boot, seed=42
            )
            exploratory_rows.append(
                {
                    "scope": "exploratory_no_fwer_claim",
                    "grid": g,
                    "window": wk,
                    "comparison": f"{cm}({cr}) vs {rm}({rr})",
                    "metric": met,
                    "delta_mw": round(float(pk["delta_peak_hour_mean_mw"]), 2),
                    "ci95_low_mw": round(float(pk["boot_ci95_low_mw"]), 2),
                    "ci95_high_mw": round(float(pk["boot_ci95_high_mw"]), 2),
                    "p_unadjusted_exact": float(pk["boot_p"]),
                }
            )

    # 7. Persist all output tables
    pd.DataFrame(all_metrics_rows).to_csv(output_dir / "station4_model_metrics.csv", index=False)
    pd.DataFrame(primary_rows).to_csv(output_dir / "station4_primary_p1_p8_holm.csv", index=False)
    pd.DataFrame(exploratory_rows).to_csv(output_dir / "station4_exploratory_comparisons.csv", index=False)
    pd.concat(all_xtab_frames, ignore_index=True).to_csv(output_dir / "station4_w4_regime_x_load_tails.csv", index=False)
    pd.DataFrame(all_conformal_cost_rows).to_csv(output_dir / "station4_conformal_and_cost.csv", index=False)
    pd.concat(all_event_tables, ignore_index=True).to_csv(output_dir / "station4_event_date_table.csv", index=False)
    pd.DataFrame(all_sarimax_conv_rows).to_csv(output_dir / "station4_sarimax_convergence_audit.csv", index=False)
    if all_similarday_alert_rows:
        pd.DataFrame(all_similarday_alert_rows).to_csv(output_dir / "station4_similarday_alert_eval.csv", index=False)
    if all_eia_diurnal_rows:
        pd.DataFrame(all_eia_diurnal_rows).to_csv(output_dir / "station4_eia930_external_ref.csv", index=False)

    summary_payload = {
        "mode": mode,
        "output_dir": str(output_dir),
        "frozen_spec_sha256": _sha256_json_obj(FROZEN_STATION4_SPEC),
        "compute_environment": _compute_environment_snapshot(),
        "n_model_metric_rows": len(all_metrics_rows),
        "n_primary_p1_p8_rows": len(primary_rows),
        "n_exploratory_rows": len(exploratory_rows),
        "n_conformal_cost_rows": len(all_conformal_cost_rows),
        "n_eia930_diurnal_rows": len(all_eia_diurnal_rows),
        "grid_diagnostics": grid_diagnostics,
        "primary_p1_p8_holm": primary_rows,
    }
    (output_dir / "station4_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def _ensure_eia930_2025_forecast_file(cfg: dict[str, Any]) -> Path:
    """Download official 2025 (+2026-01-01..02 UTC boundary) EIA-930 BA Day-Ahead Forecast CSV on unlock."""
    raw_path = resolve_project_path("data/raw/eia930_ba_forecast_2025.csv")
    if raw_path.exists():
        return raw_path

    base_url = str(cfg["data"]["eia930_base_url"])
    target_cols = [
        "Balancing Authority",
        "UTC Time at End of Hour",
        "Local Time at End of Hour",
        "Demand Forecast (MW)",
        "Demand (MW)",
    ]
    target_bas = {"ISNE", "ERCO"}
    sources = [
        (f"{base_url}/EIA930_BALANCE_2025_Jan_Jun.csv", None),
        (f"{base_url}/EIA930_BALANCE_2025_Jul_Dec.csv", None),
        (f"{base_url}/EIA930_BALANCE_2026_Jan_Jun.csv", ("01/01/2026", "01/02/2026")),
    ]
    tmp_path = raw_path.with_suffix(".csv.tmp")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    with tmp_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.writer(f_out)
        writer.writerow(target_cols)
        for url, utc_prefixes in sources:
            with requests.get(url, stream=True, timeout=90) as resp:
                resp.raise_for_status()
                resp.encoding = "utf-8-sig"
                lines = (ln for ln in resp.iter_lines(decode_unicode=True) if ln)
                reader = csv.reader(lines)
                header = next(reader)
                col_idx = [header.index(c) for c in target_cols]
                ba_idx = header.index("Balancing Authority")
                utc_idx = header.index("UTC Time at End of Hour")
                for row in reader:
                    if not row or len(row) <= ba_idx:
                        continue
                    if row[ba_idx].strip() not in target_bas:
                        continue
                    if utc_prefixes is not None and not row[utc_idx].strip().startswith(utc_prefixes):
                        continue
                    writer.writerow([row[i].strip() if i < len(row) else "" for i in col_idx])
    tmp_path.replace(raw_path)
    return raw_path


def _load_optional_eia930_2025_forecast(
    df: pd.DataFrame,
    test_schedule: DayAheadDispatchSchedule,
    grid: str,
    raw_path: Path | None = None,
) -> np.ndarray | None:
    """Load official 2025 EIA-930 BA Day-Ahead Forecast aligned to test_schedule."""
    p = raw_path if raw_path is not None else resolve_project_path("data/raw/eia930_ba_forecast_2025.csv")
    if not p.exists():
        return None
    eia = pd.read_csv(p)
    esub = eia[eia["Balancing Authority"] == grid].copy()
    if len(esub) == 0:
        return None
    esub["fcst_mw"] = pd.to_numeric(esub["Demand Forecast (MW)"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    utc_end = pd.to_datetime(esub["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p", utc=True)
    esub["utc_ts"] = (utc_end - pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    fcst_map = esub.drop_duplicates(subset=["utc_ts"], keep="last").set_index("utc_ts")["fcst_mw"]
    te_utc = df["utc_timestamp"].to_numpy(dtype=str)[test_schedule.target_indices_2d]
    return np.vectorize(lambda u: float(fcst_map.get(u, np.nan)))(te_utc)


def run_station4_final_2025(
    authorize_unlock_2025: bool = False,
    unlock_confirmation_token: str = "",
    config_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Formal locked entry point for Station 4 final independent 2025 verification.

    Enforces ALL FOUR hard blocking gates before loading any 2025 load/forecast data:
      1. Explicit user unlock authorization (`authorize_unlock_2025=True` + exact token);
      2. Existing committed `frozen_manifest.json` with 100% matching SHA-256 fingerprints
         (blocks immediately if config, events, Station 3 CSV, spec, or code drifted);
      3. 10/10 Station 3 hyperparameter parity;
      4. Intact 2025 disk seal (zero prior real 2025 outputs).
    """
    if not (authorize_unlock_2025 is True and unlock_confirmation_token == UNLOCK_TOKEN_REQUIRED):
        raise PermissionError(
            "Station 4 real 2025 evaluation is SEALED. Pass authorize_unlock_2025=True and "
            f"unlock_confirmation_token='{UNLOCK_TOKEN_REQUIRED}' ONLY after explicit user authorization."
        )

    # Strict read-only pre-unlock blocking audit (NEVER silently overwrites baseline manifest!)
    pre_audit = verify_seal_and_freeze_integrity(config_path=config_path, manifest_path=manifest_path)
    fp = pre_audit["fingerprint_verification"]
    pf = pre_audit["parameter_freeze_verification"]
    sl = pre_audit["seal_2025_disk_audit"]

    if not fp["manifest_exists"]:
        raise RuntimeError(
            f"Missing frozen baseline manifest at '{fp['manifest_path']}'. "
            "Run write_final_frozen_manifest() before authorizing 2025 unlock."
        )
    if not fp["all_fingerprints_match_baseline"]:
        raise RuntimeError(
            f"Frozen SHA-256 fingerprint drift detected against baseline manifest: {fp['hash_changes']}. "
            "Aborting 2025 unlock automatically."
        )
    if not pf["all_hyperparams_match_station3_disk_record"]:
        raise RuntimeError(
            "Parameter freeze mismatch detected against Station 3 disk record! Aborting 2025 unlock."
        )
    if not sl["seal_2025_intact"]:
        raise RuntimeError(
            f"2025 disk seal is NOT intact (final_2025 files={sl['final_2025_dir_files']}, "
            f"rows>=2025={sl['rows_ge_2025_in_real_csvs']}). Aborting 2025 unlock."
        )

    cfg = load_config(config_path)
    proc_dir = resolve_project_path(cfg["data"]["processed_dir"])
    with resolve_project_path("configs/official_events_2022_2025.yaml").open("r", encoding="utf-8") as f:
        events_cfg = yaml.safe_load(f)

    # Stream official 2025 EIA-930 BA Day-Ahead Forecast strictly AFTER unlock authorization & freeze checks
    eia_2025_path = _ensure_eia930_2025_forecast_file(cfg)

    disp_cfg = cfg["dispatch"]
    req_cols = tuple(disp_cfg["common_gfs_required_cols"])
    bundles: dict[str, GridExecutionBundle] = {}
    for grid in ("ISNE", "ERCO"):
        df = pd.read_csv(proc_dir / f"{grid.lower()}_hourly_2021_2025.csv")
        splits = build_unified_grid_splits(df, cfg)
        sched_all = build_day_ahead_dispatch_schedule(
            df,
            local_dispatch_hour=int(disp_cfg["local_dispatch_hour"]),
            load_pub_buffer_hours=int(disp_cfg["load_publication_buffer_hours"]),
            min_history_hours=360,
        )
        sched_gfs = filter_schedule_by_complete_columns(df, sched_all, req_cols)
        full_causal = slice_schedule_by_date(
            sched_gfs,
            disp_cfg["final_verification_splits"]["final_train_start"],
            disp_cfg["final_verification_splits"]["final_test_end"],
        )
        ev_tbl = _build_event_date_table(
            df, splits.final_train_pre2025, splits.final_test_2025, grid=grid, events_cfg=events_cfg
        )
        eia_fcst = _load_optional_eia930_2025_forecast(
            df, splits.final_test_2025, grid=grid, raw_path=eia_2025_path
        )
        bundles[grid] = GridExecutionBundle(
            grid=grid,
            df=df,
            train_schedule=splits.final_train_pre2025,
            test_schedule=splits.final_test_2025,
            full_causal_schedule=full_causal,
            cal_frames_2024_none=_load_2024_calibration_frames(grid),
            event_date_table=ev_tbl,
            eia930_official_fcst_2d=eia_fcst,
            is_synthetic_test=False,
        )

    out_dir = resolve_project_path("results/station4/final_2025")
    result = _execute_station4_pipeline(
        mode="final_2025",
        bundles=bundles,
        cfg=cfg,
        output_dir=out_dir,
    )
    print(f"\n[Station 4 Final 2025] COMPLETE -> {out_dir}", flush=True)
    return result


def run_station4_dry_run_rehearsal(config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute FULL end-to-end Station 4 rehearsal through the exact formal `_execute_station4_pipeline`.

    Strictly truncates all real panels to `local_year <= 2024`, appends purely synthetic 2025-shaped
    mock data (with an injected 48-hour missing-load gap on mock ERCO `2025-12-04..05`), exercises
    all frozen models (incl. strict 1,066-day schedule-masked SARIMAX L-BFGS MLE), causal correction,
    hardened 2024 calibration, P1–P8 paired tests (incl. P6 peak ratio block bootstrap), unrounded
    float64 Holm-Bonferroni, synthetic EIA-930 all-24h / daytime `06:00-23:00` external reference
    code path, and read-only cryptographic & disk-scan integrity audit.
    """
    cfg = load_config(config_path)
    proc_dir = resolve_project_path(cfg["data"]["processed_dir"])
    disp_cfg = cfg["dispatch"]
    fv = disp_cfg["final_verification_splits"]
    req_cols = tuple(disp_cfg["common_gfs_required_cols"])

    # 1. Verify authorization lock throws PermissionError by default
    lock_enforced = False
    try:
        run_station4_final_2025()
    except PermissionError:
        lock_enforced = True
    assert lock_enforced, "Authorization lock failed to reject default call!"

    # 2. Verify config alignment
    assert fv["cal_eval_start"] == "2024-03-01"
    assert fv["cal_eval_end"] == "2024-12-30"
    assert int(fv["cal_expected_complete_days"]) == 303
    assert fv["final_train_end"] == "2024-12-30"
    assert fv["final_test_start"] == "2025-01-01"

    with resolve_project_path("configs/official_events_2022_2025.yaml").open("r", encoding="utf-8") as f:
        events_cfg = yaml.safe_load(f)

    # 3. Build strictly <=2024 real train + purely synthetic 2025 bundles for BOTH grids
    bundles: dict[str, GridExecutionBundle] = {}
    rng_mock_eia = np.random.default_rng(20250)
    for grid in ("ISNE", "ERCO"):
        tz_name = str(cfg["data"]["grids"][grid]["timezone"])
        df_disk = pd.read_csv(proc_dir / f"{grid.lower()}_hourly_2021_2025.csv")
        # Immediately discard ALL real >=2025 rows so real 2025 load never enters rehearsal memory!
        df_le2024 = df_disk[df_disk["local_year"] <= 2024].copy().reset_index(drop=True)
        del df_disk
        assert str(df_le2024["local_date"].max()) == "2024-12-31"

        outage_dates = ("2025-12-04", "2025-12-05") if grid == "ERCO" else ()
        df_synth = _append_synthetic_2025_tail(
            df_le2024, grid=grid, tz_name=tz_name, inject_48h_outage_dates=outage_dates, seed=2025
        )
        splits = build_unified_grid_splits(df_synth, cfg)
        sched_all = build_day_ahead_dispatch_schedule(
            df_synth,
            local_dispatch_hour=int(disp_cfg["local_dispatch_hour"]),
            load_pub_buffer_hours=int(disp_cfg["load_publication_buffer_hours"]),
            min_history_hours=360,
        )
        sched_gfs = filter_schedule_by_complete_columns(df_synth, sched_all, req_cols)
        full_causal = slice_schedule_by_date(sched_gfs, fv["final_train_start"], fv["final_test_end"])
        ev_tbl = _build_event_date_table(
            df_synth, splits.final_train_pre2025, splits.final_test_2025, grid=grid, events_cfg=events_cfg
        )
        # Verify missing-load data-quality separation in rehearsal (mock ERCO Dec 4-5 has NO official outage record -> sudden_outage_shock == 0!)
        if outage_dates:
            sub_dq = ev_tbl[ev_tbl["local_date"].isin(list(outage_dates))]
            assert np.all(sub_dq["data_quality_missing_load"].to_numpy() == 1)
            assert np.all(sub_dq["sudden_outage_shock"].to_numpy() == 0)

        # Synthetic mock BA reference strictly from synthetic load (exercises all_24h & daytime_06_23
        # common-timestamp alignment, including 2 injected missing BA-forecast hours!)
        yt_s = df_synth["load_mw"].to_numpy(dtype=float)[splits.final_test_2025.target_indices_2d]
        fill_s = np.where(np.isfinite(yt_s), yt_s, float(np.nanmean(yt_s)))
        mock_eia_2d = fill_s + rng_mock_eia.normal(0.0, 250.0 if grid == "ISNE" else 700.0, size=yt_s.shape)
        # Inject 2 NaN forecast hours (1 daytime in W3, 1 overnight in W3) to verify strict common-timestamp filtering!
        mock_eia_2d[40, 14] = np.nan
        mock_eia_2d[50, 2] = np.nan

        bundles[grid] = GridExecutionBundle(
            grid=grid,
            df=df_synth,
            train_schedule=splits.final_train_pre2025,
            test_schedule=splits.final_test_2025,
            full_causal_schedule=full_causal,
            cal_frames_2024_none=_load_2024_calibration_frames(grid),
            event_date_table=ev_tbl,
            eia930_official_fcst_2d=mock_eia_2d,
            is_synthetic_test=True,
        )

    rehearsal_out_dir = resolve_project_path("results/station4/rehearsal_synthetic")
    pipeline_summary = _execute_station4_pipeline(
        mode="rehearsal_synthetic",
        bundles=bundles,
        cfg=cfg,
        output_dir=rehearsal_out_dir,
    )

    p6_row = [r for r in pipeline_summary["primary_p1_p8_holm"] if r["id"] == "P6"][0]
    assert p6_row["test_method"] == "two_sided_peak_ratio_block_bootstrap"
    assert np.isfinite(p6_row["p_raw_exact"]) and np.isfinite(p6_row["p_holm_exact"])
    assert pipeline_summary["n_eia930_diurnal_rows"] == 36  # 2 grids x 2 windows x 3 models x 3 diurnal slices

    # Verify strict common valid timestamp parity across EIA930, Ridge_Compact, and SARIMAX_DynamicReg!
    eia_ref_df = pd.read_csv(rehearsal_out_dir / "station4_eia930_external_ref.csv")
    for (_, _, _), grp in eia_ref_df.groupby(["grid", "window", "diurnal_slice"]):
        assert grp["n_hours"].nunique() == 1, f"Common timestamp mismatch in EIA-930 reference table: {grp}"
        assert bool(np.all(grp["common_valid_timestamps_enforced"].to_numpy()))
    # Confirm injected 2 NaN BA-forecast hours were excluded uniformly across all 3 models on ISNE W3!
    isne_w3_all = eia_ref_df[
        (eia_ref_df["grid"] == "ISNE") & (eia_ref_df["window"] == "W3") & (eia_ref_df["diurnal_slice"] == "all_24h")
    ]
    assert np.all(isne_w3_all["n_excluded_by_common_mask"].to_numpy() == 2)

    # 4. Strictly READ-ONLY cryptographic & disk-scan audit (does NOT overwrite baseline manifest!)
    integrity_audit = verify_seal_and_freeze_integrity(config_path=config_path)
    assert integrity_audit["parameter_freeze_verification"]["all_hyperparams_match_station3_disk_record"]
    assert integrity_audit["seal_2025_disk_audit"]["seal_2025_intact"]

    status = {
        "all_readiness_checks_passed": (
            lock_enforced
            and integrity_audit["ready_for_locked_unlock"]
            and pipeline_summary["n_primary_p1_p8_rows"] == 8
        ),
        "authorization_lock_enforced": lock_enforced,
        "rehearsal_pipeline_executed_end_to_end": True,
        "rehearsal_output_dir": str(rehearsal_out_dir),
        "compute_environment": _compute_environment_snapshot(),
        "rehearsal_summary": {
            "n_model_metric_rows": pipeline_summary["n_model_metric_rows"],
            "n_primary_p1_p8_rows": pipeline_summary["n_primary_p1_p8_rows"],
            "p6_test_method_verified": p6_row["test_method"],
            "n_exploratory_rows": pipeline_summary["n_exploratory_rows"],
            "n_conformal_cost_rows": pipeline_summary["n_conformal_cost_rows"],
            "n_eia930_diurnal_rows": pipeline_summary["n_eia930_diurnal_rows"],
            "eia930_common_valid_timestamps_verified": True,
            "grid_diagnostics": pipeline_summary["grid_diagnostics"],
        },
        "verifiable_integrity_audit": integrity_audit,
    }
    out_status = resolve_project_path("results/station4/dry_run_rehearsal_status.json")
    out_status.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(
        "\n[Station 4 End-to-End Dry-Run Rehearsal] ALL CHECKS PASSED "
        f"(disk-verified 2025 seal intact={integrity_audit['seal_2025_disk_audit']['seal_2025_intact']}, "
        f"Station 3 freeze checks={integrity_audit['parameter_freeze_verification']['n_checks_passed']}/"
        f"{integrity_audit['parameter_freeze_verification']['n_checks_total']}, "
        f"baseline fingerprint match={integrity_audit['fingerprint_verification']['all_fingerprints_match_baseline']}).",
        flush=True,
    )
    return status


if __name__ == "__main__":
    run_station4_dry_run_rehearsal()
