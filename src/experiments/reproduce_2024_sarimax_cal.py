"""Standalone reproducible generator & verifier for 2024 same-estimator masked-MLE SARIMAX calibration CSVs.

Reproduces:
  - `results/station3/hourly_predictions/isne__tierc_gfs_nonlinear__sarimax_strictmask_mle_2024.csv`
  - `results/station3/hourly_predictions/erco__tierc_gfs_nonlinear__sarimax_strictmask_mle_2024.csv`

Strictly fits `HourwiseSARIMAXForecaster` (`estimator_mode="mle"`, `mle_method="lbfgs"`,
`strict_schedule_mask=True`, `maxiter=250`) on `dev_train` (`2022-01-01..2023-12-31`, 723 GFS-valid
days) and predicts `dev_eval` (`2024-02-01..2024-12-31`, 333 non-DST days), using ONLY `local_year <= 2024`.
By default writes to a verification directory or checks SHA-256 parity against `frozen_manifest.json`
without overwriting V4-locked calibration files unless `--overwrite` is explicitly requested.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import resolve_project_path
from src.evaluation.hourly_diagnostics import (
    build_hourly_prediction_frame,
    evaluate_peak_and_overall,
    save_hourly_predictions,
)
from src.experiments.station4_final_2025 import FROZEN_STATION4_SPEC
from src.features.pipeline import AuxWeatherMode, WeatherFeatureSpec, WeatherInfoMode
from src.models.dhr_arima import HourwiseSARIMAXForecaster
from src.splits.rolling_origin import (
    build_day_ahead_dispatch_schedule,
    filter_schedule_by_complete_columns,
    slice_schedule_by_date,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def reproduce_2024_sarimax_calibration_files(
    output_dir: Path | None = None,
    allow_overwrite: bool = False,
    verify_against_frozen_manifest: bool = True,
) -> dict[str, Any]:
    """Fit strict-masked L-BFGS MLE SARIMAX on 2022-2023 dev_train and generate 2024 dev_eval CSVs."""
    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else resolve_project_path("results/station3/hourly_predictions")
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = resolve_project_path("results/station4/frozen_manifest.json")
    expected_hashes: dict[str, str] = {}
    if verify_against_frozen_manifest and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        digests = manifest.get("sha256_digests", {})
        expected_hashes = {
            "ISNE": digests.get("sarimax_2024_mle_cal_isne_sha256", ""),
            "ERCO": digests.get("sarimax_2024_mle_cal_erco_sha256", ""),
        }

    summary: dict[str, Any] = {}
    for grid in ("ISNE", "ERCO"):
        fn = f"{grid.lower()}__tierc_gfs_nonlinear__sarimax_strictmask_mle_2024.csv"
        out_path = target_dir / fn
        if out_path.exists() and not allow_overwrite:
            raise FileExistsError(
                f"Target calibration file '{out_path}' already exists. Pass --output-dir to write to a "
                "separate reproduction folder or --overwrite to replace."
            )

        gs = FROZEN_STATION4_SPEC["grids"][grid]
        df = pd.read_csv(resolve_project_path(f"data/processed/{grid.lower()}_hourly_2021_2025.csv"))
        df = df[df["local_year"] <= 2024].reset_index(drop=True)

        sa = build_day_ahead_dispatch_schedule(df, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360)
        sg = filter_schedule_by_complete_columns(df, sa, ("fcst_temp_d1_c", "fcst_temp_d2_c"))
        dev_tr = slice_schedule_by_date(sg, "2022-01-01", "2023-12-31")
        dev_ev = slice_schedule_by_date(sg, "2024-02-01", "2024-12-31")

        mod = HourwiseSARIMAXForecaster(
            sarimax_spec={
                "order": tuple(gs["sarimax_spec"]["order"]),
                "seasonal_order": tuple(gs["sarimax_spec"]["seasonal_order"]),
                "trend": str(gs["sarimax_spec"]["trend"]),
            },
            include_calendar=True,
            weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
            aux_weather_mode=AuxWeatherMode.ERA5_5D_LAG,
            weather_feature_spec=WeatherFeatureSpec(gs["weather_feature_spec"]),
            nwp_delivery_lag_hours=5,
            estimator_mode=str(gs["sarimax_estimator_mode"]),
            mle_method=str(gs["sarimax_mle_method"]),
            strict_schedule_mask=bool(gs["sarimax_strict_schedule_mask"]),
            maxiter=int(gs["sarimax_maxiter"]),
        ).fit(df, dev_tr)

        p2d, _ = mod.predict_schedule(df, dev_ev)
        fr = build_hourly_prediction_frame(
            df,
            dev_ev,
            p2d,
            grid=grid,
            model_id="SARIMAX_StrictMask_MLE",
            info_tier="TierC_GFS_Nonlinear",
            nwp_delivery_lag_hours=5,
            peak_quantile=0.80,
        )
        save_hourly_predictions(fr, target_dir, fn)
        ev = evaluate_peak_and_overall(df["load_mw"].to_numpy(dtype=float)[dev_ev.target_indices_2d], p2d)
        sha = _sha256_file(out_path)
        exp_sha = expected_hashes.get(grid, "")
        summary[grid] = {
            "path": str(out_path),
            "n_observed_train_days": mod.n_observed_train_days_,
            "n_masked_out_of_schedule_days": mod.n_masked_out_of_schedule_days_,
            "mae_2024_mw": round(float(ev["mae"]), 2),
            "convergence_summary": mod.convergence_summary_,
            "sha256": sha,
            "matches_frozen_v4_manifest": (sha == exp_sha) if exp_sha else None,
        }
        print(
            f"[{grid}] Saved {out_path} | MAE_2024={ev['mae']:.2f} MW | "
            f"conv={mod.convergence_summary_['n_joint_converged']}/24 | sha_match={summary[grid]['matches_frozen_v4_manifest']}",
            flush=True,
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce 2024 strict-masked MLE SARIMAX calibration CSVs.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for reproduced CSVs (recommended post-unlock to avoid overwriting V4 files).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow overwriting existing CSVs in the target directory.",
    )
    args = parser.parse_args()
    reproduce_2024_sarimax_calibration_files(output_dir=args.output_dir, allow_overwrite=args.overwrite)


if __name__ == "__main__":
    main()
