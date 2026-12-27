"""Static, PyTorch-free reader and verifier for V4 pre-frozen Station 4 specifications.

Parses `FROZEN_STATION4_SPEC` directly from the AST of `src/experiments/station4_final_2025.py`
without importing that module (which pulls in `torch` via the LSTM forecaster). This keeps
all V4-frozen source files byte-for-byte untouched while allowing lightweight verification.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import resolve_project_path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_frozen_station4_spec_static(code_path: Path | None = None) -> dict[str, Any]:
    """Extract `FROZEN_STATION4_SPEC` literally from `station4_final_2025.py` without executing it."""
    path = Path(code_path) if code_path is not None else resolve_project_path("src/experiments/station4_final_2025.py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "FROZEN_STATION4_SPEC" and node.value is not None:
                return ast.literal_eval(node.value)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "FROZEN_STATION4_SPEC":
                    return ast.literal_eval(node.value)
    raise RuntimeError(f"FROZEN_STATION4_SPEC literal not found in {path}")


def verify_v4_frozen_manifest_static(manifest_path: Path | None = None) -> dict[str, Any]:
    """Verify all 8 V4 SHA-256 digests and 10 Station 3 hyperparameter checks without PyTorch."""
    m_path = Path(manifest_path) if manifest_path is not None else resolve_project_path("results/station4/frozen_manifest.json")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))

    cfg_path = resolve_project_path("configs/benchmark_config.yaml")
    events_path = resolve_project_path("configs/official_events_2022_2025.yaml")
    s3_comp_path = resolve_project_path("results/station3/rq2_model_comparison_2024.csv")
    s4_code_path = resolve_project_path("src/experiments/station4_final_2025.py")
    dhr_code_path = resolve_project_path("src/models/dhr_arima.py")
    sar_cal_isne = resolve_project_path("results/station3/hourly_predictions/isne__tierc_gfs_nonlinear__sarimax_strictmask_mle_2024.csv")
    sar_cal_erco = resolve_project_path("results/station3/hourly_predictions/erco__tierc_gfs_nonlinear__sarimax_strictmask_mle_2024.csv")

    spec = load_frozen_station4_spec_static(s4_code_path)
    live_digests = {
        "benchmark_config_yaml_sha256": _sha256_file(cfg_path),
        "official_events_yaml_sha256": _sha256_file(events_path),
        "station3_comparison_csv_sha256": _sha256_file(s3_comp_path),
        "frozen_station4_spec_sha256": _sha256_json_obj(spec),
        "station4_code_sha256": _sha256_file(s4_code_path),
        "dhr_arima_code_sha256": _sha256_file(dhr_code_path),
        "sarimax_2024_mle_cal_isne_sha256": _sha256_file(sar_cal_isne),
        "sarimax_2024_mle_cal_erco_sha256": _sha256_file(sar_cal_erco),
    }

    expected_digests = manifest["sha256_digests"]
    digest_mismatches = {
        k: {"expected": expected_digests.get(k), "actual": live_digests[k]}
        for k in live_digests
        if live_digests[k] != expected_digests.get(k)
    }

    # Field-by-field hyperparameter cross-check against Station 3 disk record
    s3_df = pd.read_csv(s3_comp_path)
    param_checks: list[dict[str, Any]] = []
    for grid in ("ISNE", "ERCO"):
        gspec = spec["grids"][grid]
        s3_tc = s3_df[(s3_df["grid"] == grid) & (s3_df["info_tier"] == "TierC_GFS_Nonlinear")]

        rc_str = str(s3_tc[s3_tc["model_id"] == "Ridge_Compact"]["selected_hyperparams"].iloc[0])
        m_rc = re.search(r"alpha=([0-9.eE+-]+)", rc_str)
        s3_rc_alpha = float(m_rc.group(1)) if m_rc else float("nan")
        param_checks.append(
            {
                "grid": grid,
                "param": "ridge_compact_alpha",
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
                "matched": bool(np.isclose(gspec["ridge_differenced_alpha"], s3_rd_alpha, rtol=0, atol=1e-6)),
            }
        )

        sar_str = str(s3_tc[s3_tc["model_id"] == "SARIMAX_DynamicReg"]["selected_hyperparams"].iloc[0])
        expected_order_substr = f"order={tuple(gspec['sarimax_spec']['order'])}"
        param_checks.append(
            {
                "grid": grid,
                "param": "sarimax_order",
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
                "matched": exp_gb in gb_str,
            }
        )

        lstm_str = str(s3_tc[s3_tc["model_id"] == "LSTM_723d_FullRefit_3SeedEns"]["selected_hyperparams"].iloc[0])
        exp_trial = f"trial #{gspec['lstm_trial_idx']}"
        param_checks.append(
            {
                "grid": grid,
                "param": "lstm_trial_idx",
                "matched": exp_trial in lstm_str,
            }
        )

    n_params_passed = sum(1 for c in param_checks if c["matched"])
    return {
        "manifest_version": manifest.get("manifest_version"),
        "digests_passed": len(live_digests) - len(digest_mismatches),
        "digests_total": len(live_digests),
        "digest_mismatches": digest_mismatches,
        "params_passed": n_params_passed,
        "params_total": len(param_checks),
        "param_checks": param_checks,
        "all_ok": (len(digest_mismatches) == 0) and (n_params_passed == len(param_checks)),
    }
