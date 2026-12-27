"""Lightweight, PyTorch-free verification of frozen protocol assets, P1-P8 results, and figures.

Usage:
    python scripts/verify_public_results.py
    python scripts/verify_public_results.py --skip-figures
    python scripts/verify_public_results.py --write-figures
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, resolve_project_path
from src.evaluation.hourly_diagnostics import (
    compute_daily_mae_series,
    paired_peak_conditional_test,
    pivot_hourly_frame_2d,
)
from src.evaluation.statistical_tests import (
    diebold_mariano_test,
    holm_bonferroni_adjust,
    paired_block_bootstrap_ci,
)
from src.experiments.v4_static_spec import (
    load_frozen_station4_spec_static,
    verify_v4_frozen_manifest_static,
)


def replay_p1_p8() -> list[dict]:
    """Recompute all 8 pre-frozen confirmatory comparisons from saved 2025 hourly CSVs."""
    spec = load_frozen_station4_spec_static()
    cfg = load_config()
    stats = cfg["statistics"]
    boot = dict(block_size=stats["bootstrap_block_days"], n_boot=stats["bootstrap_n_resamples"], seed=42)

    fin_dir = resolve_project_path("results/station4/final_2025")
    saved = pd.read_csv(fin_dir / "station4_primary_p1_p8_holm.csv", float_precision="round_trip")
    family = spec["primary_confirmatory_family_p1_p8"]
    assert saved["id"].tolist() == [item["id"] for item in family] == [f"P{i}" for i in range(1, 9)]

    p_values: list[float] = []
    rows_out: list[dict] = []
    for item, row in zip(family, saved.to_dict("records")):
        assert all(row[k] == v for k, v in item.items()), f"Spec mismatch on {item['id']}"
        window = spec["windows"][item["window"]]
        frames = []
        for side in ("cand", "ref"):
            name = "__".join([item["grid"], item[f"{side}_model"], item[f"{side}_rule"]]).lower()
            fpath = fin_dir / "hourly_predictions" / f"{name}.csv"
            if not fpath.exists():
                raise FileNotFoundError(f"Missing required replay prediction CSV: {fpath}")
            frame = pd.read_csv(fpath)
            frame = frame[frame["local_date"].between(window["start"], window["end"])]
            frame = frame.sort_values(["local_date", "local_hour"]).reset_index(drop=True)
            assert frame["target_utc"].is_unique and not frame.duplicated(["local_date", "local_hour"]).any()
            frames.append(frame)

        keys = ["local_date", "local_hour", "target_utc", "y_true_mw"]
        pd.testing.assert_frame_equal(frames[0][keys], frames[1][keys], check_exact=True)
        dates = frames[0]["local_date"].unique().tolist()
        (y, cand), (_, ref) = [pivot_hourly_frame_2d(f, dates) for f in frames]

        if item["test_method"] == "two_sided_peak_ratio_block_bootstrap":
            peak = paired_peak_conditional_test(
                y,
                cand,
                ref,
                peak_quantile=cfg["tasks"]["hourly"]["peak_load_quantile"],
                loss_type="under",
                **boot,
            )
            delta, p_val, n_units = peak["delta_peak_hour_mean_mw"], peak["boot_p"], peak["n_peak_hours"]
            low, high = peak["boot_ci95_low_mw"], peak["boot_ci95_high_mw"]
        else:
            assert item["test_method"] == "two_sided_hln_dm"
            a, b = (compute_daily_mae_series(y, pred) for pred in (cand, ref))
            dm = diebold_mariano_test(a, b, horizon_lag=1, hac_max_lag=6)
            ci = paired_block_bootstrap_ci(a, b, **boot)
            delta, p_val, n_units = dm["mean_diff"], dm["p_value"], dm["n_obs"]
            low, high = ci["ci_low"], ci["ci_high"]

        assert n_units == row["n_eval_units"], f"{item['id']} sample size mismatch"
        assert [round(x, 2) for x in (delta, low, high)] == [
            row["delta_cand_minus_ref_mw"],
            row["ci95_low_mw"],
            row["ci95_high_mw"],
        ], f"{item['id']} point/CI mismatch"
        p_values.append(p_val)
        rows_out.append(
            {
                "id": item["id"],
                "grid": item["grid"],
                "window": item["window"],
                "n": int(n_units),
                "delta": round(float(delta), 2),
                "p_raw": float(p_val),
            }
        )

    holm = holm_bonferroni_adjust(np.asarray(p_values), alpha=stats["alpha"])
    np.testing.assert_allclose(p_values, saved["p_raw_exact"], rtol=1e-8, atol=1e-13)
    np.testing.assert_allclose(holm["p_holm"], saved["p_holm_exact"], rtol=1e-8, atol=1e-13)
    np.testing.assert_array_equal(holm["reject_h0"], saved["reject_h0_holm_005"])

    for r, ph, rej in zip(rows_out, holm["p_holm"], holm["reject_h0"]):
        r["p_holm"] = float(ph)
        r["reject"] = bool(rej)
    return rows_out


def verify_figures(write_in_place: bool = False) -> list[str]:
    """Verify Hero figure and 3 core paper figures regenerate cleanly without PyTorch."""
    from src.experiments import generate_core_figures as gcf
    from src.experiments.generate_hero_figure import build_hero_figure

    created: list[str] = []
    if write_in_place:
        png_p, pdf_p = build_hero_figure()
        created.extend([str(png_p), str(pdf_p)])
        core_files = gcf.generate_core_figures()
        for fpath in core_files:
            p = Path(fpath)
            assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {p}"
            created.append(str(p))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            png_p, pdf_p = build_hero_figure(out_dir=tmp_dir)
            assert png_p.exists() and png_p.stat().st_size > 20_000
            assert pdf_p.exists() and pdf_p.stat().st_size > 10_000
            created.extend([png_p.name, pdf_p.name])

            # Render the 3 core figures into temporary directory using the exact production builders
            root = resolve_project_path("results/station4")
            post = root / "post_unlock_decision_value"
            jobs = [
                (gcf.accuracy, root / "final_2025", "fig1_complexity_correction_and_early_year.png"),
                (gcf.sensitivity, post, "fig2_s2_temp_gain_and_lomo_robustness.png"),
                (gcf.costs, post, "fig3_decision_value_asymmetry_and_overlap.png"),
            ]
            for draw, source, fn in jobs:
                fig = draw(source)
                out_f = tmp_dir / fn
                fig.savefig(out_f, dpi=200, facecolor="white")
                assert out_f.exists() and out_f.stat().st_size > 20_000
                created.append(fn)
                gcf.plt.close(fig)
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight PyTorch-free verification of V4 assets, P1-P8, and figures.")
    parser.add_argument("--skip-figures", action="store_true", help="Skip figure regeneration check.")
    parser.add_argument("--write-figures", action="store_true", help="Write regenerated figures into results/station4/figures/.")
    args = parser.parse_args()

    print("[1/3] Checking V4 pre-frozen manifest (8 SHA-256 digests + 10 hyperparameter checks)...")
    v4 = verify_v4_frozen_manifest_static()
    if not v4["all_ok"]:
        print("FAIL: V4 frozen manifest mismatch:", v4["digest_mismatches"], file=sys.stderr)
        sys.exit(1)
    print(
        f"  PASS: {v4['digests_passed']}/{v4['digests_total']} V4 SHA-256 digests & "
        f"{v4['params_passed']}/{v4['params_total']} hyperparameters verified ({v4['manifest_version']})."
    )

    print("[2/3] Replaying P1-P8 confirmatory comparisons from saved 2025 hourly predictions...")
    rows = replay_p1_p8()
    for r in rows:
        verdict = "REJECT" if r["reject"] else "NO_REJECT"
        print(f"  {r['id']} ({r['grid']} {r['window']}, n={r['n']:4d}): delta={r['delta']:+8.2f} MW | p_holm={r['p_holm']:.6g} | {verdict}")
    print("  PASS: All 8/8 P1-P8 point estimates, CIs, exact raw & Holm p-values match frozen CSV.")

    if not args.skip_figures:
        print("[3/3] Verifying Hero figure and 3 core figures regenerate cleanly (no PyTorch)...")
        figs = verify_figures(write_in_place=args.write_figures)
        print(f"  PASS: Verified {len(figs)} figure outputs ({', '.join(Path(x).name for x in figs)}).")
    else:
        print("[3/3] Skipped figure check (--skip-figures).")

    torch_loaded = "torch" in sys.modules and sys.modules["torch"] is not None
    print(f"\nVerification completed cleanly. PyTorch loaded: {torch_loaded}")


if __name__ == "__main__":
    main()
