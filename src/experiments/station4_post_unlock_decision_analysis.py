"""Post-Unlock Empirical Synthesis & Module 3 Decision-Value Deepening (Zero Model Retraining).

Strictly adheres to post-Station-4 academic governance:
  1. Does NOT modify `station4_frozen_v4_pre_unlock_final` code, config, manifest, or `results/station4/final_2025/*`.
  2. Operates 100% on persisted 2024 & 2025 hourly prediction CSVs (< 1 minute runtime, zero retraining).
  3. Stamps all newly computed outputs as `post_2025_unlock_exploratory_and_decision_deepening` under
     `results/station4/post_unlock_decision_value/`.
  4. Executes:
     - Independent verification of all external academic review findings (Module 1 ERCO W3 gap & matched-rule
       comparisons + monthly bias sign-reversal audit; Section 5.1 ERCO 40.7375°C threshold & 80 Top-1% hours
       using ERA5 reanalysis & GFS forecasts; Section 5.2 Mar-Dec vs Full-Year cross-year window alignment with
       exact day-count labels; Section 5.3 ERCO LSTM Jan W2 49.42% cumulative gap concentration);
     - Module 3.1: Asymmetric cost sensitivity (`1:1, 1.5:1, 2:1, 3:1`), under/over error decomposition,
       and bidirectional break-even asymmetry ratio `r* = -dO / dU = 1 - dMAE / dU` (`dU * dO < 0`);
     - Module 3.2 & 3.3: 2x3 Factorial Interaction (`Groups A–F`: Rolling Correction x Rule-Matched 2024
       Newsvendor Calibration), direct Difference-in-Differences interaction tests `(E-D)-(B-A)` and `(F-D)-(C-A)`
       in USD/hour, missing-date block-alignment sensitivity (`valid_scheduled_7d` vs `calendar_7d`),
       ex-post 2025 quantile diagnostic decomposition, temperature-bin dispersion diagnostics, and automated
       cross-table result consistency assertions with strict RFC-8259 JSON (`allow_nan=False`).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config, resolve_project_path
from src.evaluation.decision_impact import (
    BalancingCostParams,
    calibrate_newsvendor_shift,
    evaluate_decision_impact,
)
from src.evaluation.hourly_diagnostics import (
    apply_causal_error_correction,
    assert_matched_calibration_residuals,
    compute_daily_mae_series,
    pivot_hourly_frame_2d,
)
from src.evaluation.statistical_tests import (
    diebold_mariano_test,
    holm_bonferroni_adjust,
    paired_block_bootstrap_ci,
)
from src.experiments.v4_static_spec import load_frozen_station4_spec_static

FROZEN_STATION4_SPEC = load_frozen_station4_spec_static()
from src.splits.rolling_origin import (
    build_day_ahead_dispatch_schedule,
    filter_schedule_by_complete_columns,
    slice_schedule_by_date,
)

EVIDENCE_TIER = "post_2025_unlock_exploratory_and_decision_deepening"


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf and numpy scalars so json.dumps(..., allow_nan=False) is 100% RFC-8259 valid."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    return obj


def compute_breakeven_asymmetry_ratio(d_under_mw: float, d_over_mw: float, tol: float = 1e-9) -> dict[str, Any]:
    """Compute bidirectional break-even cost asymmetry ratio `r* > 0` for `C(r) = c_o * (O + r * U)`.

    Since `dC(r) = c_o * (dO + r * dU)` and `dMAE = dU + dO`, a strict sign reversal across `r > 0` exists
    if and only if `dU` and `dO` have opposite signs (`dU * dO < 0`), yielding:
        `r* = -dO / dU = 1 - dMAE / dU > 0`.

    Handles BOTH crossover directions:
      - `cost_worsens_above_r_star`: `dU > 0, dO < 0` (`dC(r) < 0` for `0 < r < r*`, `dC(r) > 0` for `r > r*`).
        When `dMAE < 0`, `r* > 1` (e.g., ISNE W3 Ridge `median_28d` vs `none`: lower MAE, higher cost above `r*`).
      - `cost_improves_above_r_star`: `dU < 0, dO > 0` (`dC(r) > 0` for `0 < r < r*`, `dC(r) < 0` for `r > r*`).
        When `dMAE > 0`, `r* > 1` (higher symmetric MAE, yet lower asymmetric cost above `r*`).
    """
    du = float(d_under_mw)
    do = float(d_over_mw)
    if abs(du) <= tol and abs(do) <= tol:
        return {"r_star": None, "crossover_direction": "identical_under_and_over"}
    if du <= tol and do <= tol:
        return {"r_star": None, "crossover_direction": "dominates_all_positive_r"}
    if du >= -tol and do >= -tol:
        return {"r_star": None, "crossover_direction": "dominated_all_positive_r"}

    r_star = float(-do / du)
    direction = "cost_worsens_above_r_star" if du > 0.0 else "cost_improves_above_r_star"
    return {"r_star": round(r_star, 3), "crossover_direction": direction}


def _load_2025_frame(grid: str, model_id: str, rule: str, pub_buf: int = 2, s2_tau: float = 4.0) -> pd.DataFrame:
    """Load saved 2025 hourly CSV from `results/station4/final_2025/hourly_predictions/` (compute rule if needed)."""
    h_dir = resolve_project_path("results/station4/final_2025/hourly_predictions")
    direct = h_dir / f"{grid.lower()}__{model_id.lower()}__{rule}.csv"
    if direct.exists():
        return pd.read_csv(direct)
    base = pd.read_csv(h_dir / f"{grid.lower()}__{model_id.lower()}__none.csv")
    return apply_causal_error_correction(
        base,
        rule=rule,
        load_pub_buffer_hours=pub_buf,
        cold_start_fill_zero=True,
        temp_weight_tau_c=s2_tau,
    )


def _load_2024_base_frame(grid: str, model_id: str) -> pd.DataFrame:
    """Load saved 2024 dev_eval hourly prediction CSV (same-estimator MLE for SARIMAX)."""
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
    return pd.read_csv(mapping[model_id])


def _hourly_cost_2d(y_true_2d: np.ndarray, y_pred_2d: np.ndarray, ratio: float, over_cost: float = 45.0) -> np.ndarray:
    """Compute per-hour stylized balancing cost (USD) preserving NaN on missing ground-truth hours."""
    under_cost = float(over_cost) * float(ratio)
    valid = np.isfinite(y_true_2d) & np.isfinite(y_pred_2d)
    under = np.where(valid, np.maximum(0.0, y_true_2d - y_pred_2d), np.nan)
    over = np.where(valid, np.maximum(0.0, y_pred_2d - y_true_2d), np.nan)
    return under * under_cost + over * float(over_cost)


def _align_daily_series_for_blocks(
    dates: list[str],
    series_list_2d: list[np.ndarray],
    valid_h_2d: np.ndarray,
    block_alignment: str = "valid_scheduled_days",
) -> tuple[list[np.ndarray], np.ndarray, int, int]:
    """Aggregate hourly arrays `(n_sched_days, 24)` to daily sums under explicit block-alignment mode.

    Modes:
      - `valid_scheduled_days` (primary): drops days with 0 valid ground-truth hours (and excludes non-24h
        DST transition dates omitted from the dispatch schedule), so each 7-day block spans 7 contiguous
        valid scheduled days.
      - `calendar_days` (sensitivity check): embeds scheduled dates onto the continuous calendar axis
        `min(dates)..max(dates)` (`freq='D'`), assigning `0` valid hours and `0.0` cost sum to missing-load
        dates and excluded DST dates so each 7-day block spans an exact 7-calendar-day window.
    """
    n_h_sched = valid_h_2d.sum(axis=1).astype(float)
    n_valid_days = int(np.sum(n_h_sched > 0))
    daily_sums_sched = [np.where(valid_h_2d, arr, 0.0).sum(axis=1) for arr in series_list_2d]

    if block_alignment == "valid_scheduled_days":
        keep = n_h_sched > 0
        return [s[keep] for s in daily_sums_sched], n_h_sched[keep], n_valid_days, int(np.sum(keep))

    if block_alignment == "calendar_days":
        cal_axis = pd.date_range(min(dates), max(dates), freq="D").strftime("%Y-%m-%d").tolist()
        pos_map = {d: idx for idx, d in enumerate(cal_axis)}
        T_cal = len(cal_axis)
        nh_cal = np.zeros(T_cal, dtype=float)
        sums_cal = [np.zeros(T_cal, dtype=float) for _ in series_list_2d]
        for row_i, d_str in enumerate(dates):
            c_idx = pos_map[d_str]
            nh_cal[c_idx] = n_h_sched[row_i]
            for k, s_arr in enumerate(daily_sums_sched):
                sums_cal[k][c_idx] = s_arr[row_i]
        return sums_cal, nh_cal, n_valid_days, T_cal

    raise ValueError(f"Unknown block_alignment='{block_alignment}'.")


def _paired_cost_block_bootstrap(
    cost_cand_2d: np.ndarray,
    cost_ref_2d: np.ndarray,
    dates: list[str] | None = None,
    block_alignment: str = "valid_scheduled_days",
    block_size: int = 7,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired 7-day moving-block bootstrap on IDENTICAL valid hours for total-cost ratios & USD/hr diffs."""
    valid_h = np.isfinite(cost_cand_2d) & np.isfinite(cost_ref_2d)
    if dates is None:
        dates = [f"d{i:04d}" for i in range(cost_cand_2d.shape[0])]
        block_alignment = "valid_scheduled_days"

    (cc_d, cr_d), nh_d, n_valid_days, T_axis = _align_daily_series_for_blocks(
        dates, [cost_cand_2d, cost_ref_2d], valid_h, block_alignment=block_alignment
    )

    tot_h = float(nh_d.sum())
    tot_cand = float(cc_d.sum())
    tot_ref = float(cr_d.sum())
    delta_total = tot_cand - tot_ref
    delta_per_hr = delta_total / tot_h
    rel_pct = 100.0 * (tot_cand / tot_ref - 1.0)

    blk = max(1, min(int(block_size), T_axis))
    n_starts = T_axis - blk + 1
    n_blocks = int(np.ceil(T_axis / blk))
    rng = np.random.default_rng(seed)

    starts = rng.integers(0, n_starts, size=(n_boot, n_blocks))
    offsets = np.arange(blk)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :T_axis]

    sum_c_b = cc_d[idx].sum(axis=1)
    sum_r_b = cr_d[idx].sum(axis=1)
    sum_h_b = np.maximum(nh_d[idx].sum(axis=1), 1.0)

    diff_hr_b = (sum_c_b - sum_r_b) / sum_h_b
    rel_pct_b = 100.0 * (sum_c_b / np.maximum(sum_r_b, 1e-9) - 1.0)

    ci_hr_lo, ci_hr_hi = float(np.quantile(diff_hr_b, 0.025)), float(np.quantile(diff_hr_b, 0.975))
    ci_rel_lo, ci_rel_hi = float(np.quantile(rel_pct_b, 0.025)), float(np.quantile(rel_pct_b, 0.975))

    centered = diff_hr_b - delta_per_hr
    p_boot = float((np.sum(np.abs(centered) >= abs(delta_per_hr)) + 1.0) / (n_boot + 1.0))

    has_h = nh_d > 0
    dm = diebold_mariano_test(cc_d[has_h] / nh_d[has_h], cr_d[has_h] / nh_d[has_h], horizon_lag=1, hac_max_lag=6)

    return {
        "n_valid_days": float(n_valid_days),
        "n_block_axis_days": float(T_axis),
        "n_valid_hours": tot_h,
        "cand_total_cost_usd": tot_cand,
        "ref_total_cost_usd": tot_ref,
        "delta_total_cost_usd": delta_total,
        "delta_cost_usd_per_hour": delta_per_hr,
        "ci95_usd_per_hour_low": ci_hr_lo,
        "ci95_usd_per_hour_high": ci_hr_hi,
        "rel_cost_change_pct": rel_pct,
        "ci95_rel_pct_low": ci_rel_lo,
        "ci95_rel_pct_high": ci_rel_hi,
        "boot_p": min(1.0, p_boot),
        "hln_dm_p": float(dm["p_value"]),
    }


def _paired_did_interaction_block_bootstrap(
    cost_post_treat_2d: np.ndarray,
    cost_post_ctrl_2d: np.ndarray,
    cost_pre_treat_2d: np.ndarray,
    cost_pre_ctrl_2d: np.ndarray,
    dates: list[str],
    block_alignment: str = "valid_scheduled_days",
    block_size: int = 7,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Direct paired 7-day block bootstrap for 2x2 Difference-in-Differences interaction in USD/hour.

    Tests `DID = (Post_Treat - Post_Ctrl) - (Pre_Treat - Pre_Ctrl)` — e.g., `(E - D) - (B - A)` — on the
    exact common valid hours and common 7-day bootstrap blocks. Positive DID (USD/hour) when `B - A < 0`
    quantifies the dollar/hour cost-reduction overlap (attenuation) between forecast bias correction and
    decision-layer Newsvendor quantile calibration.
    """
    valid_h = (
        np.isfinite(cost_post_treat_2d)
        & np.isfinite(cost_post_ctrl_2d)
        & np.isfinite(cost_pre_treat_2d)
        & np.isfinite(cost_pre_ctrl_2d)
    )
    term_post_2d = cost_post_treat_2d - cost_post_ctrl_2d  # e.g., E - D
    term_pre_2d = cost_pre_treat_2d - cost_pre_ctrl_2d    # e.g., B - A
    did_2d = term_post_2d - term_pre_2d                    # (E - D) - (B - A)

    (post_d, pre_d, did_d), nh_d, n_valid_days, T_axis = _align_daily_series_for_blocks(
        dates, [term_post_2d, term_pre_2d, did_2d], valid_h, block_alignment=block_alignment
    )

    tot_h = float(nh_d.sum())
    post_per_hr = float(post_d.sum() / tot_h)
    pre_per_hr = float(pre_d.sum() / tot_h)
    did_per_hr = float(did_d.sum() / tot_h)

    blk = max(1, min(int(block_size), T_axis))
    n_starts = T_axis - blk + 1
    n_blocks = int(np.ceil(T_axis / blk))
    rng = np.random.default_rng(seed)

    starts = rng.integers(0, n_starts, size=(n_boot, n_blocks))
    offsets = np.arange(blk)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :T_axis]

    sum_did_b = did_d[idx].sum(axis=1)
    sum_h_b = np.maximum(nh_d[idx].sum(axis=1), 1.0)
    did_hr_b = sum_did_b / sum_h_b

    ci_lo, ci_hi = float(np.quantile(did_hr_b, 0.025)), float(np.quantile(did_hr_b, 0.975))
    centered = did_hr_b - did_per_hr
    p_boot = float((np.sum(np.abs(centered) >= abs(did_per_hr)) + 1.0) / (n_boot + 1.0))

    has_h = nh_d > 0
    dm = diebold_mariano_test(
        post_d[has_h] / nh_d[has_h],
        pre_d[has_h] / nh_d[has_h],
        horizon_lag=1,
        hac_max_lag=6,
    )
    overlap_share_pct = (
        float(100.0 * did_per_hr / abs(pre_per_hr)) if abs(pre_per_hr) > 1e-6 else float("nan")
    )

    return {
        "n_valid_days": float(n_valid_days),
        "n_block_axis_days": float(T_axis),
        "n_valid_hours": tot_h,
        "calibrated_effect_usd_per_hr": post_per_hr,
        "uncalibrated_effect_usd_per_hr": pre_per_hr,
        "did_interaction_usd_per_hr": did_per_hr,
        "ci95_did_usd_per_hr_low": ci_lo,
        "ci95_did_usd_per_hr_high": ci_hi,
        "attenuation_vs_abs_uncalibrated_pct": overlap_share_pct,
        "boot_p": min(1.0, p_boot),
        "hln_dm_p": float(dm["p_value"]),
    }


def _moving_block_bootstrap_mean_1d(
    series_1d: np.ndarray,
    block_size: int = 7,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Moving-block bootstrap 95% percentile CI for the mean of a 1D daily series."""
    arr = np.asarray(series_1d, dtype=float)
    arr = arr[np.isfinite(arr)]
    T = len(arr)
    if T == 0:
        raise ValueError("Empty series passed to _moving_block_bootstrap_mean_1d.")
    est = float(np.mean(arr))
    blk = max(1, min(int(block_size), T))
    n_starts = T - blk + 1
    n_blocks = int(np.ceil(T / blk))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_starts, size=(n_boot, n_blocks))
    offsets = np.arange(blk)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :T]
    boot_means = arr[idx].mean(axis=1)
    return {
        "mean": est,
        "ci_low": float(np.quantile(boot_means, 0.025)),
        "ci_high": float(np.quantile(boot_means, 0.975)),
    }


def compute_complete24_all_hour_worsening_mask(
    y_true_2d: np.ndarray,
    pred_cand_2d: np.ndarray,
    pred_ref_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify complete 24-hour days and days where ALL 24 hours strictly worsen vs reference.

    Days with fewer than 24 finite ground-truth or prediction hours (e.g., 23-hour days with a
    single missing load hour) are strictly excluded from `complete24_mask` so they can never enter
    either the numerator or denominator of the all-24-hour degradation rate.
    """
    yt = np.asarray(y_true_2d, dtype=float)
    pc = np.asarray(pred_cand_2d, dtype=float)
    pr = np.asarray(pred_ref_2d, dtype=float)
    if yt.ndim != 2 or yt.shape[1] != 24 or pc.shape != yt.shape or pr.shape != yt.shape:
        raise ValueError(f"Expected (N, 24) arrays, got {yt.shape}, {pc.shape}, {pr.shape}")
    valid_all = np.isfinite(yt) & np.isfinite(pc) & np.isfinite(pr)
    complete24_mask = np.all(valid_all, axis=1)
    ae_c = np.abs(pc[complete24_mask] - yt[complete24_mask])
    ae_r = np.abs(pr[complete24_mask] - yt[complete24_mask])
    all24_worsened_on_complete = np.all(ae_c > ae_r, axis=1)
    return complete24_mask, all24_worsened_on_complete


def _paired_conditional_excess_block_bootstrap(
    excess_cand_1d: np.ndarray,
    worse_cand_mask: np.ndarray,
    excess_ref_1d: np.ndarray,
    worse_ref_mask: np.ndarray,
    block_size: int = 7,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired moving-block ratio bootstrap for conditional excess MAE difference given degradation."""
    ec = np.asarray(excess_cand_1d, dtype=float)
    wc = np.asarray(worse_cand_mask, dtype=bool)
    er = np.asarray(excess_ref_1d, dtype=float)
    wr = np.asarray(worse_ref_mask, dtype=bool)
    T = len(ec)
    est_c = float(ec[wc].mean()) if wc.any() else 0.0
    est_r = float(er[wr].mean()) if wr.any() else 0.0
    est_diff = est_c - est_r

    blk = max(1, min(int(block_size), T))
    n_starts = T - blk + 1
    n_blocks = int(np.ceil(T / blk))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_starts, size=(n_boot, n_blocks))
    offsets = np.arange(blk)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :T]
    cnt_c = np.maximum(wc[idx].sum(axis=1), 1)
    cnt_r = np.maximum(wr[idx].sum(axis=1), 1)
    boot_diff = (ec[idx].sum(axis=1) / cnt_c) - (er[idx].sum(axis=1) / cnt_r)
    return {
        "mean_diff": est_diff,
        "ci_low": float(np.quantile(boot_diff, 0.025)),
        "ci_high": float(np.quantile(boot_diff, 0.975)),
    }


def verify_post_unlock_result_consistency(
    boot_df: pd.DataFrame,
    did_df: pd.DataFrame,
    window_df: pd.DataFrame,
    json_text: str,
    matched_gap_df: pd.DataFrame | None = None,
    failure_risk_df: pd.DataFrame | None = None,
    hac_sens_df: pd.DataFrame | None = None,
    avoid15_df: pd.DataFrame | None = None,
    p6_decomp_df: pd.DataFrame | None = None,
    eia930_w3_df: pd.DataFrame | None = None,
    cap5_df: pd.DataFrame | None = None,
    mse_decomp_df: pd.DataFrame | None = None,
    ramp_strat_df: pd.DataFrame | None = None,
    sep_lam_df: pd.DataFrame | None = None,
    gfs_wx_df: pd.DataFrame | None = None,
    peak_dir_df: pd.DataFrame | None = None,
    all24_trans_df: pd.DataFrame | None = None,
    gfs_xy_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Automated programmatic consistency audit preventing manual transcription or JSON formatting bugs."""
    # 1. Strict JSON RFC-8259 check: reject NaN / Infinity tokens outright
    def _forbid_nonstandard_const(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant '{token}' detected!")

    parsed = json.loads(json_text, parse_constant=_forbid_nonstandard_const)

    # 2. Cross-year window label vs n_days parity check
    for row in window_df.to_dict("records"):
        m = re.search(r"_(\d+)d$", str(row["period"]))
        if m is None or int(m.group(1)) != int(row["n_days"]):
            raise AssertionError(
                f"Period label '{row['period']}' mismatches actual n_days={row['n_days']}!"
            )

    # 3. Exact algebraic identity between paired contrasts and DID interaction table:
    #    DID((E-D)-(B-A)) == delta(E_vs_D) - delta(B_vs_A) within rounding tolerance (0.02 USD/hr)
    sub_b = boot_df.set_index(["grid", "window", "model_id", "asymmetry_ratio", "contrast"])
    for row in did_df.to_dict("records"):
        key_base = (row["grid"], row["window"], row["model_id"], row["asymmetry_ratio"])
        if row["interaction_id"] == "DID_median28d_x_NV [(E-D)-(B-A)]":
            ed = float(sub_b.loc[(*key_base, "E_vs_D (median_28d+NV vs raw+NV)"), "delta_cost_usd_per_hour"])
            ba = float(sub_b.loc[(*key_base, "B_vs_A (median_28d vs raw, uncalibrated)"), "delta_cost_usd_per_hour"])
            if abs((ed - ba) - float(row["did_interaction_usd_per_hr"])) > 0.03:
                raise AssertionError(f"DID median algebraic mismatch on {key_base}: {ed - ba} vs {row['did_interaction_usd_per_hr']}")
        elif row["interaction_id"] == "DID_S2_x_NV [(F-D)-(C-A)]":
            fd = float(sub_b.loc[(*key_base, "F_vs_D (S2+NV vs raw+NV)"), "delta_cost_usd_per_hour"])
            ca = float(sub_b.loc[(*key_base, "C_vs_A (S2 vs raw, uncalibrated)"), "delta_cost_usd_per_hour"])
            if abs((fd - ca) - float(row["did_interaction_usd_per_hr"])) > 0.03:
                raise AssertionError(f"DID S2 algebraic mismatch on {key_base}: {fd - ca} vs {row['did_interaction_usd_per_hr']}")

    matched_gap_ok = True
    if matched_gap_df is not None:
        base_map = matched_gap_df[matched_gap_df["correction_rule"] == "none"].set_index(["grid", "window"])
        for row in matched_gap_df.to_dict("records"):
            diff_chk = float(row["ridge_daily_mae_mw"]) - float(row["sarimax_daily_mae_mw"])
            if abs(diff_chk - float(row["signed_gap_ridge_minus_sarimax_mw"])) > 0.02:
                raise AssertionError(f"Matched gap identity failed on {row['grid']} {row['window']} {row['correction_rule']}")
            if int(row["ridge_win_days"]) + int(row["sarimax_win_days"]) + int(row["tie_days"]) != int(row["n_valid_days"]):
                raise AssertionError(f"Win/loss/tie day sum mismatch on {row['grid']} {row['window']} {row['correction_rule']}")
            if row["correction_rule"] != "none":
                b_gap = float(base_map.loc[(row["grid"], row["window"]), "signed_gap_ridge_minus_sarimax_mw"])
                did_from_gaps = float(row["signed_gap_ridge_minus_sarimax_mw"]) - b_gap
                did_from_own = float(row["ridge_own_delta_vs_none_mw"]) - float(row["sarimax_own_delta_vs_none_mw"])
                if abs(did_from_gaps - float(row["ridge_extra_gain_vs_sarimax_did_mw"])) > 0.03 or abs(
                    did_from_own - float(row["ridge_extra_gain_vs_sarimax_did_mw"])
                ) > 0.03:
                    raise AssertionError(f"Matched gap DID algebraic mismatch on {row['grid']} {row['window']} {row['correction_rule']}")

    failure_risk_ok = True
    if failure_risk_df is not None:
        lvl_map = failure_risk_df[
            failure_risk_df["rule_or_contrast"].isin(["median_28d_complete", "temp_weighted_28d_complete"])
        ].set_index(["grid", "window", "rule_or_contrast"])
        for row in failure_risk_df.to_dict("records"):
            n_d = int(row["n_valid_days"])
            n_c24 = int(row["n_complete24_days"])
            if n_c24 > n_d or n_c24 <= 0:
                raise AssertionError(f"Invalid complete-24h day count on {row['grid']} {row['window']}: {n_c24} vs {n_d}")
            if row["window"] == "W2":
                for col_w2 in ("ci95_14d_low", "ci95_14d_high", "ci95_28d_low", "ci95_28d_high"):
                    v_w2 = row.get(col_w2)
                    if v_w2 is not None and not (isinstance(v_w2, float) and math.isnan(v_w2)):
                        raise AssertionError(f"Short window W2 should not emit degenerate {col_w2}={v_w2}")
            if row["rule_or_contrast"] in ("median_28d_complete", "temp_weighted_28d_complete"):
                if int(row["improved_days"]) + int(row["worsened_days"]) + int(row["tie_days"]) != n_d:
                    raise AssertionError(f"Failure day partition mismatch on {row['grid']} {row['window']} {row['rule_or_contrast']}")
                if (
                    int(row["both_worsened_days"])
                    + int(row["avoided_worsening_by_s2_days"])
                    + int(row["newly_worsened_in_s2_days"])
                    + int(row["neither_worsened_days"])
                    != n_d
                ):
                    raise AssertionError(f"2x2 transition sum mismatch on {row['grid']} {row['window']}")
                expected_pct = round(100.0 * int(row["all24h_worsened_days"]) / n_c24, 2)
                if abs(float(row["all24h_worsened_pct"]) - expected_pct) > 0.02:
                    raise AssertionError(f"all24h_worsened_pct denominator mismatch on {row['grid']} {row['window']}")
            else:
                # Contrast rows: enforce strict unit separation so *_mw column NEVER holds percentage points
                s2_u = float(lvl_map.loc[(row["grid"], row["window"], "temp_weighted_28d_complete"), "uncond_excess_mae_all_days_mw"])
                m_u = float(lvl_map.loc[(row["grid"], row["window"], "median_28d_complete"), "uncond_excess_mae_all_days_mw"])
                if abs((s2_u - m_u) - float(row["uncond_excess_mae_all_days_mw"])) > 0.02:
                    raise AssertionError(
                        f"Unit mixing detected in uncond_excess_mae_all_days_mw on {row['grid']} {row['window']} {row['rule_or_contrast']}: "
                        f"got {row['uncond_excess_mae_all_days_mw']} vs expected MW diff {s2_u - m_u:.2f}"
                    )
                if row["rule_or_contrast"] == "S2_minus_med28d_worsened_rate_pp":
                    if row["focal_unit"] != "pct_points" or abs(float(row["focal_estimate"]) - float(row["worsened_pct"])) > 0.02:
                        raise AssertionError("focal_estimate mismatch on worsened_rate_pp")
                elif row["rule_or_contrast"] == "S2_minus_med28d_all24h_rate_pp":
                    if row["focal_unit"] != "pct_points" or abs(float(row["focal_estimate"]) - float(row["all24h_worsened_pct"])) > 0.02:
                        raise AssertionError("focal_estimate mismatch on all24h_rate_pp")
                elif row["rule_or_contrast"] == "S2_minus_med28d_uncond_excess_mw":
                    if row["focal_unit"] != "MW" or abs(float(row["focal_estimate"]) - float(row["uncond_excess_mae_all_days_mw"])) > 0.02:
                        raise AssertionError("focal_estimate mismatch on uncond_excess_mw")
                elif row["rule_or_contrast"] == "S2_minus_med28d_cond_excess_mw":
                    if row["focal_unit"] != "MW" or abs(float(row["focal_estimate"]) - float(row["cond_excess_mae_when_worsened_mw"])) > 0.02:
                        raise AssertionError("focal_estimate mismatch on cond_excess_mw")

    extra_review_checks_ok = True
    if hac_sens_df is not None:
        base_h6 = hac_sens_df[hac_sens_df["hac_max_lag"] == 6].sort_values("hypothesis_id")
        if len(base_h6) != 8:
            raise AssertionError(f"Expected 8 hypotheses at hac_max_lag=6, got {len(base_h6)}")
        orig_p = pd.read_csv(resolve_project_path("results/station4/final_2025/station4_primary_p1_p8_holm.csv")).sort_values("id")
        if not np.allclose(base_h6["test_stat"].to_numpy(dtype=float), orig_p["test_stat"].to_numpy(dtype=float), rtol=0.0, atol=1e-4):
            raise AssertionError("HAC max_lag=6 test_stat (HLN-DM / P6 z) does not reproduce frozen station4_primary_p1_p8_holm.csv")
        if not np.allclose(base_h6["p_raw_exact"].to_numpy(dtype=float), orig_p["p_raw_exact"].to_numpy(dtype=float), rtol=1e-7, atol=1e-12):
            raise AssertionError("HAC max_lag=6 p_raw_exact does not reproduce frozen station4_primary_p1_p8_holm.csv")
        if not np.allclose(base_h6["p_holm_exact"].to_numpy(dtype=float), orig_p["p_holm_exact"].to_numpy(dtype=float), rtol=1e-7, atol=1e-12):
            raise AssertionError("HAC max_lag=6 p_holm_exact does not reproduce frozen station4_primary_p1_p8_holm.csv")
        if not (base_h6["reject_h0_holm_005"].to_numpy(dtype=bool) == orig_p["reject_h0_holm_005"].to_numpy(dtype=bool)).all():
            raise AssertionError("HAC max_lag=6 reject_h0_holm_005 does not reproduce frozen station4_primary_p1_p8_holm.csv")
    if avoid15_df is not None and failure_risk_df is not None:
        fr_erco_w3 = failure_risk_df[
            (failure_risk_df["grid"] == "ERCO")
            & (failure_risk_df["window"] == "W3")
            & (failure_risk_df["rule_or_contrast"] == "median_28d_complete")
        ].iloc[0]
        if len(avoid15_df) != int(fr_erco_w3["avoided_all24h_by_s2_days"]):
            raise AssertionError(f"15-day avoided subset count mismatch: {len(avoid15_df)} vs {fr_erco_w3['avoided_all24h_by_s2_days']}")
    if p6_decomp_df is not None:
        for row in p6_decomp_df.to_dict("records"):
            if abs((float(row["under_mean_mw"]) + float(row["over_mean_mw"])) - float(row["total_mae_mw"])) > 0.02:
                raise AssertionError(f"P6 peak Under + Over != Total MAE on {row['scheme']}")
    if eia930_w3_df is not None:
        for g_c, grp in eia930_w3_df.groupby("grid"):
            if grp["n_common_hours"].nunique() != 1 or grp["n_common_days"].nunique() != 1:
                raise AssertionError(f"Non-uniform common sample counts in EIA-930 W3 table for {g_c}")
    mse_ortho_ok = True
    if cap5_df is not None:
        for row in cap5_df.to_dict("records"):
            mse_t = float(row["mse_total"])
            mse_l = float(row["mse_level"])
            mse_s = float(row["mse_shape"])
            if abs(mse_t - (mse_l + mse_s)) > 0.05:
                raise AssertionError(f"MSE orthogonal identity violated on {row['grid']} {row['sample_group']} {row['scheme']}: {mse_t} vs {mse_l + mse_s}")
            if abs((float(row["mse_level_share_pct"]) + float(row["mse_shape_share_pct"])) - 100.0) > 0.05:
                raise AssertionError(f"MSE share sum != 100% on {row['grid']} {row['sample_group']} {row['scheme']}")
    if mse_decomp_df is not None:
        for row in mse_decomp_df.to_dict("records"):
            dt = float(row["delta_mse_total"])
            dl = float(row["delta_mse_level"])
            ds = float(row["delta_mse_shape"])
            if abs(dt - (dl + ds)) > 0.05:
                raise AssertionError(f"Delta MSE orthogonal identity violated on {row['grid']} {row['contrast_label']}: {dt} vs {dl + ds}")
            if abs((float(row["level_share_pct"]) + float(row["shape_share_pct"])) - 100.0) > 0.05:
                raise AssertionError(f"Delta MSE share sum != 100% on {row['grid']} {row['contrast_label']}")
    sep_and_ramp_ok = True
    if ramp_strat_df is not None:
        for row in ramp_strat_df.to_dict("records"):
            if int(row["n_top20_transitions"]) + int(row["n_rest80_transitions"]) != int(row["n_complete24_days"]) * 23:
                raise AssertionError(f"Ramp stratification count mismatch on {row['grid']} {row['window']} {row['scheme']}")
    if sep_lam_df is not None:
        lvl_rows = sep_lam_df[sep_lam_df["row_type"] == "scheme_level"]
        for (g_k, w_k), grp in lvl_rows.groupby(["grid", "window"]):
            if set(grp["lambda_val"].astype(float).tolist()) != {0.0, 0.5, 1.0}:
                raise AssertionError(f"Expected exactly lambda in {{0.0, 0.5, 1.0}} for {g_k} {w_k}")
            if grp["daily_level_mae_mw"].nunique() != 1:
                raise AssertionError(f"daily_level_mae_mw must be identical across lambda in {{0, 0.5, 1}} for {g_k} {w_k}")
            if float(grp["max_abs_shape_sum_mw"].max()) > 1e-8:
                raise AssertionError(f"Daily shape component sum != 0 for {g_k} {w_k}")
            l0_row = grp[grp["lambda_val"] == 0.0].iloc[0]
            if abs(float(l0_row["within23_ramp_mae_mw"]) - float(l0_row["raw_ridge_within23_ramp_mae_mw"])) > 1e-6:
                raise AssertionError(f"LevelOnly within-day 23h ramp identity violated for {g_k} {w_k}")
    if gfs_wx_df is not None:
        for g_k, grp in gfs_wx_df.groupby("grid"):
            if len(grp) != 3:
                raise AssertionError(f"Expected 3 causal GFS weather-input options for {g_k}, got {len(grp)}")
    part9_checks_ok = True
    if peak_dir_df is not None:
        for row in peak_dir_df.to_dict("records"):
            if abs((float(row["peak_under_mean_mw"]) + float(row["peak_over_mean_mw"])) - float(row["daily_peak_mae_mw"])) > 0.02:
                raise AssertionError(f"Daily peak MAE != Under + Over on {row['grid']} {row['window']} {row['scheme']}")
            if abs((float(row["top20_under_mean_mw"]) + float(row["top20_over_mean_mw"])) - float(row["top20_mae_mw"])) > 0.02:
                raise AssertionError(f"Top-20% MAE != Under + Over on {row['grid']} {row['window']} {row['scheme']}")
    if all24_trans_df is not None:
        for row in all24_trans_df.to_dict("records"):
            if row["mae_change_class"] == "INCREASED" and float(row["l05_minus_l1_mae_mw"]) <= 1e-6:
                raise AssertionError("Floating-point tolerance inconsistency in all24h transition table")
    if gfs_xy_df is not None:
        comm_rows = gfs_xy_df[gfs_xy_df["date_scope"] == "common_mm_dd_2022_2025"]
        for g_k, grp in comm_rows.groupby("grid"):
            if grp["n_complete24_days"].nunique() != 1 or len(grp) != 4:
                raise AssertionError(f"Expected 4 years with identical common MM-DD day counts for {g_k}")

    return {
        "strict_json_rfc8259_valid": True,
        "window_label_ndays_parity_passed": True,
        "did_algebraic_identity_passed": True,
        "matched_gap_algebraic_identity_passed": matched_gap_ok,
        "failure_risk_partition_identity_passed": failure_risk_ok,
        "extra_review_checks_passed": extra_review_checks_ok,
        "mse_orthogonal_identity_passed": mse_ortho_ok,
        "sep_shrinkage_and_ramp_checks_passed": sep_and_ramp_ok,
        "part9_peak_all24h_weather_checks_passed": part9_checks_ok,
        "n_paired_bootstrap_rows": int(len(boot_df)),
        "n_did_interaction_rows": int(len(did_df)),
        "n_matched_gap_rows": int(len(matched_gap_df)) if matched_gap_df is not None else 0,
        "n_failure_risk_rows": int(len(failure_risk_df)) if failure_risk_df is not None else 0,
        "n_hac_sensitivity_rows": int(len(hac_sens_df)) if hac_sens_df is not None else 0,
        "n_cap5_rows": int(len(cap5_df)) if cap5_df is not None else 0,
        "n_mse_decomp_rows": int(len(mse_decomp_df)) if mse_decomp_df is not None else 0,
        "n_ramp_strat_rows": int(len(ramp_strat_df)) if ramp_strat_df is not None else 0,
        "n_sep_lambda_rows": int(len(sep_lam_df)) if sep_lam_df is not None else 0,
        "n_gfs_wx_rows": int(len(gfs_wx_df)) if gfs_wx_df is not None else 0,
        "n_peak_dir_rows": int(len(peak_dir_df)) if peak_dir_df is not None else 0,
        "n_all24_trans_rows": int(len(all24_trans_df)) if all24_trans_df is not None else 0,
        "n_gfs_xy_rows": int(len(gfs_xy_df)) if gfs_xy_df is not None else 0,
        "evidence_tier": parsed["evidence_tier"],
    }


def run_post_unlock_decision_and_review_analysis() -> dict[str, Any]:
    cfg = load_config()
    fv = cfg["dispatch"]["final_verification_splits"]
    pub_buf = int(cfg["dispatch"]["load_publication_buffer_hours"])
    s2_tau = 4.0
    over_cost = float(cfg["decision_impact_scenarios"]["over_forecast_cost_per_mwh"])
    ratios = (1.0, 1.5, 2.0, 3.0)

    out_dir = resolve_project_path("results/station4/post_unlock_decision_value")
    out_dir.mkdir(parents=True, exist_ok=True)

    verifications: dict[str, Any] = {
        "evidence_tier": EVIDENCE_TIER,
        "multiple_testing_and_block_disclosure": {
            "all_cost_contrasts_status": "post_unlock_exploratory_unadjusted_p_values",
            "n_total_paired_cost_contrasts": 288,
            "primary_block_definition": (
                "7 contiguous valid scheduled days (`valid_scheduled_days`): non-24h DST transition dates "
                "(2 per year) are excluded by the dispatch schedule, and whole days with 0 valid ground-truth "
                "load hours (2 days in ERCO Dec 2025: 2025-12-04..05; 0 days in ISNE 2025) are dropped prior "
                "to 7-day moving-block resampling. A continuous 7-calendar-day sensitivity check "
                "(`calendar_days`) is persisted alongside in `exp_mod3_block_alignment_sensitivity.csv`."
            ),
        },
    }

    # =========================================================================
    # PART 1: Independent Verification of External Review Findings (M1 & Sec 5)
    # =========================================================================
    erco_rc_none = _load_2025_frame("ERCO", "Ridge_Compact", "none", pub_buf, s2_tau)
    erco_rc_med = _load_2025_frame("ERCO", "Ridge_Compact", "median_28d_complete", pub_buf, s2_tau)
    erco_rc_s2 = _load_2025_frame("ERCO", "Ridge_Compact", "temp_weighted_28d_complete", pub_buf, s2_tau)
    erco_sar_none = _load_2025_frame("ERCO", "SARIMAX_DynamicReg", "none", pub_buf, s2_tau)
    erco_sar_med = _load_2025_frame("ERCO", "SARIMAX_DynamicReg", "median_28d_complete", pub_buf, s2_tau)
    erco_sar_s2 = _load_2025_frame("ERCO", "SARIMAX_DynamicReg", "temp_weighted_28d_complete", pub_buf, s2_tau)

    w1_dates_erco = sorted(erco_rc_none["local_date"].unique().tolist())
    w3_dates_erco = [d for d in w1_dates_erco if d >= "2025-01-30"]

    yt_ew3, yp_rc_n = pivot_hourly_frame_2d(erco_rc_none, w3_dates_erco)
    _, yp_rc_m = pivot_hourly_frame_2d(erco_rc_med, w3_dates_erco)
    _, yp_rc_s = pivot_hourly_frame_2d(erco_rc_s2, w3_dates_erco)
    _, yp_sar_n = pivot_hourly_frame_2d(erco_sar_none, w3_dates_erco)
    _, yp_sar_m = pivot_hourly_frame_2d(erco_sar_med, w3_dates_erco)
    _, yp_sar_s = pivot_hourly_frame_2d(erco_sar_s2, w3_dates_erco)

    v_ew3 = np.isfinite(yt_ew3)
    mae_rc_n = float(np.mean(np.abs(yp_rc_n[v_ew3] - yt_ew3[v_ew3])))
    mae_rc_m = float(np.mean(np.abs(yp_rc_m[v_ew3] - yt_ew3[v_ew3])))
    mae_rc_s = float(np.mean(np.abs(yp_rc_s[v_ew3] - yt_ew3[v_ew3])))
    mae_sar_n = float(np.mean(np.abs(yp_sar_n[v_ew3] - yt_ew3[v_ew3])))
    mae_sar_m = float(np.mean(np.abs(yp_sar_m[v_ew3] - yt_ew3[v_ew3])))
    mae_sar_s = float(np.mean(np.abs(yp_sar_s[v_ew3] - yt_ew3[v_ew3])))

    gap_raw = mae_rc_n - mae_sar_n
    gap_med_vs_sarn = mae_rc_m - mae_sar_n
    gap_s2_vs_sarn = mae_rc_s - mae_sar_n

    m1_matched_pairs = []
    for lbl, pc, pr in (
        ("Ridge(median_28d) vs SARIMAX(none) [uncorrected dynamic ref]", yp_rc_m, yp_sar_n),
        ("Ridge(S2) vs SARIMAX(none) [uncorrected dynamic ref]", yp_rc_s, yp_sar_n),
        ("Ridge(median_28d) vs SARIMAX(median_28d) [both median_28d]", yp_rc_m, yp_sar_m),
        ("Ridge(S2) vs SARIMAX(S2) [both S2]", yp_rc_s, yp_sar_s),
    ):
        dc, dr = compute_daily_mae_series(yt_ew3, pc), compute_daily_mae_series(yt_ew3, pr)
        dm = diebold_mariano_test(dc, dr, horizon_lag=1, hac_max_lag=6)
        bb = paired_block_bootstrap_ci(dc, dr, block_size=7, n_boot=2000, seed=42)
        m1_matched_pairs.append(
            {
                "comparison": lbl,
                "delta_mae_mw": round(float(dm["mean_diff"]), 2),
                "ci95_low_mw": round(float(bb["ci_low"]), 2),
                "ci95_high_mw": round(float(bb["ci_high"]), 2),
                "hln_dm_p": round(float(dm["p_value"]), 4),
            }
        )

    # Cross-grid error structure INCLUDING full-year W1 vs W3 bias & full-month (W1) monthly bias profile
    isne_rc_none = _load_2025_frame("ISNE", "Ridge_Compact", "none", pub_buf, s2_tau)
    w1_dates_isne = sorted(isne_rc_none["local_date"].unique().tolist())
    w3_dates_isne = [d for d in w1_dates_isne if d >= "2025-01-30"]
    yt_iw3, yp_irc_n = pivot_hourly_frame_2d(isne_rc_none, w3_dates_isne)

    err_structure = {}
    for g_lbl, fr_g, yt_g, yp_g, d_w1, d_w3 in (
        ("ERCO", erco_rc_none, yt_ew3, yp_rc_n, w1_dates_erco, w3_dates_erco),
        ("ISNE", isne_rc_none, yt_iw3, yp_irc_n, w1_dates_isne, w3_dates_isne),
    ):
        vg = np.isfinite(yt_g)
        e_flat = (yp_g - yt_g)[vg]
        bias_w3 = float(np.mean(e_flat))
        mae_w3 = float(np.mean(np.abs(e_flat)))
        mse_w3 = float(np.mean(e_flat ** 2))
        e_2d = yp_g - yt_g
        ac_lag2_list = []
        for h in range(24):
            s0, s2 = e_2d[2:, h], e_2d[:-2, h]
            m_ok = np.isfinite(s0) & np.isfinite(s2)
            ac_lag2_list.append(float(np.corrcoef(s0[m_ok], s2[m_ok])[0, 1]))

        # Full-year W1 monthly bias profile (prevents W3's 2-day Jan 30-31 artifact from masquerading as full January!)
        sub_w1 = fr_g[fr_g["local_date"].isin(d_w1)].dropna(subset=["y_true_mw", "y_pred_mw"]).copy()
        sub_w1["month"] = pd.to_datetime(sub_w1["local_date"]).dt.month
        sub_w1["err_mw"] = sub_w1["y_pred_mw"] - sub_w1["y_true_mw"]
        bias_w1 = float(sub_w1["err_mw"].mean())
        mae_w1 = float(sub_w1["err_mw"].abs().mean())

        monthly_bias_w1 = {}
        for mo, grp in sub_w1.groupby("month"):
            monthly_bias_w1[f"2025-{int(mo):02d}"] = {
                "n_days": int(grp["local_date"].nunique()),
                "mean_bias_pred_minus_true_mw": round(float(grp["err_mw"].mean()), 2),
            }
        m_vals = [v["mean_bias_pred_minus_true_mw"] for v in monthly_bias_w1.values()]

        sub_jan_w3 = sub_w1[(sub_w1["local_date"].isin(d_w3)) & (sub_w1["month"] == 1)]
        err_structure[g_lbl] = {
            "w1_full_year_mae_mw": round(mae_w1, 2),
            "w1_full_year_mean_bias_mw": round(bias_w1, 2),
            "w3_mae_mw": round(mae_w3, 2),
            "w3_mean_bias_mw": round(bias_w3, 2),
            "w3_abs_bias_to_mae_ratio_pct": round(100.0 * abs(bias_w3) / mae_w3, 2),
            "w3_bias_sq_to_mse_share_pct": round(100.0 * (bias_w3 ** 2) / mse_w3, 2),
            "w3_centered_resid_std_mw": round(float(np.std(e_flat)), 2),
            "w3_mean_same_hour_lag2d_autocorr": round(float(np.mean(ac_lag2_list)), 3),
            "w1_n_positive_bias_months": int(sum(v > 0.0 for v in m_vals)),
            "w1_n_negative_bias_months": int(sum(v < 0.0 for v in m_vals)),
            "w1_monthly_bias_min_max_mw": [round(min(m_vals), 2), round(max(m_vals), 2)],
            "jan_w3_only_jan30_31_artifact_check": {
                "n_days": int(sub_jan_w3["local_date"].nunique()),
                "mean_bias_pred_minus_true_mw": round(float(sub_jan_w3["err_mw"].mean()), 2),
            },
            "w1_full_year_monthly_bias_pred_minus_true": monthly_bias_w1,
        }

    verifications["module1_erco_w3_gap_audit"] = {
        "ridge_none_mae_mw": round(mae_rc_n, 2),
        "ridge_median28d_mae_mw": round(mae_rc_m, 2),
        "ridge_s2_mae_mw": round(mae_rc_s, 2),
        "sarimax_none_mae_mw": round(mae_sar_n, 2),
        "sarimax_median28d_mae_mw": round(mae_sar_m, 2),
        "sarimax_s2_mae_mw": round(mae_sar_s, 2),
        "median28d_rel_reduction_vs_ridge_none_pct": round(100.0 * (mae_rc_m - mae_rc_n) / mae_rc_n, 2),
        "s2_rel_reduction_vs_ridge_none_pct": round(100.0 * (mae_rc_s - mae_rc_n) / mae_rc_n, 2),
        "raw_gap_ridge_minus_sarimax_none_mw": round(gap_raw, 2),
        "med28d_gap_vs_sarimax_none_mw": round(gap_med_vs_sarn, 2),
        "s2_gap_vs_sarimax_none_mw": round(gap_s2_vs_sarn, 2),
        "point_gap_reduction_s2_vs_sarimax_none_pct": round(100.0 * (gap_raw - gap_s2_vs_sarn) / gap_raw, 2),
        "matched_and_reference_comparisons": m1_matched_pairs,
        "cross_grid_error_structure_diagnostic": err_structure,
    }

    # 1B. Section 5.1: ERCO Extreme-Heat Threshold (40.7375°C vs 40.55°C) & 80 Top-1% Load Hours
    df_erco = pd.read_csv(resolve_project_path("data/processed/erco_hourly_2021_2025.csv"))
    sa_e = build_day_ahead_dispatch_schedule(df_erco, 10, pub_buf, 360)
    sg_e = filter_schedule_by_complete_columns(df_erco, sa_e, ("fcst_temp_d1_c", "fcst_temp_d2_c"))
    tr_e = slice_schedule_by_date(sg_e, fv["final_train_start"], fv["final_train_end"])
    te_e = slice_schedule_by_date(sg_e, fv["final_test_start"], fv["final_test_end"])

    td2_all = df_erco["fcst_temp_d2_c"].to_numpy(dtype=float)
    tr_tmax = [float(np.max(td2_all[row])) for row in tr_e.target_indices_2d]
    exact_hot_p95 = float(np.quantile(tr_tmax, 0.95))

    w3_mask_sched = np.array([d >= "2025-01-30" for d in te_e.target_dates], dtype=bool)
    w3_td2_daily_max = [float(np.max(td2_all[row])) for row in te_e.target_indices_2d[w3_mask_sched]]
    w3_dates_arr = np.array(te_e.target_dates)[w3_mask_sched]
    max_idx_w3 = int(np.argmax(w3_td2_daily_max))

    erco_w3_valid = erco_rc_none[erco_rc_none["local_date"].isin(w3_dates_erco)].dropna(subset=["y_true_mw"]).copy()
    q99_erco_w3 = float(np.quantile(erco_w3_valid["y_true_mw"].to_numpy(dtype=float), 0.99))
    top1_df = erco_w3_valid[erco_w3_valid["y_true_mw"] >= q99_erco_w3].copy()
    top1_months = sorted(pd.to_datetime(top1_df["local_date"]).dt.month.unique().tolist())

    verifications["section_5_1_erco_extreme_heat_threshold_audit"] = {
        "train_2022_2024_gfs_d2_tmax_p95_exact_c": round(exact_hot_p95, 4),
        "test_2025_w3_max_gfs_d2_tmax_c": round(float(w3_td2_daily_max[max_idx_w3]), 4),
        "test_2025_w3_max_gfs_d2_date": str(w3_dates_arr[max_idx_w3]),
        "n_w3_days_triggering_gfs_hot_p95": int(sum(x >= exact_hot_p95 for x in w3_td2_daily_max)),
        "top1_load_threshold_mw": round(q99_erco_w3, 2),
        "n_top1_hours": int(len(top1_df)),
        "n_top1_unique_days": int(top1_df["local_date"].nunique()),
        "top1_calendar_months": top1_months,
        "top1_hourly_gfs_forecast_temp_mean_min_max_c": [
            round(float(top1_df["gfs_forecast_temp_c"].mean()), 2),
            round(float(top1_df["gfs_forecast_temp_c"].min()), 2),
            round(float(top1_df["gfs_forecast_temp_c"].max()), 2),
        ],
        "top1_hourly_era5_reanalysis_temp_mean_min_max_c": [
            round(float(top1_df["era5_temp_c"].mean()), 2),
            round(float(top1_df["era5_temp_c"].min()), 2),
            round(float(top1_df["era5_temp_c"].max()), 2),
        ],
    }

    # 1C. Section 5.2: Cross-Year Evaluation Window Alignment (dynamic day-count labels!)
    isne_sd_2024 = _load_2024_base_frame("ISNE", "SimilarDay_Expanding_K5")
    isne_rc_2024 = _load_2024_base_frame("ISNE", "Ridge_Compact")
    d24_mardec = sorted([d for d in isne_rc_2024["local_date"].unique().tolist() if d >= "2024-03-01"])

    isne_sd_2025 = _load_2025_frame("ISNE", "SimilarDay_Expanding_K5", "none", pub_buf, s2_tau)
    d25_janfeb = [d for d in w1_dates_isne if d < "2025-03-01"]
    d25_mardec = [d for d in w1_dates_isne if d >= "2025-03-01"]

    window_align_rows = []
    for period_prefix, fr_sd, fr_rc, d_list in (
        ("2024_MarDec", isne_sd_2024, isne_rc_2024, d24_mardec),
        ("2025_FullYear_W1", isne_sd_2025, isne_rc_none, w1_dates_isne),
        ("2025_JanFeb", isne_sd_2025, isne_rc_none, d25_janfeb),
        ("2025_MarDec", isne_sd_2025, isne_rc_none, d25_mardec),
    ):
        period_lbl = f"{period_prefix}_{len(d_list)}d"
        yt_s, yp_sd = pivot_hourly_frame_2d(fr_sd, d_list)
        _, yp_rc = pivot_hourly_frame_2d(fr_rc, d_list)
        dsd = compute_daily_mae_series(yt_s, yp_sd)
        drc = compute_daily_mae_series(yt_s, yp_rc)
        dm = diebold_mariano_test(dsd, drc, horizon_lag=1, hac_max_lag=6)
        bb = paired_block_bootstrap_ci(dsd, drc, block_size=7, n_boot=2000, seed=42)
        vh = np.isfinite(yt_s)
        window_align_rows.append(
            {
                "evidence_tier": EVIDENCE_TIER,
                "grid": "ISNE",
                "period": period_lbl,
                "n_days": len(d_list),
                "n_valid_hours": int(np.sum(vh)),
                "similarday_hourly_mae_mw": round(float(np.mean(np.abs(yp_sd[vh] - yt_s[vh]))), 2),
                "ridge_hourly_mae_mw": round(float(np.mean(np.abs(yp_rc[vh] - yt_s[vh]))), 2),
                "delta_daily_mae_sd_minus_ridge_mw": round(float(dm["mean_diff"]), 2),
                "ci95_low_mw": round(float(bb["ci_low"]), 2),
                "ci95_high_mw": round(float(bb["ci_high"]), 2),
                "hln_dm_p_unadjusted": round(float(dm["p_value"]), 4),
            }
        )
    window_df = pd.DataFrame(window_align_rows)
    window_df.to_csv(out_dir / "exp_post_cross_year_window_alignment.csv", index=False)

    d_24_md = float(window_align_rows[0]["delta_daily_mae_sd_minus_ridge_mw"])
    d_25_w1 = float(window_align_rows[1]["delta_daily_mae_sd_minus_ridge_mw"])
    d_25_md = float(window_align_rows[3]["delta_daily_mae_sd_minus_ridge_mw"])
    apparent_shift = d_25_w1 - d_24_md
    janfeb_window_addition_shift = d_25_w1 - d_25_md
    same_season_shift = d_25_md - d_24_md

    verifications["section_5_2_isne_similarday_window_alignment"] = {
        "periods": window_align_rows,
        "apparent_shift_2024mardec_to_2025w1_mw": round(apparent_shift, 2),
        "janfeb_window_addition_component_mw": round(janfeb_window_addition_shift, 2),
        "janfeb_window_addition_share_pct": round(100.0 * janfeb_window_addition_shift / apparent_shift, 2),
        "same_season_mardec_cross_year_component_mw": round(same_season_shift, 2),
        "same_season_mardec_cross_year_share_pct": round(100.0 * same_season_shift / apparent_shift, 2),
    }

    # 1D. Section 5.3: ERCO 2025 LSTM Early-Year (W2: Jan 1-29) Cumulative Gap Concentration
    erco_lstm_none = _load_2025_frame("ERCO", "LSTM_FullRefit_3SeedEns", "none", pub_buf, s2_tau)
    yt_ew1, yp_lstm_w1 = pivot_hourly_frame_2d(erco_lstm_none, w1_dates_erco)
    _, yp_rc_w1 = pivot_hourly_frame_2d(erco_rc_none, w1_dates_erco)
    d_lstm = compute_daily_mae_series(yt_ew1, yp_lstm_w1)
    d_rc = compute_daily_mae_series(yt_ew1, yp_rc_w1)
    valid_d = np.isfinite(d_lstm) & np.isfinite(d_rc)
    diff_d = d_lstm - d_rc
    is_w2_day = np.array([d <= "2025-01-29" for d in w1_dates_erco], dtype=bool)

    cum_gap_all = float(np.sum(diff_d[valid_d]))
    cum_gap_w2 = float(np.sum(diff_d[valid_d & is_w2_day]))
    cum_gap_w3 = float(np.sum(diff_d[valid_d & (~is_w2_day)]))
    dm_w3_lr = diebold_mariano_test(d_lstm[~is_w2_day], d_rc[~is_w2_day], horizon_lag=1, hac_max_lag=6)
    bb_w3_lr = paired_block_bootstrap_ci(d_lstm[~is_w2_day], d_rc[~is_w2_day], block_size=7, n_boot=2000, seed=42)

    verifications["section_5_3_erco_lstm_jan_w2_concentration"] = {
        "n_valid_days_w1": int(np.sum(valid_d)),
        "n_valid_days_w2": int(np.sum(valid_d & is_w2_day)),
        "n_valid_days_w3": int(np.sum(valid_d & (~is_w2_day))),
        "cum_daily_mae_gap_w1_mw_days": round(cum_gap_all, 2),
        "cum_daily_mae_gap_w2_jan1_29_mw_days": round(cum_gap_w2, 2),
        "cum_daily_mae_gap_w3_jan30_dec31_mw_days": round(cum_gap_w3, 2),
        "w2_share_of_annual_cum_gap_pct": round(100.0 * cum_gap_w2 / cum_gap_all, 2),
        "w2_days_share_of_year_pct": round(100.0 * np.sum(valid_d & is_w2_day) / np.sum(valid_d), 2),
        "w2_mean_daily_gap_mw": round(float(np.mean(diff_d[valid_d & is_w2_day])), 2),
        "w3_mean_daily_gap_mw": round(float(dm_w3_lr["mean_diff"]), 2),
        "w3_ci95_mw": [round(float(bb_w3_lr["ci_low"]), 2), round(float(bb_w3_lr["ci_high"]), 2)],
        "w3_hln_dm_p_unadjusted": round(float(dm_w3_lr["p_value"]), 4),
        "causal_attribution_boundary": (
            "Descriptive temporal concentration only: Jan 1-29 (W2) simultaneously spans the annual train->test "
            "deployment transition, winter heating load regime, and specific cold-front days without an isolated "
            "single-factor counterfactual."
        ),
    }

    # =========================================================================
    # PART 2: Module 3.1 — Asymmetric Cost Sensitivity & Bidirectional Break-Even Ratio
    # =========================================================================
    asym_rows: list[dict[str, Any]] = []
    core_models = [
        "Ridge_Compact",
        "SARIMAX_DynamicReg",
        "HistGB_Compact",
        "LSTM_FullRefit_3SeedEns",
        "SimilarDay_Expanding_K5",
    ]
    all_rules = ["none", "median_28d_complete", "temp_weighted_28d_complete", "mean_28d_complete"]

    for grid, w1_d, w3_d in (("ERCO", w1_dates_erco, w3_dates_erco), ("ISNE", w1_dates_isne, w3_dates_isne)):
        for w_lbl, w_dates in (("W1", w1_d), ("W3", w3_d)):
            fr_ref_rc = _load_2025_frame(grid, "Ridge_Compact", "none", pub_buf, s2_tau)
            yt_ref, yp_ref_rc = pivot_hourly_frame_2d(fr_ref_rc, w_dates)
            ref_rc_costs = {
                r: evaluate_decision_impact(
                    yt_ref, yp_ref_rc, params=BalancingCostParams(over_cost * r, over_cost)
                )["total_cost_usd"]
                for r in ratios
            }

            for m_id in core_models:
                fr_m_none = _load_2025_frame(grid, m_id, "none", pub_buf, s2_tau)
                yt_m0, yp_m0 = pivot_hourly_frame_2d(fr_m_none, w_dates)
                vm0 = np.isfinite(yt_m0) & np.isfinite(yp_m0)
                err_m0 = yp_m0[vm0] - yt_m0[vm0]
                mae_m0 = float(np.mean(np.abs(err_m0)))
                u_m0 = float(np.mean(np.maximum(0.0, -err_m0)))
                o_m0 = float(np.mean(np.maximum(0.0, err_m0)))
                m0_costs = {
                    r: evaluate_decision_impact(
                        yt_m0, yp_m0, params=BalancingCostParams(over_cost * r, over_cost)
                    )["total_cost_usd"]
                    for r in ratios
                }

                for rule in all_rules:
                    fr_cur = _load_2025_frame(grid, m_id, rule, pub_buf, s2_tau)
                    yt_c, yp_c = pivot_hourly_frame_2d(fr_cur, w_dates)
                    vc = np.isfinite(yt_c) & np.isfinite(yp_c)
                    err = yp_c[vc] - yt_c[vc]
                    mae_c = float(np.mean(np.abs(err)))
                    bias_c = float(np.mean(err))
                    u_c = float(np.mean(np.maximum(0.0, -err)))
                    o_c = float(np.mean(np.maximum(0.0, err)))

                    d_u = u_c - u_m0
                    d_o = o_c - o_m0
                    be_info = (
                        {"r_star": None, "crossover_direction": "baseline_self"}
                        if rule == "none"
                        else compute_breakeven_asymmetry_ratio(d_u, d_o)
                    )

                    row_out: dict[str, Any] = {
                        "evidence_tier": EVIDENCE_TIER,
                        "grid": grid,
                        "window": w_lbl,
                        "model_id": m_id,
                        "correction_rule": rule,
                        "n_valid_hours": int(np.sum(vc)),
                        "mae_mw": round(mae_c, 2),
                        "rel_mae_vs_model_none_pct": round(100.0 * (mae_c - mae_m0) / mae_m0, 2),
                        "bias_mw": round(bias_c, 2),
                        "under_mean_mw": round(u_c, 2),
                        "over_mean_mw": round(o_c, 2),
                        "delta_under_vs_model_none_mw": round(d_u, 2),
                        "delta_over_vs_model_none_mw": round(d_o, 2),
                        "under_share_of_mae_pct": round(100.0 * u_c / max(mae_c, 1e-9), 2),
                        "breakeven_asymmetry_ratio_vs_model_none": be_info["r_star"],
                        "breakeven_crossover_direction": be_info["crossover_direction"],
                    }
                    for r in ratios:
                        di = evaluate_decision_impact(
                            yt_c, yp_c, params=BalancingCostParams(over_cost * r, over_cost)
                        )
                        c_tot = di["total_cost_usd"]
                        row_out[f"cost_r{r:.1f}_usd_per_hr"] = round(di["cost_usd_per_hour"], 2)
                        row_out[f"rel_cost_r{r:.1f}_vs_model_none_pct"] = round(
                            100.0 * (c_tot - m0_costs[r]) / m0_costs[r], 2
                        )
                        row_out[f"rel_cost_r{r:.1f}_vs_ridge_none_pct"] = round(
                            100.0 * (c_tot - ref_rc_costs[r]) / ref_rc_costs[r], 2
                        )
                    asym_rows.append(row_out)

    asym_df = pd.DataFrame(asym_rows)
    asym_df.to_csv(out_dir / "exp_mod3_asymmetric_cost_decomposition.csv", index=False)

    sec31_check = {}
    for g in ("ERCO", "ISNE"):
        r_med = asym_df[
            (asym_df["grid"] == g)
            & (asym_df["window"] == "W3")
            & (asym_df["model_id"] == "Ridge_Compact")
            & (asym_df["correction_rule"] == "median_28d_complete")
        ].iloc[0]
        r_val = r_med["breakeven_asymmetry_ratio_vs_model_none"]
        sec31_check[g] = {
            "rel_mae_pct": float(r_med["rel_mae_vs_model_none_pct"]),
            "rel_cost_r1.0_pct": float(r_med["rel_cost_r1.0_vs_model_none_pct"]),
            "rel_cost_r1.5_pct": float(r_med["rel_cost_r1.5_vs_model_none_pct"]),
            "rel_cost_r2.0_pct": float(r_med["rel_cost_r2.0_vs_model_none_pct"]),
            "rel_cost_r3.0_pct": float(r_med["rel_cost_r3.0_vs_model_none_pct"]),
            "breakeven_ratio_r_star": float(r_val) if pd.notna(r_val) else None,
            "breakeven_crossover_direction": str(r_med["breakeven_crossover_direction"]),
            "delta_under_mw": float(r_med["delta_under_vs_model_none_mw"]),
            "delta_over_mw": float(r_med["delta_over_vs_model_none_mw"]),
        }
    verifications["section_3_1_ridge_w3_cost_sensitivity_check"] = sec31_check

    # =========================================================================
    # PART 3: Module 3.2 & 3.3 — Groups A–F, Direct DID Interaction & Sensitivity
    # =========================================================================
    factorial_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []
    did_rows: list[dict[str, Any]] = []
    block_sens_rows: list[dict[str, Any]] = []
    mech_rows: list[dict[str, Any]] = []

    group_defs = [
        ("A", "none", False),
        ("B", "median_28d_complete", False),
        ("C", "temp_weighted_28d_complete", False),
        ("D", "none", True),
        ("E", "median_28d_complete", True),
        ("F", "temp_weighted_28d_complete", True),
    ]

    for grid, w1_d, w3_d in (("ERCO", w1_dates_erco, w3_dates_erco), ("ISNE", w1_dates_isne, w3_dates_isne)):
        for m_id in core_models:
            fr24_raw = _load_2024_base_frame(grid, m_id)
            fr24_none = apply_causal_error_correction(fr24_raw, rule="none", load_pub_buffer_hours=pub_buf)
            fr24_med = apply_causal_error_correction(fr24_none, rule="median_28d_complete", load_pub_buffer_hours=pub_buf)
            fr24_s2 = apply_causal_error_correction(
                fr24_none, rule="temp_weighted_28d_complete", load_pub_buffer_hours=pub_buf, temp_weight_tau_c=s2_tau
            )
            matched_2024 = assert_matched_calibration_residuals(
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

            fr25_by_rule = {
                r_key: _load_2025_frame(grid, m_id, r_key, pub_buf, s2_tau)
                for r_key in ("none", "median_28d_complete", "temp_weighted_28d_complete")
            }

            for w_lbl, w_dates in (("W1", w1_d), ("W3", w3_d)):
                for r in ratios:
                    params_r = BalancingCostParams(under_forecast_cost_per_mwh=over_cost * r, over_forecast_cost_per_mwh=over_cost)
                    shifts_by_rule = {
                        r_key: calibrate_newsvendor_shift(yt_cal, yp_cal, params=params_r, per_horizon=True)
                        for r_key, (yt_cal, yp_cal) in matched_2024.items()
                    }

                    cost_2d_by_grp: dict[str, np.ndarray] = {}
                    tot_by_grp: dict[str, float] = {}
                    for grp_code, r_key, use_nv in group_defs:
                        yt_w, yp_w = pivot_hourly_frame_2d(fr25_by_rule[r_key], w_dates)
                        sh_vec = shifts_by_rule[r_key] if use_nv else np.zeros(24, dtype=float)
                        yp_dec = yp_w + sh_vec[None, :]
                        c_2d = _hourly_cost_2d(yt_w, yp_dec, ratio=r, over_cost=over_cost)
                        di = evaluate_decision_impact(yt_w, yp_dec, params=params_r)
                        cost_2d_by_grp[grp_code] = c_2d
                        tot_by_grp[grp_code] = di["total_cost_usd"]

                        vh = np.isfinite(yt_w) & np.isfinite(yp_dec)
                        err_dec = yp_dec[vh] - yt_w[vh]
                        factorial_rows.append(
                            {
                                "evidence_tier": EVIDENCE_TIER,
                                "grid": grid,
                                "window": w_lbl,
                                "model_id": m_id,
                                "asymmetry_ratio": r,
                                "group": grp_code,
                                "forecast_correction": r_key,
                                "newsvendor_calibrated": use_nv,
                                "mean_2024_nv_shift_mw": round(float(np.mean(sh_vec)), 2),
                                "n_valid_hours": int(np.sum(vh)),
                                "decision_mae_mw": round(float(np.mean(np.abs(err_dec))), 2),
                                "decision_bias_mw": round(float(np.mean(err_dec)), 2),
                                "under_mean_mw": round(float(np.mean(np.maximum(0.0, -err_dec))), 2),
                                "over_mean_mw": round(float(np.mean(np.maximum(0.0, err_dec))), 2),
                                "realized_under_rate_pct": round(float(100.0 * np.mean(err_dec < 0.0)), 2),
                                "target_nv_under_rate_pct": round(100.0 * (1.0 - params_r.critical_fractile), 2),
                                "cost_usd_per_hour": round(di["cost_usd_per_hour"], 2),
                                "total_cost_usd": round(di["total_cost_usd"], 1),
                                "rel_cost_vs_group_A_pct": round(
                                    100.0 * (di["total_cost_usd"] - tot_by_grp["A"]) / tot_by_grp["A"], 2
                                ),
                            }
                        )

                    if m_id == "Ridge_Compact" or r == 2.0:
                        for contrast_lbl, g_cand, g_ref in (
                            ("B_vs_A (median_28d vs raw, uncalibrated)", "B", "A"),
                            ("C_vs_A (S2 vs raw, uncalibrated)", "C", "A"),
                            ("C_vs_B (S2 vs median_28d, uncalibrated)", "C", "B"),
                            ("D_vs_A (Newsvendor only vs raw)", "D", "A"),
                            ("E_vs_D (median_28d+NV vs raw+NV)", "E", "D"),
                            ("F_vs_D (S2+NV vs raw+NV)", "F", "D"),
                            ("F_vs_E (S2+NV vs median_28d+NV)", "F", "E"),
                            ("E_vs_B (NV marginal gain on median_28d)", "E", "B"),
                            ("F_vs_C (NV marginal gain on S2)", "F", "C"),
                        ):
                            bs = _paired_cost_block_bootstrap(
                                cost_2d_by_grp[g_cand],
                                cost_2d_by_grp[g_ref],
                                dates=w_dates,
                                block_alignment="valid_scheduled_days",
                                block_size=7,
                                n_boot=2000,
                                seed=42,
                            )
                            boot_rows.append(
                                {
                                    "evidence_tier": EVIDENCE_TIER,
                                    "grid": grid,
                                    "window": w_lbl,
                                    "model_id": m_id,
                                    "asymmetry_ratio": r,
                                    "contrast": contrast_lbl,
                                    "n_valid_days": int(bs["n_valid_days"]),
                                    "n_valid_hours": int(bs["n_valid_hours"]),
                                    "delta_cost_usd_per_hour": round(bs["delta_cost_usd_per_hour"], 2),
                                    "ci95_usd_per_hr_low": round(bs["ci95_usd_per_hour_low"], 2),
                                    "ci95_usd_per_hr_high": round(bs["ci95_usd_per_hour_high"], 2),
                                    "rel_total_cost_change_pct": round(bs["rel_cost_change_pct"], 2),
                                    "ci95_rel_pct_low": round(bs["ci95_rel_pct_low"], 2),
                                    "ci95_rel_pct_high": round(bs["ci95_rel_pct_high"], 2),
                                    "boot_p_unadjusted": round(bs["boot_p"], 4),
                                    "hln_dm_p_unadjusted": round(bs["hln_dm_p"], 4),
                                }
                            )

                        # Direct 2x2 Difference-in-Differences (interaction) tests in USD/hour
                        for did_lbl, g_pt, g_pc, g_qt, g_qc in (
                            ("DID_median28d_x_NV [(E-D)-(B-A)]", "E", "D", "B", "A"),
                            ("DID_S2_x_NV [(F-D)-(C-A)]", "F", "D", "C", "A"),
                            ("DID_S2_vs_median28d_x_NV [(F-E)-(C-B)]", "F", "E", "C", "B"),
                        ):
                            did_res = _paired_did_interaction_block_bootstrap(
                                cost_2d_by_grp[g_pt],
                                cost_2d_by_grp[g_pc],
                                cost_2d_by_grp[g_qt],
                                cost_2d_by_grp[g_qc],
                                dates=w_dates,
                                block_alignment="valid_scheduled_days",
                                block_size=7,
                                n_boot=2000,
                                seed=42,
                            )
                            att_val = did_res["attenuation_vs_abs_uncalibrated_pct"]
                            did_rows.append(
                                {
                                    "evidence_tier": EVIDENCE_TIER,
                                    "grid": grid,
                                    "window": w_lbl,
                                    "model_id": m_id,
                                    "asymmetry_ratio": r,
                                    "interaction_id": did_lbl,
                                    "block_alignment": "valid_scheduled_days",
                                    "n_valid_days": int(did_res["n_valid_days"]),
                                    "n_block_axis_days": int(did_res["n_block_axis_days"]),
                                    "n_valid_hours": int(did_res["n_valid_hours"]),
                                    "calibrated_effect_usd_per_hr": round(did_res["calibrated_effect_usd_per_hr"], 2),
                                    "uncalibrated_effect_usd_per_hr": round(did_res["uncalibrated_effect_usd_per_hr"], 2),
                                    "did_interaction_usd_per_hr": round(did_res["did_interaction_usd_per_hr"], 2),
                                    "ci95_did_usd_per_hr_low": round(did_res["ci95_did_usd_per_hr_low"], 2),
                                    "ci95_did_usd_per_hr_high": round(did_res["ci95_did_usd_per_hr_high"], 2),
                                    "attenuation_vs_abs_uncalibrated_pct": (
                                        round(att_val, 2) if math.isfinite(att_val) else None
                                    ),
                                    "boot_p_unadjusted": round(did_res["boot_p"], 4),
                                    "hln_dm_p_unadjusted": round(did_res["hln_dm_p"], 4),
                                }
                            )

                    # Block-alignment sensitivity check (`valid_scheduled_days` vs `calendar_days`) on Ridge r=2.0
                    if m_id == "Ridge_Compact" and r == 2.0:
                        for align_mode in ("valid_scheduled_days", "calendar_days"):
                            for c_lbl, g1, g0 in (
                                ("B_vs_A", "B", "A"),
                                ("C_vs_A", "C", "A"),
                                ("D_vs_A", "D", "A"),
                                ("E_vs_D", "E", "D"),
                                ("F_vs_D", "F", "D"),
                                ("F_vs_E", "F", "E"),
                            ):
                                bs_a = _paired_cost_block_bootstrap(
                                    cost_2d_by_grp[g1],
                                    cost_2d_by_grp[g0],
                                    dates=w_dates,
                                    block_alignment=align_mode,
                                    block_size=7,
                                    n_boot=2000,
                                    seed=42,
                                )
                                block_sens_rows.append(
                                    {
                                        "evidence_tier": EVIDENCE_TIER,
                                        "grid": grid,
                                        "window": w_lbl,
                                        "model_id": m_id,
                                        "asymmetry_ratio": r,
                                        "item": c_lbl,
                                        "block_alignment": align_mode,
                                        "n_valid_days": int(bs_a["n_valid_days"]),
                                        "n_block_axis_days": int(bs_a["n_block_axis_days"]),
                                        "point_usd_per_hr": round(bs_a["delta_cost_usd_per_hour"], 2),
                                        "ci95_low_usd_per_hr": round(bs_a["ci95_usd_per_hour_low"], 2),
                                        "ci95_high_usd_per_hr": round(bs_a["ci95_usd_per_hour_high"], 2),
                                        "boot_p_unadjusted": round(bs_a["boot_p"], 4),
                                    }
                                )
                            for d_lbl, g_pt, g_pc, g_qt, g_qc in (
                                ("DID_median28d_x_NV [(E-D)-(B-A)]", "E", "D", "B", "A"),
                                ("DID_S2_x_NV [(F-D)-(C-A)]", "F", "D", "C", "A"),
                            ):
                                dr_a = _paired_did_interaction_block_bootstrap(
                                    cost_2d_by_grp[g_pt],
                                    cost_2d_by_grp[g_pc],
                                    cost_2d_by_grp[g_qt],
                                    cost_2d_by_grp[g_qc],
                                    dates=w_dates,
                                    block_alignment=align_mode,
                                    block_size=7,
                                    n_boot=2000,
                                    seed=42,
                                )
                                block_sens_rows.append(
                                    {
                                        "evidence_tier": EVIDENCE_TIER,
                                        "grid": grid,
                                        "window": w_lbl,
                                        "model_id": m_id,
                                        "asymmetry_ratio": r,
                                        "item": d_lbl,
                                        "block_alignment": align_mode,
                                        "n_valid_days": int(dr_a["n_valid_days"]),
                                        "n_block_axis_days": int(dr_a["n_block_axis_days"]),
                                        "point_usd_per_hr": round(dr_a["did_interaction_usd_per_hr"], 2),
                                        "ci95_low_usd_per_hr": round(dr_a["ci95_did_usd_per_hr_low"], 2),
                                        "ci95_high_usd_per_hr": round(dr_a["ci95_did_usd_per_hr_high"], 2),
                                        "boot_p_unadjusted": round(dr_a["boot_p"], 4),
                                    }
                                )

                    # Ex-post 2025 quantile diagnostic reference (explicitly uses future 2025 residuals for
                    # post-hoc decomposition into ex-post 2025 quantile loss + finite-sample/cross-year shift gap)
                    if w_lbl == "W3" and r == 2.0:
                        q_star = params_r.critical_fractile
                        for r_key, nv_grp in (("none", "D"), ("median_28d_complete", "E"), ("temp_weighted_28d_complete", "F")):
                            yt_w, yp_w = pivot_hourly_frame_2d(fr25_by_rule[r_key], w_dates)
                            resid_2025 = yt_w - yp_w
                            expost25_shift_24 = np.array(
                                [float(np.quantile(resid_2025[np.isfinite(resid_2025[:, h]), h], q_star)) for h in range(24)]
                            )
                            cal24_shift_24 = shifts_by_rule[r_key]

                            di_raw = evaluate_decision_impact(yt_w, yp_w, params=params_r)
                            di_cal24 = evaluate_decision_impact(yt_w, yp_w + cal24_shift_24[None, :], params=params_r)
                            di_expost25 = evaluate_decision_impact(yt_w, yp_w + expost25_shift_24[None, :], params=params_r)

                            vr = np.isfinite(resid_2025)
                            r_flat = resid_2025[vr]
                            yp_cal_dec = (yp_w + cal24_shift_24[None, :])[vr]
                            yt_flat = yt_w[vr]
                            mech_rows.append(
                                {
                                    "evidence_tier": EVIDENCE_TIER,
                                    "grid": grid,
                                    "window": "W3",
                                    "model_id": m_id,
                                    "correction_rule": r_key,
                                    "calibrated_group": nv_grp,
                                    "resid_2025_mean_under_bias_mw": round(float(np.mean(r_flat)), 2),
                                    "resid_2025_centered_std_mw": round(float(np.std(r_flat)), 2),
                                    "resid_2025_iqr_mw": round(float(np.quantile(r_flat, 0.75) - np.quantile(r_flat, 0.25)), 2),
                                    "mean_2024_cal_shift_mw": round(float(np.mean(cal24_shift_24)), 2),
                                    "mean_expost_2025_ref_shift_mw": round(float(np.mean(expost25_shift_24)), 2),
                                    "mean_abs_shift_gap_2024_vs_expost2025_mw": round(
                                        float(np.mean(np.abs(cal24_shift_24 - expost25_shift_24))), 2
                                    ),
                                    "realized_cal24_under_rate_pct": round(float(100.0 * np.mean(yt_flat > yp_cal_dec)), 2),
                                    "target_under_rate_pct": 33.33,
                                    "raw_cost_usd_per_hr": round(di_raw["cost_usd_per_hour"], 2),
                                    "cal24_cost_usd_per_hr": round(di_cal24["cost_usd_per_hour"], 2),
                                    "expost_2025_quantile_ref_cost_usd_per_hr": round(di_expost25["cost_usd_per_hour"], 2),
                                    "finite_sample_and_drift_gap_usd_per_hr": round(
                                        di_cal24["cost_usd_per_hour"] - di_expost25["cost_usd_per_hour"], 2
                                    ),
                                }
                            )

    # Temperature-bin residual & Law of Total Variance diagnostic on ERCO W3 Ridge_Compact
    temp_bin_rows: list[dict[str, Any]] = []
    law_of_total_var: dict[str, Any] = {}
    for r_key in ("none", "median_28d_complete", "temp_weighted_28d_complete"):
        fr_tb = _load_2025_frame("ERCO", "Ridge_Compact", r_key, pub_buf, s2_tau)
        sub_tb = fr_tb[fr_tb["local_date"].isin(w3_dates_erco)].dropna(subset=["y_true_mw", "y_pred_mw"]).copy()
        sub_tb["under_resid_mw"] = sub_tb["y_true_mw"] - sub_tb["y_pred_mw"]
        e_all = sub_tb["under_resid_mw"].to_numpy(dtype=float)
        tot_var = float(np.var(e_all))
        mu_all = float(np.mean(e_all))
        within_var = 0.0
        between_var = 0.0
        for bin_lbl, lo_c, hi_c in (
            ("cool_lt_18C", -100.0, 18.0),
            ("mild_18_to_25C", 18.0, 25.0),
            ("warm_25_to_32C", 25.0, 32.0),
            ("hot_ge_32C", 32.0, 100.0),
        ):
            m_b = (sub_tb["gfs_forecast_temp_c"] >= lo_c) & (sub_tb["gfs_forecast_temp_c"] < hi_c)
            rb = sub_tb.loc[m_b, "under_resid_mw"].to_numpy(dtype=float)
            w_k = float(len(rb) / len(e_all))
            within_var += w_k * float(np.var(rb))
            between_var += w_k * ((float(np.mean(rb)) - mu_all) ** 2)
            temp_bin_rows.append(
                {
                    "correction_rule": r_key,
                    "gfs_temp_bin": bin_lbl,
                    "n_hours": int(len(rb)),
                    "weight": round(w_k, 4),
                    "mean_under_bias_mw": round(float(np.mean(rb)), 2),
                    "centered_std_mw": round(float(np.std(rb)), 2),
                    "iqr_mw": round(float(np.quantile(rb, 0.75) - np.quantile(rb, 0.25)), 2),
                }
            )
        law_of_total_var[r_key] = {
            "total_std_mw": round(float(np.sqrt(tot_var)), 2),
            "within_bin_std_mw": round(float(np.sqrt(within_var)), 2),
            "between_bin_std_mw": round(float(np.sqrt(between_var)), 2),
            "total_var_mw2": round(tot_var, 1),
            "within_bin_var_mw2": round(within_var, 1),
            "between_bin_var_mw2": round(between_var, 1),
            "within_bin_var_share_pct": round(100.0 * within_var / tot_var, 2),
            "between_bin_var_share_pct": round(100.0 * between_var / tot_var, 2),
        }
    verifications["section_3_2_erco_w3_ridge_temp_bin_dispersion_diagnostic"] = temp_bin_rows
    verifications["section_3_2_erco_w3_ridge_law_of_total_variance_4bins"] = law_of_total_var

    # =========================================================================
    # PART 4: Final Exploratory Robustness & Operating-Regime Checks (Post-Unlock)
    #   1. Leave-one-month-out (LOMO) sensitivity on ERCO W3 & ISNE W3
    #   2. Hourly correction direction vs actual absolute-error reduction share
    #   3. Daily-mean GFS forecast temperature breakdown of S2 MAE gain (ERCO W3)
    #   4. Early-year W2 (29d) vs W3 (332d) vs W1 (361d) operating-phase gap
    #   5. Daily win/loss distribution on ERCO W3 (Ridge+S2 vs SARIMAX(none))
    # =========================================================================
    def _w3_err_df(fr: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
        sub = fr[fr["local_date"].isin(dates)].dropna(subset=["y_true_mw", "y_pred_mw"]).copy()
        sub["month"] = pd.to_datetime(sub["local_date"]).dt.month
        sub["abs_err"] = (sub["y_pred_mw"] - sub["y_true_mw"]).abs()
        return sub

    en3 = _w3_err_df(erco_rc_none, w3_dates_erco)
    em3 = _w3_err_df(erco_rc_med, w3_dates_erco)
    es3 = _w3_err_df(erco_rc_s2, w3_dates_erco)
    esar3 = _w3_err_df(erco_sar_none, w3_dates_erco)
    isne_rc_med = _load_2025_frame("ISNE", "Ridge_Compact", "median_28d_complete", pub_buf, s2_tau)
    in3 = _w3_err_df(isne_rc_none, w3_dates_isne)
    im3 = _w3_err_df(isne_rc_med, w3_dates_isne)

    lomo_rows: list[dict[str, Any]] = []
    for mo in range(1, 13):
        mn = float(en3.loc[en3["month"] != mo, "abs_err"].mean())
        mm = float(em3.loc[em3["month"] != mo, "abs_err"].mean())
        ms = float(es3.loc[es3["month"] != mo, "abs_err"].mean())
        msar = float(esar3.loc[esar3["month"] != mo, "abs_err"].mean())
        in_m = float(in3.loc[in3["month"] != mo, "abs_err"].mean())
        im_m = float(im3.loc[im3["month"] != mo, "abs_err"].mean())
        lomo_rows.append(
            {
                "evidence_tier": EVIDENCE_TIER,
                "omitted_month": int(mo),
                "erco_w3_med28d_gain_vs_none_mw": round(mn - mm, 2),
                "erco_w3_s2_gain_vs_med28d_mw": round(mm - ms, 2),
                "erco_w3_s2_gain_vs_none_mw": round(mn - ms, 2),
                "erco_w3_ridge_s2_minus_sarimax_none_mw": round(ms - msar, 2),
                "isne_w3_med28d_gain_vs_none_mw": round(in_m - im_m, 2),
            }
        )
    lomo_df = pd.DataFrame(lomo_rows)
    lomo_df.to_csv(out_dir / "exp_post_lomo_sensitivity.csv", index=False)

    # 4.2 Direction vs actual absolute-error improvement probability
    dir_prob_summary: dict[str, Any] = {}
    for g_lbl, fn_g, fm_g in (("ERCO_W3", en3, em3), ("ISNE_W3", in3, im3)):
        mg = fn_g[["local_date", "local_hour", "y_true_mw", "y_pred_mw"]].merge(
            fm_g[["local_date", "local_hour", "y_pred_mw"]],
            on=["local_date", "local_hour"],
            suffixes=("_raw", "_med"),
        )
        raw_err = mg["y_true_mw"] - mg["y_pred_mw_raw"]
        corr = mg["y_pred_mw_med"] - mg["y_pred_mw_raw"]
        dir_ok = (corr * raw_err) > 0.0
        ae_dec = (mg["y_true_mw"] - mg["y_pred_mw_med"]).abs() < raw_err.abs()
        overshoot = dir_ok & (~ae_dec)
        dir_prob_summary[g_lbl] = {
            "n_hours": int(len(mg)),
            "direction_correct_pct": round(100.0 * float(dir_ok.mean()), 2),
            "abs_error_reduced_pct": round(100.0 * float(ae_dec.mean()), 2),
            "right_direction_but_overshot_pct": round(100.0 * float(overshoot.mean()), 2),
            "wrong_or_zero_direction_pct": round(100.0 * float((~dir_ok).mean()), 2),
        }

    # 4.3 Daily-mean GFS forecast temperature breakdown of S2 MAE gain (ERCO W3)
    mg_e = em3[["local_date", "local_hour", "y_true_mw", "y_pred_mw", "gfs_forecast_temp_c"]].merge(
        es3[["local_date", "local_hour", "y_pred_mw"]],
        on=["local_date", "local_hour"],
        suffixes=("_med", "_s2"),
    )
    daily_e = (
        mg_e.groupby("local_date")
        .agg(
            t_daily_mean=("gfs_forecast_temp_c", "mean"),
            mae_med=("y_pred_mw_med", lambda s: float(np.mean(np.abs(s - mg_e.loc[s.index, "y_true_mw"])))),
            mae_s2=("y_pred_mw_s2", lambda s: float(np.mean(np.abs(s - mg_e.loc[s.index, "y_true_mw"])))),
        )
        .reset_index()
    )
    daily_e["gain_s2_over_med_mw"] = daily_e["mae_med"] - daily_e["mae_s2"]
    tot_cum_gain = float(daily_e["gain_s2_over_med_mw"].sum())
    daily_temp_rows: list[dict[str, Any]] = []
    for lbl, lo_c, hi_c in (("<18C", -100.0, 18.0), ("18-25C", 18.0, 25.0), ("25-32C", 25.0, 32.0), (">=32C", 32.0, 100.0)):
        sub_d = daily_e[(daily_e["t_daily_mean"] >= lo_c) & (daily_e["t_daily_mean"] < hi_c)]
        c_sum = float(sub_d["gain_s2_over_med_mw"].sum())
        daily_temp_rows.append(
            {
                "evidence_tier": EVIDENCE_TIER,
                "daily_mean_gfs_temp_bin": lbl,
                "n_valid_days": int(len(sub_d)),
                "mean_mae_med28d_mw": round(float(sub_d["mae_med"].mean()), 2),
                "mean_mae_s2_mw": round(float(sub_d["mae_s2"].mean()), 2),
                "mean_s2_gain_over_med28d_mw": round(float(sub_d["gain_s2_over_med_mw"].mean()), 2),
                "cum_net_gain_mw_days": round(c_sum, 2),
                "share_of_cum_net_gain_pct": round(100.0 * c_sum / tot_cum_gain, 2),
            }
        )
    pd.DataFrame(daily_temp_rows).to_csv(out_dir / "exp_post_s2_daily_temp_breakdown.csv", index=False)

    # 4.4 Early-year W2 (29d) vs W3 (332d) vs W1 (361d) operating-phase gap (ERCO 2025)
    w2_dates_erco = [d for d in w1_dates_erco if d <= "2025-01-29"]
    early_phase_rows = {}
    for w_lbl, d_list in (("W2_first_29d", w2_dates_erco), ("W3_steady_332d", w3_dates_erco), ("W1_full_361d", w1_dates_erco)):
        mr = float(_w3_err_df(erco_rc_none, d_list)["abs_err"].mean())
        ms = float(_w3_err_df(erco_rc_s2, d_list)["abs_err"].mean())
        msar = float(_w3_err_df(erco_sar_none, d_list)["abs_err"].mean())
        early_phase_rows[w_lbl] = {
            "ridge_mae_mw": round(mr, 2),
            "ridge_s2_mae_mw": round(ms, 2),
            "sarimax_none_mae_mw": round(msar, 2),
            "gap_ridge_s2_minus_sarimax_mw": round(ms - msar, 2),
            "s2_gain_over_raw_ridge_mw": round(mr - ms, 2),
        }
    yt_ew1_s, yp_s_w1 = pivot_hourly_frame_2d(erco_rc_s2, w1_dates_erco)
    _, yp_sar_w1 = pivot_hourly_frame_2d(erco_sar_none, w1_dates_erco)
    d_s_w1 = compute_daily_mae_series(yt_ew1_s, yp_s_w1)
    d_sar_w1 = compute_daily_mae_series(yt_ew1_s, yp_sar_w1)
    v_w1_d = np.isfinite(d_s_w1) & np.isfinite(d_sar_w1)
    is_w2_arr = np.array([d <= "2025-01-29" for d in w1_dates_erco], dtype=bool)
    cum_w1_s_sar = float(np.sum((d_s_w1 - d_sar_w1)[v_w1_d]))
    cum_w2_s_sar = float(np.sum((d_s_w1 - d_sar_w1)[v_w1_d & is_w2_arr]))

    # 4.5 Daily win/loss distribution on ERCO W3 (Ridge+S2 vs SARIMAX(none), 332 valid days)
    d_s_w3 = compute_daily_mae_series(yt_ew3, yp_rc_s)
    d_sar_w3 = compute_daily_mae_series(yt_ew3, yp_sar_n)
    v_w3_d = np.isfinite(d_s_w3) & np.isfinite(d_sar_w3)
    diff_w3_d = d_s_w3[v_w3_d] - d_sar_w3[v_w3_d]
    wins_mask = diff_w3_d < 0.0
    losses_mask = diff_w3_d > 0.0

    verifications["final_exploratory_robustness_checks"] = {
        "evidence_tier": EVIDENCE_TIER,
        "lomo_sensitivity_ranges": {
            "erco_w3_med28d_gain_vs_none_min_max_mw": [
                float(lomo_df["erco_w3_med28d_gain_vs_none_mw"].min()),
                float(lomo_df["erco_w3_med28d_gain_vs_none_mw"].max()),
            ],
            "erco_w3_s2_gain_vs_med28d_min_max_mw": [
                float(lomo_df["erco_w3_s2_gain_vs_med28d_mw"].min()),
                float(lomo_df["erco_w3_s2_gain_vs_med28d_mw"].max()),
            ],
            "erco_w3_s2_gain_vs_none_min_max_mw": [
                float(lomo_df["erco_w3_s2_gain_vs_none_mw"].min()),
                float(lomo_df["erco_w3_s2_gain_vs_none_mw"].max()),
            ],
            "erco_w3_ridge_s2_minus_sarimax_none_min_max_mw": [
                float(lomo_df["erco_w3_ridge_s2_minus_sarimax_none_mw"].min()),
                float(lomo_df["erco_w3_ridge_s2_minus_sarimax_none_mw"].max()),
            ],
            "isne_w3_med28d_gain_drop_aug_mw": float(
                lomo_df.loc[lomo_df["omitted_month"] == 8, "isne_w3_med28d_gain_vs_none_mw"].iloc[0]
            ),
        },
        "hourly_direction_vs_abs_error_reduction": dir_prob_summary,
        "erco_w3_s2_daily_mean_temp_breakdown": {
            "bins": daily_temp_rows,
            "lt_25C_n_days": int((daily_e["t_daily_mean"] < 25.0).sum()),
            "lt_25C_share_of_cum_net_gain_pct": round(
                100.0 * float(daily_e.loc[daily_e["t_daily_mean"] < 25.0, "gain_s2_over_med_mw"].sum()) / tot_cum_gain,
                2,
            ),
        },
        "erco_early_year_operating_phase": {
            "windows": early_phase_rows,
            "w2_share_of_annual_cum_net_gap_pct": round(100.0 * cum_w2_s_sar / cum_w1_s_sar, 2),
        },
        "erco_w3_daily_win_loss_ridge_s2_vs_sarimax_none": {
            "n_valid_days": int(v_w3_d.sum()),
            "ridge_s2_win_days": int(wins_mask.sum()),
            "sarimax_none_win_days": int(losses_mask.sum()),
            "ridge_s2_mean_winning_margin_mw": round(float(-diff_w3_d[wins_mask].mean()), 2),
            "ridge_s2_mean_losing_margin_mw": round(float(diff_w3_d[losses_mask].mean()), 2),
        },
    }

    # =========================================================================
    # PART 5: Matched Ridge vs SARIMAX Gap & Paired DID Analysis (ERCO & ISNE; W3, W1, W2)
    #   + Rolling Correction Failure-Risk & Transition Audit vs Raw Ridge (7/14/28d Block Bootstrap)
    # =========================================================================
    isne_rc_s2 = _load_2025_frame("ISNE", "Ridge_Compact", "temp_weighted_28d_complete", pub_buf, s2_tau)
    isne_sar_none = _load_2025_frame("ISNE", "SARIMAX_DynamicReg", "none", pub_buf, s2_tau)
    isne_sar_med = _load_2025_frame("ISNE", "SARIMAX_DynamicReg", "median_28d_complete", pub_buf, s2_tau)
    isne_sar_s2 = _load_2025_frame("ISNE", "SARIMAX_DynamicReg", "temp_weighted_28d_complete", pub_buf, s2_tau)

    w1_dates_isne = sorted(isne_rc_none["local_date"].unique().tolist())
    w2_dates_isne = [d for d in w1_dates_isne if d <= "2025-01-29"]

    def _valid_window_dates(fr: pd.DataFrame, cand_dates: list[str]) -> list[str]:
        sub = fr[fr["local_date"].isin(cand_dates)]
        has_y = sub.groupby("local_date")["y_true_mw"].apply(lambda s: bool(s.notna().any()))
        return sorted(has_y[has_y].index.tolist())

    grid_frames = {
        "ERCO": {
            "dates": {
                "W3": _valid_window_dates(erco_rc_none, w3_dates_erco),
                "W1": _valid_window_dates(erco_rc_none, w1_dates_erco),
                "W2": _valid_window_dates(erco_rc_none, w2_dates_erco),
            },
            "Ridge_Compact": {
                "none": erco_rc_none,
                "median_28d_complete": erco_rc_med,
                "temp_weighted_28d_complete": erco_rc_s2,
            },
            "SARIMAX_DynamicReg": {
                "none": erco_sar_none,
                "median_28d_complete": erco_sar_med,
                "temp_weighted_28d_complete": erco_sar_s2,
            },
        },
        "ISNE": {
            "dates": {
                "W3": _valid_window_dates(isne_rc_none, w3_dates_isne),
                "W1": _valid_window_dates(isne_rc_none, w1_dates_isne),
                "W2": _valid_window_dates(isne_rc_none, w2_dates_isne),
            },
            "Ridge_Compact": {
                "none": isne_rc_none,
                "median_28d_complete": isne_rc_med,
                "temp_weighted_28d_complete": isne_rc_s2,
            },
            "SARIMAX_DynamicReg": {
                "none": isne_sar_none,
                "median_28d_complete": isne_sar_med,
                "temp_weighted_28d_complete": isne_sar_s2,
            },
        },
    }

    matched_gap_rows: list[dict[str, Any]] = []
    failure_risk_rows: list[dict[str, Any]] = []

    for g_code in ("ERCO", "ISNE"):
        g_bundle = grid_frames[g_code]
        for w_code in ("W3", "W1", "W2"):
            v_dates = g_bundle["dates"][w_code]
            yt_0, pr_none = pivot_hourly_frame_2d(g_bundle["Ridge_Compact"]["none"], v_dates)
            _, pr_med = pivot_hourly_frame_2d(g_bundle["Ridge_Compact"]["median_28d_complete"], v_dates)
            _, pr_s2 = pivot_hourly_frame_2d(g_bundle["Ridge_Compact"]["temp_weighted_28d_complete"], v_dates)
            yt_s0, ps_none = pivot_hourly_frame_2d(g_bundle["SARIMAX_DynamicReg"]["none"], v_dates)
            _, ps_med = pivot_hourly_frame_2d(g_bundle["SARIMAX_DynamicReg"]["median_28d_complete"], v_dates)
            _, ps_s2 = pivot_hourly_frame_2d(g_bundle["SARIMAX_DynamicReg"]["temp_weighted_28d_complete"], v_dates)
            assert np.array_equal(np.isnan(yt_0), np.isnan(yt_s0)), f"Target NaN mask mismatch on {g_code} {w_code}"

            valid_h = np.isfinite(yt_0)
            n_v_hours = int(valid_h.sum())
            n_v_days = len(v_dates)

            dr_map = {
                "none": compute_daily_mae_series(yt_0, pr_none),
                "median_28d_complete": compute_daily_mae_series(yt_0, pr_med),
                "temp_weighted_28d_complete": compute_daily_mae_series(yt_0, pr_s2),
            }
            ds_map = {
                "none": compute_daily_mae_series(yt_0, ps_none),
                "median_28d_complete": compute_daily_mae_series(yt_0, ps_med),
                "temp_weighted_28d_complete": compute_daily_mae_series(yt_0, ps_s2),
            }
            hr_r_map = {
                "none": float(np.mean(np.abs(pr_none[valid_h] - yt_0[valid_h]))),
                "median_28d_complete": float(np.mean(np.abs(pr_med[valid_h] - yt_0[valid_h]))),
                "temp_weighted_28d_complete": float(np.mean(np.abs(pr_s2[valid_h] - yt_0[valid_h]))),
            }
            hr_s_map = {
                "none": float(np.mean(np.abs(ps_none[valid_h] - yt_0[valid_h]))),
                "median_28d_complete": float(np.mean(np.abs(ps_med[valid_h] - yt_0[valid_h]))),
                "temp_weighted_28d_complete": float(np.mean(np.abs(ps_s2[valid_h] - yt_0[valid_h]))),
            }

            gap_none_d = dr_map["none"] - ds_map["none"]
            is_short_w2 = (w_code == "W2")
            w_role = (
                "descriptive_short_window_29d"
                if is_short_w2
                else ("primary_supplementary_7_14_28d" if w_code == "W3" else "full_year_7_14_28d")
            )
            for r_name in ("none", "median_28d_complete", "temp_weighted_28d_complete"):
                dr = dr_map[r_name]
                ds = ds_map[r_name]
                gap_d = dr - ds
                abs_gap_d = np.abs(gap_d)
                ci_g7 = paired_block_bootstrap_ci(dr, ds, block_size=7, n_boot=2000, seed=42)
                ci_g14 = None if is_short_w2 else paired_block_bootstrap_ci(dr, ds, block_size=14, n_boot=2000, seed=42)
                ci_g28 = None if is_short_w2 else paired_block_bootstrap_ci(dr, ds, block_size=28, n_boot=2000, seed=42)
                dm_g = diebold_mariano_test(dr, ds, horizon_lag=1, hac_max_lag=6)
                abs_ci7 = _moving_block_bootstrap_mean_1d(abs_gap_d, block_size=7, n_boot=2000, seed=42)

                r_wins = gap_d < 0.0
                s_wins = gap_d > 0.0
                ties = gap_d == 0.0

                if r_name == "none":
                    own_r, own_s, did_est = 0.0, 0.0, 0.0
                    did_7 = {"ci_low": 0.0, "ci_high": 0.0}
                    did_14 = None if is_short_w2 else {"ci_low": 0.0, "ci_high": 0.0}
                    did_28 = None if is_short_w2 else {"ci_low": 0.0, "ci_high": 0.0}
                    did_p = None
                else:
                    own_r = float(np.mean(dr - dr_map["none"]))
                    own_s = float(np.mean(ds - ds_map["none"]))
                    did_est = float(np.mean(gap_d - gap_none_d))
                    did_7 = paired_block_bootstrap_ci(gap_d, gap_none_d, block_size=7, n_boot=2000, seed=42)
                    did_14 = None if is_short_w2 else paired_block_bootstrap_ci(gap_d, gap_none_d, block_size=14, n_boot=2000, seed=42)
                    did_28 = None if is_short_w2 else paired_block_bootstrap_ci(gap_d, gap_none_d, block_size=28, n_boot=2000, seed=42)
                    did_p = round(float(diebold_mariano_test(gap_d, gap_none_d, horizon_lag=1, hac_max_lag=6)["p_value"]), 6)

                matched_gap_rows.append(
                    {
                        "evidence_tier": EVIDENCE_TIER,
                        "grid": g_code,
                        "window": w_code,
                        "window_inference_role": w_role,
                        "n_valid_days": n_v_days,
                        "n_valid_hours": n_v_hours,
                        "correction_rule": r_name,
                        "ridge_daily_mae_mw": round(float(np.mean(dr)), 2),
                        "sarimax_daily_mae_mw": round(float(np.mean(ds)), 2),
                        "ridge_hourly_mae_mw": round(hr_r_map[r_name], 2),
                        "sarimax_hourly_mae_mw": round(hr_s_map[r_name], 2),
                        "signed_gap_ridge_minus_sarimax_mw": round(float(np.mean(gap_d)), 2),
                        "ci95_gap_7d_low_mw": round(float(ci_g7["ci_low"]), 2),
                        "ci95_gap_7d_high_mw": round(float(ci_g7["ci_high"]), 2),
                        "ci95_gap_14d_low_mw": None if ci_g14 is None else round(float(ci_g14["ci_low"]), 2),
                        "ci95_gap_14d_high_mw": None if ci_g14 is None else round(float(ci_g14["ci_high"]), 2),
                        "ci95_gap_28d_low_mw": None if ci_g28 is None else round(float(ci_g28["ci_low"]), 2),
                        "ci95_gap_28d_high_mw": None if ci_g28 is None else round(float(ci_g28["ci_high"]), 2),
                        "gap_hln_dm_p_unadjusted": round(float(dm_g["p_value"]), 6),
                        "mean_abs_daily_gap_mw": round(float(abs_ci7["mean"]), 2),
                        "ci95_abs_gap_7d_low_mw": round(float(abs_ci7["ci_low"]), 2),
                        "ci95_abs_gap_7d_high_mw": round(float(abs_ci7["ci_high"]), 2),
                        "ridge_own_delta_vs_none_mw": round(own_r, 2),
                        "sarimax_own_delta_vs_none_mw": round(own_s, 2),
                        "ridge_extra_gain_vs_sarimax_did_mw": round(did_est, 2),
                        "ci95_did_7d_low_mw": round(float(did_7["ci_low"]), 2),
                        "ci95_did_7d_high_mw": round(float(did_7["ci_high"]), 2),
                        "ci95_did_14d_low_mw": None if did_14 is None else round(float(did_14["ci_low"]), 2),
                        "ci95_did_14d_high_mw": None if did_14 is None else round(float(did_14["ci_high"]), 2),
                        "ci95_did_28d_low_mw": None if did_28 is None else round(float(did_28["ci_low"]), 2),
                        "ci95_did_28d_high_mw": None if did_28 is None else round(float(did_28["ci_high"]), 2),
                        "did_hln_dm_p_unadjusted": did_p,
                        "ridge_win_days": int(r_wins.sum()),
                        "sarimax_win_days": int(s_wins.sum()),
                        "tie_days": int(ties.sum()),
                        "ridge_mean_win_lead_mw": round(float((-gap_d[r_wins]).mean()), 2) if r_wins.any() else 0.0,
                        "ridge_mean_loss_deficit_mw": round(float(gap_d[s_wins].mean()), 2) if s_wins.any() else 0.0,
                    }
                )

            # Failure-risk audit of median_28d_complete and temp_weighted_28d_complete vs raw Ridge
            # - Daily MAE, ordinary worsened-day rate, conditional/unconditional excess MAE use all n_valid_days.
            # - All-24-hour degradation metrics use STRICTLY complete 24-hour days (all 24h finite in y_true & preds).
            d_delta_med = dr_map["median_28d_complete"] - dr_map["none"]
            d_delta_s2 = dr_map["temp_weighted_28d_complete"] - dr_map["none"]

            w_med = d_delta_med > 0.0
            i_med = d_delta_med < 0.0
            t_med = d_delta_med == 0.0

            w_s2 = d_delta_s2 > 0.0
            i_s2 = d_delta_s2 < 0.0
            t_s2 = d_delta_s2 == 0.0

            c24_med_mask, all24_med_c24 = compute_complete24_all_hour_worsening_mask(yt_0, pr_med, pr_none)
            c24_s2_mask, all24_s2_c24 = compute_complete24_all_hour_worsening_mask(yt_0, pr_s2, pr_none)
            assert np.array_equal(c24_med_mask, c24_s2_mask), f"Complete-24h mask mismatch on {g_code} {w_code}"
            n_c24_days = int(c24_med_mask.sum())

            exc_med = np.maximum(0.0, d_delta_med)
            exc_s2 = np.maximum(0.0, d_delta_s2)

            both_w = int(np.sum(w_med & w_s2))
            avoid_w = int(np.sum(w_med & (~w_s2)))
            newly_w = int(np.sum((~w_med) & w_s2))
            neither_w = int(np.sum((~w_med) & (~w_s2)))

            both_24 = int(np.sum(all24_med_c24 & all24_s2_c24))
            avoid_24 = int(np.sum(all24_med_c24 & (~all24_s2_c24)))
            newly_24 = int(np.sum((~all24_med_c24) & all24_s2_c24))

            uncond_diff_mw = round(float(exc_s2.mean() - exc_med.mean()), 2)
            cond_diff_mw = round(
                (float(d_delta_s2[w_s2].mean()) if w_s2.any() else 0.0)
                - (float(d_delta_med[w_med].mean()) if w_med.any() else 0.0),
                2,
            )

            for r_lbl, i_m, w_m, t_m, a24_c24, d_del, exc_arr in (
                ("median_28d_complete", i_med, w_med, t_med, all24_med_c24, d_delta_med, exc_med),
                ("temp_weighted_28d_complete", i_s2, w_s2, t_s2, all24_s2_c24, d_delta_s2, exc_s2),
            ):
                uc7 = _moving_block_bootstrap_mean_1d(exc_arr, block_size=7, n_boot=2000, seed=42)
                uc14 = None if is_short_w2 else _moving_block_bootstrap_mean_1d(exc_arr, block_size=14, n_boot=2000, seed=42)
                uc28 = None if is_short_w2 else _moving_block_bootstrap_mean_1d(exc_arr, block_size=28, n_boot=2000, seed=42)
                failure_risk_rows.append(
                    {
                        "evidence_tier": EVIDENCE_TIER,
                        "grid": g_code,
                        "window": w_code,
                        "window_inference_role": w_role,
                        "n_valid_days": n_v_days,
                        "n_complete24_days": n_c24_days,
                        "rule_or_contrast": r_lbl,
                        "focal_metric": "uncond_excess_mae_all_days_mw",
                        "focal_unit": "MW",
                        "focal_estimate": round(float(exc_arr.mean()), 2),
                        "improved_days": int(i_m.sum()),
                        "improved_pct": round(100.0 * float(i_m.mean()), 2),
                        "worsened_days": int(w_m.sum()),
                        "worsened_pct": round(100.0 * float(w_m.mean()), 2),
                        "tie_days": int(t_m.sum()),
                        "both_worsened_days": both_w,
                        "avoided_worsening_by_s2_days": avoid_w,
                        "newly_worsened_in_s2_days": newly_w,
                        "neither_worsened_days": neither_w,
                        "all24h_worsened_days": int(a24_c24.sum()),
                        "all24h_worsened_pct": round(100.0 * float(a24_c24.mean()), 2),
                        "both_all24h_days": both_24,
                        "avoided_all24h_by_s2_days": avoid_24,
                        "newly_all24h_in_s2_days": newly_24,
                        "cond_excess_mae_when_worsened_mw": round(float(d_del[w_m].mean()), 2) if w_m.any() else 0.0,
                        "uncond_excess_mae_all_days_mw": round(float(exc_arr.mean()), 2),
                        "ci95_7d_low": round(float(uc7["ci_low"]), 2),
                        "ci95_7d_high": round(float(uc7["ci_high"]), 2),
                        "ci95_14d_low": None if uc14 is None else round(float(uc14["ci_low"]), 2),
                        "ci95_14d_high": None if uc14 is None else round(float(uc14["ci_high"]), 2),
                        "ci95_28d_low": None if uc28 is None else round(float(uc28["ci_low"]), 2),
                        "ci95_28d_high": None if uc28 is None else round(float(uc28["ci_high"]), 2),
                    }
                )

            # Paired S2 minus median_28d contrasts across all 4 risk dimensions (explicit focal_estimate + focal_unit)
            for contrast_name, f_metric, unit_str, s_a, s_b in (
                ("S2_minus_med28d_worsened_rate_pp", "worsened_pct", "pct_points", 100.0 * w_s2.astype(float), 100.0 * w_med.astype(float)),
                ("S2_minus_med28d_all24h_rate_pp", "all24h_worsened_pct", "pct_points", 100.0 * all24_s2_c24.astype(float), 100.0 * all24_med_c24.astype(float)),
                ("S2_minus_med28d_uncond_excess_mw", "uncond_excess_mae_all_days_mw", "MW", exc_s2, exc_med),
            ):
                c7 = paired_block_bootstrap_ci(s_a, s_b, block_size=7, n_boot=2000, seed=42)
                c14 = None if is_short_w2 else paired_block_bootstrap_ci(s_a, s_b, block_size=14, n_boot=2000, seed=42)
                c28 = None if is_short_w2 else paired_block_bootstrap_ci(s_a, s_b, block_size=28, n_boot=2000, seed=42)
                failure_risk_rows.append(
                    {
                        "evidence_tier": EVIDENCE_TIER,
                        "grid": g_code,
                        "window": w_code,
                        "window_inference_role": w_role,
                        "n_valid_days": n_v_days,
                        "n_complete24_days": n_c24_days,
                        "rule_or_contrast": contrast_name,
                        "focal_metric": f_metric,
                        "focal_unit": unit_str,
                        "focal_estimate": round(float(c7["mean_diff"]), 2),
                        "improved_days": int(i_s2.sum() - i_med.sum()),
                        "improved_pct": round(100.0 * float(i_s2.mean() - i_med.mean()), 2),
                        "worsened_days": int(w_s2.sum() - w_med.sum()),
                        "worsened_pct": round(100.0 * float(w_s2.mean() - w_med.mean()), 2),
                        "tie_days": int(t_s2.sum() - t_med.sum()),
                        "both_worsened_days": both_w,
                        "avoided_worsening_by_s2_days": avoid_w,
                        "newly_worsened_in_s2_days": newly_w,
                        "neither_worsened_days": neither_w,
                        "all24h_worsened_days": int(all24_s2_c24.sum() - all24_med_c24.sum()),
                        "all24h_worsened_pct": round(100.0 * float(all24_s2_c24.mean() - all24_med_c24.mean()), 2),
                        "both_all24h_days": both_24,
                        "avoided_all24h_by_s2_days": avoid_24,
                        "newly_all24h_in_s2_days": newly_24,
                        "cond_excess_mae_when_worsened_mw": cond_diff_mw,
                        "uncond_excess_mae_all_days_mw": uncond_diff_mw,
                        "ci95_7d_low": round(float(c7["ci_low"]), 2),
                        "ci95_7d_high": round(float(c7["ci_high"]), 2),
                        "ci95_14d_low": None if c14 is None else round(float(c14["ci_low"]), 2),
                        "ci95_14d_high": None if c14 is None else round(float(c14["ci_high"]), 2),
                        "ci95_28d_low": None if c28 is None else round(float(c28["ci_low"]), 2),
                        "ci95_28d_high": None if c28 is None else round(float(c28["ci_high"]), 2),
                    }
                )

            cc7 = _paired_conditional_excess_block_bootstrap(exc_s2, w_s2, exc_med, w_med, block_size=7, n_boot=2000, seed=42)
            cc14 = None if is_short_w2 else _paired_conditional_excess_block_bootstrap(exc_s2, w_s2, exc_med, w_med, block_size=14, n_boot=2000, seed=42)
            cc28 = None if is_short_w2 else _paired_conditional_excess_block_bootstrap(exc_s2, w_s2, exc_med, w_med, block_size=28, n_boot=2000, seed=42)
            failure_risk_rows.append(
                {
                    "evidence_tier": EVIDENCE_TIER,
                    "grid": g_code,
                    "window": w_code,
                    "window_inference_role": w_role,
                    "n_valid_days": n_v_days,
                    "n_complete24_days": n_c24_days,
                    "rule_or_contrast": "S2_minus_med28d_cond_excess_mw",
                    "focal_metric": "cond_excess_mae_when_worsened_mw",
                    "focal_unit": "MW",
                    "focal_estimate": round(float(cc7["mean_diff"]), 2),
                    "improved_days": int(i_s2.sum() - i_med.sum()),
                    "improved_pct": round(100.0 * float(i_s2.mean() - i_med.mean()), 2),
                    "worsened_days": int(w_s2.sum() - w_med.sum()),
                    "worsened_pct": round(100.0 * float(w_s2.mean() - w_med.mean()), 2),
                    "tie_days": int(t_s2.sum() - t_med.sum()),
                    "both_worsened_days": both_w,
                    "avoided_worsening_by_s2_days": avoid_w,
                    "newly_worsened_in_s2_days": newly_w,
                    "neither_worsened_days": neither_w,
                    "all24h_worsened_days": int(all24_s2_c24.sum() - all24_med_c24.sum()),
                    "all24h_worsened_pct": round(100.0 * float(all24_s2_c24.mean() - all24_med_c24.mean()), 2),
                    "both_all24h_days": both_24,
                    "avoided_all24h_by_s2_days": avoid_24,
                    "newly_all24h_in_s2_days": newly_24,
                    "cond_excess_mae_when_worsened_mw": cond_diff_mw,
                    "uncond_excess_mae_all_days_mw": uncond_diff_mw,
                    "ci95_7d_low": round(float(cc7["ci_low"]), 2),
                    "ci95_7d_high": round(float(cc7["ci_high"]), 2),
                    "ci95_14d_low": None if cc14 is None else round(float(cc14["ci_low"]), 2),
                    "ci95_14d_high": None if cc14 is None else round(float(cc14["ci_high"]), 2),
                    "ci95_28d_low": None if cc28 is None else round(float(cc28["ci_low"]), 2),
                    "ci95_28d_high": None if cc28 is None else round(float(cc28["ci_high"]), 2),
                }
            )

    matched_gap_df = pd.DataFrame(matched_gap_rows)
    failure_risk_df = pd.DataFrame(failure_risk_rows)
    matched_gap_df.to_csv(out_dir / "exp_post_matched_ridge_sarimax_gaps.csv", index=False)
    failure_risk_df.to_csv(out_dir / "exp_post_correction_failure_risk.csv", index=False)

    # Dynamically compute the two ex-post ERCO W3 illustrative failure cases and max-standalone-MAE audit from hourly CSVs
    mg_cases = (
        erco_rc_none[["local_date", "local_hour", "y_true_mw", "y_pred_mw", "gfs_forecast_temp_c"]]
        .merge(
            erco_rc_med[["local_date", "local_hour", "y_pred_mw"]],
            on=["local_date", "local_hour"],
            suffixes=("_raw", "_med"),
        )
        .merge(
            erco_rc_s2[["local_date", "local_hour", "y_pred_mw"]].rename(columns={"y_pred_mw": "y_pred_mw_s2"}),
            on=["local_date", "local_hour"],
        )
    )
    mg_cases_valid = mg_cases.dropna(subset=["y_true_mw"]).copy()
    erco_daily_audit = (
        mg_cases_valid.groupby("local_date", as_index=False)
        .agg(
            n_hours=("y_true_mw", "count"),
            gfs_t_mean_c=("gfs_forecast_temp_c", "mean"),
            mae_raw=("y_pred_mw_raw", lambda s: float(np.mean(np.abs(s - mg_cases_valid.loc[s.index, "y_true_mw"])))),
            mae_med=("y_pred_mw_med", lambda s: float(np.mean(np.abs(s - mg_cases_valid.loc[s.index, "y_true_mw"])))),
            mae_s2=("y_pred_mw_s2", lambda s: float(np.mean(np.abs(s - mg_cases_valid.loc[s.index, "y_true_mw"])))),
            bias_raw_pred_minus_true=("y_pred_mw_raw", lambda s: float(np.mean(s - mg_cases_valid.loc[s.index, "y_true_mw"]))),
            med_mean_shift=("y_pred_mw_med", lambda s: float(np.mean(s - mg_cases_valid.loc[s.index, "y_pred_mw_raw"]))),
            s2_mean_shift=("y_pred_mw_s2", lambda s: float(np.mean(s - mg_cases_valid.loc[s.index, "y_pred_mw_raw"]))),
            med_all24_worse=(
                "y_pred_mw_med",
                lambda s: bool(
                    len(s) == 24
                    and np.all(
                        np.abs(s - mg_cases_valid.loc[s.index, "y_true_mw"])
                        > np.abs(mg_cases_valid.loc[s.index, "y_pred_mw_raw"] - mg_cases_valid.loc[s.index, "y_true_mw"])
                    )
                ),
            ),
            s2_all24_worse=(
                "y_pred_mw_s2",
                lambda s: bool(
                    len(s) == 24
                    and np.all(
                        np.abs(s - mg_cases_valid.loc[s.index, "y_true_mw"])
                        > np.abs(mg_cases_valid.loc[s.index, "y_pred_mw_raw"] - mg_cases_valid.loc[s.index, "y_true_mw"])
                    )
                ),
            ),
        )
        .sort_values("local_date")
        .reset_index(drop=True)
    )
    erco_daily_audit["delta_med_mw"] = erco_daily_audit["mae_med"] - erco_daily_audit["mae_raw"]
    erco_daily_audit["delta_s2_mw"] = erco_daily_audit["mae_s2"] - erco_daily_audit["mae_raw"]
    erco_w3_audit = erco_daily_audit[erco_daily_audit["local_date"] >= "2025-01-30"]

    max_delta_med_date = str(erco_w3_audit.loc[erco_w3_audit["delta_med_mw"].idxmax(), "local_date"])
    max_delta_s2_date = str(erco_w3_audit.loc[erco_w3_audit["delta_s2_mw"].idxmax(), "local_date"])
    max_standalone_med_date = str(erco_w3_audit.loc[erco_w3_audit["mae_med"].idxmax(), "local_date"])
    max_standalone_s2_date = str(erco_w3_audit.loc[erco_w3_audit["mae_s2"].idxmax(), "local_date"])
    assert max_delta_med_date == "2025-06-11" and max_delta_s2_date == "2025-06-11", (
        f"Unexpected max excess-MAE date: med={max_delta_med_date}, s2={max_delta_s2_date}"
    )
    assert max_standalone_med_date == "2025-02-19" and max_standalone_s2_date == "2025-02-19", (
        f"Unexpected max standalone-MAE date: med={max_standalone_med_date}, s2={max_standalone_s2_date}"
    )

    def _compute_case_record(target_date: str, regime_note: str) -> dict[str, Any]:
        row = erco_daily_audit[erco_daily_audit["local_date"] == target_date].iloc[0]
        d_cut = (pd.Timestamp(target_date) - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        pool28 = erco_daily_audit[(erco_daily_audit["local_date"] <= d_cut) & (erco_daily_audit["n_hours"] == 24)].tail(28)
        assert len(pool28) == 28, f"Expected 28 complete trailing days for {target_date}, got {len(pool28)}"
        return {
            "local_date": target_date,
            "regime_note": regime_note,
            "target_gfs_t_mean_c": round(float(row["gfs_t_mean_c"]), 2),
            "trailing_28d_pool_start": str(pool28["local_date"].iloc[0]),
            "trailing_28d_pool_end": str(pool28["local_date"].iloc[-1]),
            "trailing_28d_pool_gfs_t_mean_c": round(float(pool28["gfs_t_mean_c"].mean()), 2),
            "trailing_28d_pool_gfs_t_min_c": round(float(pool28["gfs_t_mean_c"].min()), 2),
            "trailing_28d_pool_gfs_t_max_c": round(float(pool28["gfs_t_mean_c"].max()), 2),
            "trailing_28d_pool_mean_bias_pred_minus_true_mw": round(float(pool28["bias_raw_pred_minus_true"].mean()), 2),
            "raw_ridge_daily_mae_mw": round(float(row["mae_raw"]), 2),
            "raw_ridge_mean_bias_pred_minus_true_mw": round(float(row["bias_raw_pred_minus_true"]), 2),
            "med28d_mean_shift_mw": round(float(row["med_mean_shift"]), 2),
            "med28d_daily_mae_mw": round(float(row["mae_med"]), 2),
            "med28d_excess_mae_mw": round(float(row["delta_med_mw"]), 2),
            "med28d_all24h_worsened": bool(row["med_all24_worse"]),
            "s2_mean_shift_mw": round(float(row["s2_mean_shift"]), 2),
            "s2_daily_mae_mw": round(float(row["mae_s2"]), 2),
            "s2_excess_mae_mw": round(float(row["delta_s2_mw"]), 2),
            "s2_all24h_worsened": bool(row["s2_all24_worse"]),
        }

    max_standalone_row = erco_w3_audit[erco_w3_audit["local_date"] == max_standalone_med_date].iloc[0]
    verifications["part2_matched_ridge_sarimax_w3"] = matched_gap_df[matched_gap_df["window"] == "W3"].to_dict("records")
    verifications["part3_correction_failure_risk_w3"] = failure_risk_df[failure_risk_df["window"] == "W3"].to_dict("records")
    verifications["part3_post_hoc_failure_case_illustrations_erco_w3"] = {
        "selection_status": "ex_post_selected_illustrative_cases_dynamically_computed_from_hourly_csvs",
        "bias_sign_convention": "prediction_minus_actual (negative = under-forecast, positive = over-forecast)",
        "max_excess_mae_vs_raw_ridge_date": max_delta_med_date,
        "max_standalone_corrected_mae_date": {
            "local_date": max_standalone_med_date,
            "raw_ridge_daily_mae_mw": round(float(max_standalone_row["mae_raw"]), 2),
            "med28d_daily_mae_mw": round(float(max_standalone_row["mae_med"]), 2),
            "s2_daily_mae_mw": round(float(max_standalone_row["mae_s2"]), 2),
            "med28d_delta_vs_raw_mw": round(float(max_standalone_row["delta_med_mw"]), 2),
            "s2_delta_vs_raw_mw": round(float(max_standalone_row["delta_s2_mw"]), 2),
        },
        "cases": [
            _compute_case_record(
                "2025-02-02",
                "Post-cold-spell warming Sunday where S2 mitigated all-24h degradation relative to median_28d but still degraded daily MAE vs raw Ridge",
            ),
            _compute_case_record(
                "2025-06-11",
                "Largest daily MAE increase vs uncorrected Ridge in W3 (warm weekday load dip inside a homogeneous warm trailing 28-day temperature pool; both rules degraded all 24h)",
            ),
        ],
    }

    # =========================================================================
    # PART 6: Post-Unlock Review Refinements (HAC Sensitivity, W3 vs W1 Relative CIs,
    #   15-Day Ex-Post Avoided-All24h Audit, P6 1,594-Hour Decomposition, & W3 EIA-930 Alignment)
    # =========================================================================
    fin_dir = resolve_project_path("results/station4/final_2025")
    fin_hr_dir = fin_dir / "hourly_predictions"
    orig_p_df = pd.read_csv(fin_dir / "station4_primary_p1_p8_holm.csv", float_precision="round_trip")
    family_p = FROZEN_STATION4_SPEC["primary_confirmatory_family_p1_p8"]

    dm_pairs_p: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    p6_raw_exact = float(orig_p_df.loc[orig_p_df["id"] == "P6", "p_raw_exact"].iloc[0])
    p6_stat_orig = float(orig_p_df.loc[orig_p_df["id"] == "P6", "test_stat"].iloc[0])
    for item in family_p:
        pid = item["id"]
        if item["test_method"] == "two_sided_peak_ratio_block_bootstrap":
            continue
        win_spec = FROZEN_STATION4_SPEC["windows"][item["window"]]
        fr_pair = []
        for side in ("cand", "ref"):
            fn_p = "__".join([item["grid"], item[f"{side}_model"], item[f"{side}_rule"]]).lower() + ".csv"
            f_tmp = pd.read_csv(fin_hr_dir / fn_p)
            f_tmp = f_tmp[f_tmp.local_date.between(win_spec["start"], win_spec["end"])].sort_values(
                ["local_date", "local_hour"]
            ).reset_index(drop=True)
            fr_pair.append(f_tmp)
        d_pair = fr_pair[0].local_date.unique().tolist()
        (y_p, c_p), (_, r_p) = pivot_hourly_frame_2d(fr_pair[0], d_pair), pivot_hourly_frame_2d(fr_pair[1], d_pair)
        dm_pairs_p[pid] = (compute_daily_mae_series(y_p, c_p), compute_daily_mae_series(y_p, r_p))

    hac_sens_rows: list[dict[str, Any]] = []
    for hac_lag in (6, 7, 13, 27):
        p_raw_vec = []
        hln_stat_vec = []
        raw_dm_vec: list[float | None] = []
        stat_def_vec: list[str] = []
        for item in family_p:
            pid = item["id"]
            if pid == "P6":
                p_raw_vec.append(p6_raw_exact)
                hln_stat_vec.append(p6_stat_orig)
                raw_dm_vec.append(None)
                stat_def_vec.append("peak_ratio_block_bootstrap_z")
            else:
                a_s, b_s = dm_pairs_p[pid]
                dm_r = diebold_mariano_test(a_s, b_s, horizon_lag=1, hac_max_lag=hac_lag)
                p_raw_vec.append(float(dm_r["p_value"]))
                hln_stat_vec.append(float(dm_r["hln_dm_stat"]))
                raw_dm_vec.append(float(dm_r["dm_stat"]))
                stat_def_vec.append("hln_dm_stat")
        holm_r = holm_bonferroni_adjust(np.asarray(p_raw_vec, dtype=float), alpha=0.05)
        for i_p, item in enumerate(family_p):
            hac_sens_rows.append(
                {
                    "evidence_tier": EVIDENCE_TIER,
                    "hac_max_lag": int(hac_lag),
                    "hypothesis_id": item["id"],
                    "grid": item["grid"],
                    "window": item["window"],
                    "test_method": item["test_method"],
                    "test_stat_definition": stat_def_vec[i_p],
                    "test_stat": round(float(hln_stat_vec[i_p]), 4),
                    "dm_stat_unadjusted": round(float(raw_dm_vec[i_p]), 4) if raw_dm_vec[i_p] is not None else None,
                    "p_raw_exact": float(p_raw_vec[i_p]),
                    "p_holm_exact": float(holm_r["p_holm"][i_p]),
                    "reject_h0_holm_005": bool(holm_r["reject_h0"][i_p]),
                }
            )
    hac_sens_df = pd.DataFrame(hac_sens_rows)
    hac_sens_df.to_csv(out_dir / "exp_post_p1_p8_hac_sensitivity.csv", index=False)

    # W3 vs W1 relative improvements and 7-day block-bootstrap 95% CIs (ERCO & ISNE Ridge)
    w1_w3_rel_rows: list[dict[str, Any]] = []
    for g_c in ("ERCO", "ISNE"):
        for w_c in ("W3", "W1"):
            vd = grid_frames[g_c]["dates"][w_c]
            yt_w, p0_w = pivot_hourly_frame_2d(grid_frames[g_c]["Ridge_Compact"]["none"], vd)
            _, pm_w = pivot_hourly_frame_2d(grid_frames[g_c]["Ridge_Compact"]["median_28d_complete"], vd)
            _, ps_w = pivot_hourly_frame_2d(grid_frames[g_c]["Ridge_Compact"]["temp_weighted_28d_complete"], vd)
            d0_w = compute_daily_mae_series(yt_w, p0_w)
            dm_w = compute_daily_mae_series(yt_w, pm_w)
            ds_w = compute_daily_mae_series(yt_w, ps_w)
            T_w = len(d0_w)
            rng_w = np.random.default_rng(42)
            st_w = rng_w.integers(0, T_w - 7 + 1, size=(2000, int(np.ceil(T_w / 7))))
            idx_w = (st_w[:, :, None] + np.arange(7)[None, None, :]).reshape(2000, -1)[:, :T_w]
            for c_lbl, c_arr, r_arr in (
                ("med28d_vs_raw", dm_w, d0_w),
                ("s2_vs_raw", ds_w, d0_w),
                ("s2_vs_med28d", ds_w, dm_w),
            ):
                abs_diff = float(np.mean(c_arr - r_arr))
                rel_pct = 100.0 * abs_diff / float(np.mean(r_arr))
                diff_b = (c_arr[idx_w] - r_arr[idx_w]).mean(axis=1)
                rel_b = 100.0 * (c_arr[idx_w].sum(axis=1) / r_arr[idx_w].sum(axis=1) - 1.0)
                w1_w3_rel_rows.append(
                    {
                        "evidence_tier": EVIDENCE_TIER,
                        "grid": g_c,
                        "window": w_c,
                        "n_valid_days": T_w,
                        "comparison": c_lbl,
                        "ref_daily_mae_mw": round(float(np.mean(r_arr)), 2),
                        "cand_daily_mae_mw": round(float(np.mean(c_arr)), 2),
                        "delta_mw": round(abs_diff, 2),
                        "ci95_delta_7d_low_mw": round(float(np.quantile(diff_b, 0.025)), 2),
                        "ci95_delta_7d_high_mw": round(float(np.quantile(diff_b, 0.975)), 2),
                        "rel_change_pct": round(rel_pct, 2),
                        "ci95_rel_7d_low_pct": round(float(np.quantile(rel_b, 0.025)), 2),
                        "ci95_rel_7d_high_pct": round(float(np.quantile(rel_b, 0.975)), 2),
                    }
                )

    # 6B: 15-day post-hoc subset in ERCO W3 where median_28d degraded all 24h and S2 did not
    vd_e3 = grid_frames["ERCO"]["dates"]["W3"]
    yt_e3, p0_e3 = pivot_hourly_frame_2d(erco_rc_none, vd_e3)
    _, pm_e3 = pivot_hourly_frame_2d(erco_rc_med, vd_e3)
    _, ps_e3 = pivot_hourly_frame_2d(erco_rc_s2, vd_e3)
    c24_m3, a24_m3 = compute_complete24_all_hour_worsening_mask(yt_e3, pm_e3, p0_e3)
    c24_s3, a24_s3 = compute_complete24_all_hour_worsening_mask(yt_e3, ps_e3, p0_e3)
    assert np.all(c24_m3) and np.all(c24_s3)
    avoid15_idx = np.where(a24_m3 & (~a24_s3))[0]
    ae0_e3, aem_e3, aes_e3 = np.abs(p0_e3 - yt_e3), np.abs(pm_e3 - yt_e3), np.abs(ps_e3 - yt_e3)
    avoid15_rows: list[dict[str, Any]] = []
    for i15 in avoid15_idx:
        m_r = float(ae0_e3[i15].mean())
        m_m = float(aem_e3[i15].mean())
        m_s = float(aes_e3[i15].mean())
        avoid15_rows.append(
            {
                "evidence_tier": EVIDENCE_TIER,
                "selection_status": "ex_post_selected_by_outcome_not_ex_ante_rule",
                "local_date": vd_e3[i15],
                "raw_ridge_mae_mw": round(m_r, 2),
                "med28d_mae_mw": round(m_m, 2),
                "s2_mae_mw": round(m_s, 2),
                "med28d_minus_raw_mw": round(m_m - m_r, 2),
                "s2_minus_raw_mw": round(m_s - m_r, 2),
                "s2_minus_med28d_mw": round(m_s - m_m, 2),
                "med28d_worse_hours_of_24": int(np.sum(aem_e3[i15] > ae0_e3[i15])),
                "s2_worse_hours_of_24": int(np.sum(aes_e3[i15] > ae0_e3[i15])),
                "s2_still_daily_worse_vs_raw": bool(m_s > m_r),
            }
        )
    avoid15_df = pd.DataFrame(avoid15_rows)
    avoid15_df.to_csv(out_dir / "exp_post_erco_w3_15day_avoided_all24h.csv", index=False)

    # 6C-1: P6 1,594 peak hours side-by-side Under / Over / Total MAE decomposition
    thr80_e3 = float(np.quantile(yt_e3[np.isfinite(yt_e3)], 0.80))
    pk80_mask = np.isfinite(yt_e3) & (yt_e3 >= thr80_e3)
    n_pk80_h = int(pk80_mask.sum())
    n_pk80_d = int(pk80_mask.any(axis=1).sum())
    assert n_pk80_h == 1594 and n_pk80_d == 159
    _, psar0_e3 = pivot_hourly_frame_2d(erco_sar_none, vd_e3)
    _, psars2_e3 = pivot_hourly_frame_2d(erco_sar_s2, vd_e3)
    p6_decomp_rows: list[dict[str, Any]] = []
    for sch_lbl, pred_2d in (
        ("Ridge_Compact (none)", p0_e3),
        ("Ridge_Compact (median_28d)", pm_e3),
        ("Ridge_Compact (S2)", ps_e3),
        ("SARIMAX_DynamicReg (none)", psar0_e3),
        ("SARIMAX_DynamicReg (S2)", psars2_e3),
    ):
        err_pk = pred_2d[pk80_mask] - yt_e3[pk80_mask]
        p6_decomp_rows.append(
            {
                "evidence_tier": EVIDENCE_TIER,
                "grid": "ERCO",
                "window": "W3",
                "n_peak_hours": n_pk80_h,
                "n_peak_days": n_pk80_d,
                "peak_threshold_mw": round(thr80_e3, 2),
                "scheme": sch_lbl,
                "under_mean_mw": round(float(np.mean(np.maximum(0.0, -err_pk))), 2),
                "over_mean_mw": round(float(np.mean(np.maximum(0.0, err_pk))), 2),
                "total_mae_mw": round(float(np.mean(np.abs(err_pk))), 2),
                "bias_pred_minus_actual_mw": round(float(np.mean(err_pk)), 2),
            }
        )
    p6_decomp_df = pd.DataFrame(p6_decomp_rows)
    p6_decomp_df.to_csv(out_dir / "exp_post_p6_peak_decomposition.csv", index=False)

    # 6C-2: Common-timestamp W3 alignment with official EIA-930 BA day-ahead forecast (ERCO & ISNE)
    eia930_w3_rows: list[dict[str, Any]] = []
    for g_c in ("ERCO", "ISNE"):
        sch_files = {
            "Ridge": f"{g_c.lower()}__ridge_compact__none.csv",
            "Ridge_S2": f"{g_c.lower()}__ridge_compact__temp_weighted_28d_complete.csv",
            "SARIMAX": f"{g_c.lower()}__sarimax_dynamicreg__none.csv",
            "SARIMAX_S2": f"{g_c.lower()}__sarimax_dynamicreg__temp_weighted_28d_complete.csv",
            "EIA930_BA": f"{g_c.lower()}__eia930_ba_dayahead_forecast__none.csv",
        }
        merged_g = None
        for s_k, fn_s in sch_files.items():
            f_s = pd.read_csv(fin_hr_dir / fn_s)
            f_s = f_s[f_s["local_date"].between("2025-01-30", "2025-12-31")][
                ["target_utc", "local_date", "local_hour", "y_true_mw", "y_pred_mw"]
            ].rename(columns={"y_true_mw": f"yt_{s_k}", "y_pred_mw": f"yp_{s_k}"})
            merged_g = f_s if merged_g is None else merged_g.merge(f_s, on=["target_utc", "local_date", "local_hour"], how="inner")

        y_ref_g = merged_g["yt_Ridge"]
        for s_k in sch_files:
            y_cur = merged_g[f"yt_{s_k}"]
            assert (y_ref_g.isna() == y_cur.isna()).all(), f"y_true NaN mismatch on {g_c} {s_k}"
            fin_b = y_ref_g.notna() & y_cur.notna()
            assert np.allclose(y_ref_g[fin_b], y_cur[fin_b], rtol=0, atol=1e-9), f"y_true value mismatch on {g_c} {s_k}"

        cm_mask = y_ref_g.notna()
        for s_k in sch_files:
            cm_mask = cm_mask & merged_g[f"yp_{s_k}"].notna()
        cm_df = merged_g[cm_mask].copy()
        n_cm_h = int(len(cm_df))
        n_cm_d = int(cm_df["local_date"].nunique())
        yt_cm = cm_df["yt_Ridge"].to_numpy(dtype=float)
        for s_k in sch_files:
            err_cm = cm_df[f"yp_{s_k}"].to_numpy(dtype=float) - yt_cm
            eia930_w3_rows.append(
                {
                    "evidence_tier": EVIDENCE_TIER,
                    "grid": g_c,
                    "window": "W3",
                    "scheme": s_k,
                    "n_common_hours": n_cm_h,
                    "n_common_days": n_cm_d,
                    "hourly_mae_mw": round(float(np.mean(np.abs(err_cm))), 2),
                    "bias_pred_minus_actual_mw": round(float(np.mean(err_cm)), 2),
                    "under_mean_mw": round(float(np.mean(np.maximum(0.0, -err_cm))), 2),
                    "over_mean_mw": round(float(np.mean(np.maximum(0.0, err_cm))), 2),
                }
            )
    eia930_w3_df = pd.DataFrame(eia930_w3_rows)
    eia930_w3_df.to_csv(out_dir / "exp_post_w3_common_eia930_alignment.csv", index=False)

    verifications["part6_p1_p8_hac_sensitivity"] = hac_sens_rows
    verifications["part6_w1_vs_w3_relative_improvements"] = w1_w3_rel_rows
    verifications["part6_erco_w3_15day_avoided_all24h_summary"] = {
        "evidence_tier": EVIDENCE_TIER,
        "selection_status": "ex_post_selected_by_outcome_not_ex_ante_rule",
        "n_days": int(len(avoid15_df)),
        "still_daily_mae_worse_vs_raw_days": int(avoid15_df["s2_still_daily_worse_vs_raw"].sum()),
        "recovered_to_raw_or_better_days": int((~avoid15_df["s2_still_daily_worse_vs_raw"]).sum()),
        "s2_better_than_med28d_days": int((avoid15_df["s2_minus_med28d_mw"] < 0).sum()),
        "mean_raw_mae_mw": round(float(avoid15_df["raw_ridge_mae_mw"].mean()), 2),
        "mean_med28d_mae_mw": round(float(avoid15_df["med28d_mae_mw"].mean()), 2),
        "mean_s2_mae_mw": round(float(avoid15_df["s2_mae_mw"].mean()), 2),
        "mean_med28d_excess_vs_raw_mw": round(float(avoid15_df["med28d_minus_raw_mw"].mean()), 2),
        "mean_s2_excess_vs_raw_mw": round(float(avoid15_df["s2_minus_raw_mw"].mean()), 2),
        "mean_s2_mitigation_vs_med28d_mw": round(float(avoid15_df["s2_minus_med28d_mw"].mean()), 2),
        "s2_total_degraded_hours": int(avoid15_df["s2_worse_hours_of_24"].sum()),
        "s2_total_hours": int(len(avoid15_df) * 24),
        "s2_degraded_hours_share_pct": round(100.0 * float(avoid15_df["s2_worse_hours_of_24"].sum()) / (len(avoid15_df) * 24), 2),
        "s2_mean_degraded_hours_per_day": round(float(avoid15_df["s2_worse_hours_of_24"].mean()), 2),
        "s2_min_max_degraded_hours_per_day": [
            int(avoid15_df["s2_worse_hours_of_24"].min()),
            int(avoid15_df["s2_worse_hours_of_24"].max()),
        ],
    }
    verifications["part6_p6_peak_decomposition"] = p6_decomp_rows
    verifications["part6_w3_common_eia930_alignment"] = eia930_w3_rows

    # =========================================================================
    # PART 7: Error-Source 5-Dim Capability, Level-Only Control, Orthogonal MSE
    #         Decomposition, Common Complete-24h EIA-930 Benchmark & Robustness
    #         (Post-2025 Unlock Exploratory Deepening — NO new formal models)
    # =========================================================================
    def _cap5_metrics_complete24(yt_2d: np.ndarray, yp_2d: np.ndarray) -> dict[str, Any]:
        """Exact 5-dimension capability + peak timing + orthogonal MSE on complete 24h days."""
        assert yt_2d.ndim == 2 and yt_2d.shape[1] == 24 and yp_2d.shape == yt_2d.shape
        assert np.all(np.isfinite(yt_2d)) and np.all(np.isfinite(yp_2d))
        err = yp_2d - yt_2d
        d_overall_mae = np.abs(err).mean(axis=1)
        y_bar = yt_2d.mean(axis=1, keepdims=True)
        p_bar = yp_2d.mean(axis=1, keepdims=True)
        lvl_err = (p_bar - y_bar)[:, 0]
        d_level_mae = np.abs(lvl_err)
        shp_err = (yp_2d - p_bar) - (yt_2d - y_bar)
        d_shape_mae = np.abs(shp_err).mean(axis=1)
        d_peak_mae = np.abs(yp_2d.max(axis=1) - yt_2d.max(axis=1))
        # Adjacent hourly changes strictly within each complete 24h day (23 diffs/day, never across day/DST)
        ramp_err = np.diff(yp_2d, axis=1) - np.diff(yt_2d, axis=1)
        d_ramp_mae = np.abs(ramp_err).mean(axis=1)
        # Earliest-hour tie-breaking via np.argmax
        pk_h_true = np.argmax(yt_2d, axis=1)
        pk_h_pred = np.argmax(yp_2d, axis=1)
        d_pk_time_err = np.abs(pk_h_pred - pk_h_true).astype(float)
        mse_tot = float(np.mean(err ** 2))
        mse_lvl = float(np.mean(lvl_err ** 2))
        mse_shp = float(np.mean(shp_err ** 2))
        assert abs(mse_tot - (mse_lvl + mse_shp)) < 1e-4, f"MSE identity violated: {mse_tot} vs {mse_lvl + mse_shp}"
        return {
            "d_overall_mae": d_overall_mae,
            "d_level_mae": d_level_mae,
            "d_shape_mae": d_shape_mae,
            "d_peak_mae": d_peak_mae,
            "d_ramp_mae": d_ramp_mae,
            "d_pk_time_err": d_pk_time_err,
            "ramp_err_23": ramp_err,
            "overall_hourly_mae_mw": float(np.mean(d_overall_mae)),
            "daily_level_mae_mw": float(np.mean(d_level_mae)),
            "intraday_shape_mae_mw": float(np.mean(d_shape_mae)),
            "daily_peak_load_mae_mw": float(np.mean(d_peak_mae)),
            "adj_hourly_ramp_mae_mw": float(np.mean(d_ramp_mae)),
            "peak_timing_mae_hr": float(np.mean(d_pk_time_err)),
            "peak_timing_hit_pm1h_pct": float(100.0 * np.mean(d_pk_time_err <= 1.0)),
            "signed_bias_pred_minus_actual_mw": float(np.mean(err)),
            "mean_under_mw": float(np.mean(np.maximum(0.0, -err))),
            "mean_over_mw": float(np.mean(np.maximum(0.0, err))),
            "over_level_days": int(np.sum(lvl_err > 0.0)),
            "under_level_days": int(np.sum(lvl_err < 0.0)),
            "mse_total": mse_tot,
            "mse_level": mse_lvl,
            "mse_shape": mse_shp,
            "mse_level_share_pct": float(100.0 * mse_lvl / mse_tot),
            "mse_shape_share_pct": float(100.0 * mse_shp / mse_tot),
        }

    def _cap5_row(
        sample_group: str,
        grid: str,
        window: str,
        n_c24: int,
        n_valid: int,
        scheme: str,
        m: dict[str, Any],
        tier: str = EVIDENCE_TIER,
    ) -> dict[str, Any]:
        return {
            "evidence_tier": tier,
            "sample_group": sample_group,
            "grid": grid,
            "window": window,
            "n_complete24_days": int(n_c24),
            "n_valid_days_in_window": int(n_valid),
            "n_hours": int(n_c24 * 24),
            "scheme": scheme,
            "overall_hourly_mae_mw": round(m["overall_hourly_mae_mw"], 2),
            "daily_level_mae_mw": round(m["daily_level_mae_mw"], 2),
            "intraday_shape_mae_mw": round(m["intraday_shape_mae_mw"], 2),
            "daily_peak_load_mae_mw": round(m["daily_peak_load_mae_mw"], 2),
            "adj_hourly_ramp_mae_mw": round(m["adj_hourly_ramp_mae_mw"], 2),
            "peak_timing_mae_hr": round(m["peak_timing_mae_hr"], 2),
            "peak_timing_hit_pm1h_pct": round(m["peak_timing_hit_pm1h_pct"], 2),
            "peak_tie_rule": "earliest_hour_argmax",
            "signed_bias_pred_minus_actual_mw": round(m["signed_bias_pred_minus_actual_mw"], 2),
            "mean_under_mw": round(m["mean_under_mw"], 2),
            "mean_over_mw": round(m["mean_over_mw"], 2),
            "over_level_days": int(m["over_level_days"]),
            "under_level_days": int(m["under_level_days"]),
            "mse_total": round(m["mse_total"], 2),
            "mse_level": round(m["mse_level"], 2),
            "mse_shape": round(m["mse_shape"], 2),
            "mse_level_share_pct": round(m["mse_level_share_pct"], 2),
            "mse_shape_share_pct": round(m["mse_shape_share_pct"], 2),
        }

    def _mse_decomp_row(
        sample_group: str,
        grid: str,
        window: str,
        n_c24: int,
        contrast_label: str,
        sign_def: str,
        m_a: dict[str, Any],
        m_b: dict[str, Any],
        tier: str = EVIDENCE_TIER,
    ) -> dict[str, Any]:
        dt = float(m_a["mse_total"] - m_b["mse_total"])
        dl = float(m_a["mse_level"] - m_b["mse_level"])
        ds = float(m_a["mse_shape"] - m_b["mse_shape"])
        assert abs(dt - (dl + ds)) < 1e-4
        return {
            "evidence_tier": tier,
            "sample_group": sample_group,
            "grid": grid,
            "window": window,
            "n_complete24_days": int(n_c24),
            "contrast_label": contrast_label,
            "sign_definition": sign_def,
            "delta_mse_total": round(dt, 2),
            "delta_mse_level": round(dl, 2),
            "delta_mse_shape": round(ds, 2),
            "level_share_pct": round(100.0 * dl / dt, 2) if abs(dt) > 1e-9 else None,
            "shape_share_pct": round(100.0 * ds / dt, 2) if abs(dt) > 1e-9 else None,
        }

    def _mbb_7_14_28(diff_1d: np.ndarray) -> dict[str, Any]:
        out_b: dict[str, Any] = {"mean": round(float(np.mean(diff_1d)), 2)}
        for blk_sz in (7, 14, 28):
            r_b = _moving_block_bootstrap_mean_1d(diff_1d, block_size=blk_sz, n_boot=2000, seed=42)
            out_b[f"ci95_{blk_sz}d"] = [round(r_b["ci_low"], 2), round(r_b["ci_high"], 2)]
        return out_b

    cap5_rows: list[dict[str, Any]] = []
    mse_decomp_rows: list[dict[str, Any]] = []
    part7_summary: dict[str, Any] = {
        "evidence_tier": EVIDENCE_TIER,
        "analytical_level_only_disclaimer": (
            "Ridge_S2_LevelOnly is strictly a dispatch-time causal analytical decomposition "
            "(y_hat_raw + mean_h(y_hat_S2 - y_hat_raw)) to separate daily level shift from hourly shape "
            "adjustment, NOT a newly added formal forecasting model."
        ),
        "ramp_definition_note": (
            "Adjacent hourly load changes are computed strictly within complete 24-hour days "
            "(23 within-day transitions/day; no cross-day, missing-hour, or DST boundary diffs) "
            "on EIA-930 reported Demand (MW), NOT net-load ramp after subtracting all renewables."
        ),
        "mse_share_note": (
            "MSE_Total = MSE_Level + MSE_Shape is an exact mathematical orthogonal decomposition "
            "(negative and >100% shares retained without truncation), NOT causal attribution or recoverable economic share."
        ),
        "internal_w3_level_only_and_cis": {},
        "common_w3_eia930_benchmark_and_winloss": {},
        "erco_lomo_and_extreme_day_sensitivity": {},
        "dev_2024_directional_replication": {},
        "gfs_d1_d2_splice_05_to_06_audit": {},
    }

    for g_c in ("ERCO", "ISNE"):
        vd_w3 = grid_frames[g_c]["dates"]["W3"]
        n_valid_w3 = len(vd_w3)
        yt_raw, p_r_raw = pivot_hourly_frame_2d(grid_frames[g_c]["Ridge_Compact"]["none"], vd_w3)
        _, p_r_med = pivot_hourly_frame_2d(grid_frames[g_c]["Ridge_Compact"]["median_28d_complete"], vd_w3)
        _, p_r_s2 = pivot_hourly_frame_2d(grid_frames[g_c]["Ridge_Compact"]["temp_weighted_28d_complete"], vd_w3)
        _, p_s_raw = pivot_hourly_frame_2d(grid_frames[g_c]["SARIMAX_DynamicReg"]["none"], vd_w3)
        _, p_s_s2 = pivot_hourly_frame_2d(grid_frames[g_c]["SARIMAX_DynamicReg"]["temp_weighted_28d_complete"], vd_w3)

        c24_int = (
            np.all(np.isfinite(yt_raw), axis=1)
            & np.all(np.isfinite(p_r_raw), axis=1)
            & np.all(np.isfinite(p_r_med), axis=1)
            & np.all(np.isfinite(p_r_s2), axis=1)
            & np.all(np.isfinite(p_s_raw), axis=1)
            & np.all(np.isfinite(p_s_s2), axis=1)
        )
        d_c24 = [vd_w3[i] for i in range(n_valid_w3) if c24_int[i]]
        n_c24 = len(d_c24)
        yt_c = yt_raw[c24_int]
        pr0_c, prm_c, prs_c = p_r_raw[c24_int], p_r_med[c24_int], p_r_s2[c24_int]
        ps0_c, pss_c = p_s_raw[c24_int], p_s_s2[c24_int]
        # Causal dispatch-time Level-Only S2 analytical decomposition
        pr_lvl_c = pr0_c + (prs_c - pr0_c).mean(axis=1, keepdims=True)

        sch_int = {
            "Ridge_raw": pr0_c,
            "Ridge_med28d": prm_c,
            "Ridge_S2_LevelOnly": pr_lvl_c,
            "Ridge_S2": prs_c,
            "SARIMAX_raw": ps0_c,
            "SARIMAX_S2": pss_c,
        }
        m_int = {k: _cap5_metrics_complete24(yt_c, arr) for k, arr in sch_int.items()}
        for k in sch_int:
            cap5_rows.append(_cap5_row("w3_internal_complete24", g_c, "W3", n_c24, n_valid_w3, k, m_int[k]))

        # Part 5 internal MSE decompositions (4 pairs)
        for c_lbl, s_def, ka, kb in (
            ("Raw_Ridge_to_med28d", "gain_ref_minus_cand", "Ridge_raw", "Ridge_med28d"),
            ("Raw_Ridge_to_S2", "gain_ref_minus_cand", "Ridge_raw", "Ridge_S2"),
            ("med28d_to_S2", "gain_ref_minus_cand", "Ridge_med28d", "Ridge_S2"),
            ("Matched_raw_Ridge_minus_SARIMAX", "gap_ridge_minus_sarimax", "Ridge_raw", "SARIMAX_raw"),
            ("Matched_S2_Ridge_minus_SARIMAX", "gap_ridge_minus_sarimax", "Ridge_S2", "SARIMAX_S2"),
        ):
            mse_decomp_rows.append(_mse_decomp_row("w3_internal_complete24", g_c, "W3", n_c24, c_lbl, s_def, m_int[ka], m_int[kb]))

        # Part 4 level-only analytical control & 7/14/28d CIs
        raw_minus_s2 = m_int["Ridge_raw"]["overall_hourly_mae_mw"] - m_int["Ridge_S2"]["overall_hourly_mae_mw"]
        raw_minus_lvl = m_int["Ridge_raw"]["overall_hourly_mae_mw"] - m_int["Ridge_S2_LevelOnly"]["overall_hourly_mae_mw"]
        r_ret = 100.0 * raw_minus_lvl / raw_minus_s2 if abs(raw_minus_s2) > 1e-6 else float("nan")
        mae_imp_mask = m_int["Ridge_S2"]["d_overall_mae"] < m_int["Ridge_raw"]["d_overall_mae"]
        ramp_wrs_mask = m_int["Ridge_S2"]["d_ramp_mae"] > m_int["Ridge_raw"]["d_ramp_mae"]
        both_imp_wrs = mae_imp_mask & ramp_wrs_mask

        cis_g = {}
        for pair_lbl, ka, kb in (
            ("S2_minus_raw", "Ridge_S2", "Ridge_raw"),
            ("S2_minus_LevelOnly", "Ridge_S2", "Ridge_S2_LevelOnly"),
            ("S2_minus_med28d", "Ridge_S2", "Ridge_med28d"),
            ("Ridge_S2_minus_SARIMAX_S2", "Ridge_S2", "SARIMAX_S2"),
        ):
            cis_g[pair_lbl] = {
                dim_k: _mbb_7_14_28(m_int[ka][dim_col] - m_int[kb][dim_col])
                for dim_k, dim_col in (
                    ("overall_mae", "d_overall_mae"),
                    ("level_mae", "d_level_mae"),
                    ("shape_mae", "d_shape_mae"),
                    ("peak_mae", "d_peak_mae"),
                    ("ramp_mae", "d_ramp_mae"),
                )
            }
        part7_summary["internal_w3_level_only_and_cis"][g_c] = {
            "n_complete24_days": n_c24,
            "n_valid_days_in_w3": n_valid_w3,
            "raw_minus_s2_mae_mw": round(raw_minus_s2, 2),
            "raw_minus_level_only_mae_mw": round(raw_minus_lvl, 2),
            "level_only_minus_s2_mae_mw": round(m_int["Ridge_S2_LevelOnly"]["overall_hourly_mae_mw"] - m_int["Ridge_S2"]["overall_hourly_mae_mw"], 2),
            "retention_ratio_R_pct": round(r_ret, 2),
            "retention_ratio_interpretable": bool(raw_minus_s2 > 50.0),
            "n_days_mae_improved_s2_vs_raw": int(mae_imp_mask.sum()),
            "n_days_mae_improved_and_ramp_worsened": int(both_imp_wrs.sum()),
            "pct_all_complete_days_mae_imp_ramp_wrs": round(100.0 * float(both_imp_wrs.mean()), 2),
            "pct_of_mae_improved_days_ramp_wrs": round(100.0 * float(both_imp_wrs.sum()) / max(1, int(mae_imp_mask.sum())), 2),
            "paired_block_cis_7_14_28d": cis_g,
        }

        # Part 6: Strictly common complete-24h sample with official EIA-930 BA forecast
        f_eia = pd.read_csv(fin_hr_dir / f"{g_c.lower()}__eia930_ba_dayahead_forecast__none.csv")
        f_eia = f_eia[f_eia["local_date"].between("2025-01-30", "2025-12-31")].copy()
        yt_eia_chk, p_eia_raw = pivot_hourly_frame_2d(f_eia, vd_w3)
        fin_both_yt = np.isfinite(yt_raw) & np.isfinite(yt_eia_chk)
        assert np.allclose(yt_raw[fin_both_yt], yt_eia_chk[fin_both_yt], rtol=0.0, atol=1e-9)
        c24_eia = c24_int & np.all(np.isfinite(p_eia_raw), axis=1)
        d_eia = [vd_w3[i] for i in range(n_valid_w3) if c24_eia[i]]
        n_eia = len(d_eia)
        yt_e = yt_raw[c24_eia]
        sch_eia = {
            "Ridge_raw": p_r_raw[c24_eia],
            "Ridge_S2": p_r_s2[c24_eia],
            "SARIMAX_raw": p_s_raw[c24_eia],
            "SARIMAX_S2": p_s_s2[c24_eia],
            "EIA930_BA": p_eia_raw[c24_eia],
        }
        m_eia = {k: _cap5_metrics_complete24(yt_e, arr) for k, arr in sch_eia.items()}
        for k in sch_eia:
            cap5_rows.append(_cap5_row("w3_common_complete24_with_eia930", g_c, "W3", n_eia, n_valid_w3, k, m_eia[k]))

        for c_lbl, ka in (
            ("Reality_gap_Ridge_S2_minus_EIA930_BA", "Ridge_S2"),
            ("Reality_gap_SARIMAX_S2_minus_EIA930_BA", "SARIMAX_S2"),
        ):
            mse_decomp_rows.append(
                _mse_decomp_row("w3_common_complete24_with_eia930", g_c, "W3", n_eia, c_lbl, "gap_model_minus_eia930", m_eia[ka], m_eia["EIA930_BA"])
            )

        wl_eia = {}
        for k in ("Ridge_raw", "Ridge_S2", "SARIMAX_raw", "SARIMAX_S2"):
            diff_lvl = m_eia[k]["d_level_mae"] - m_eia["EIA930_BA"]["d_level_mae"]
            wl_eia[k] = {
                "model_win_days_level": int(np.sum(diff_lvl < 0.0)),
                "eia930_win_days_level": int(np.sum(diff_lvl > 0.0)),
                "tie_days_level": int(np.sum(diff_lvl == 0.0)),
                "level_mae_diff_7_14_28d": _mbb_7_14_28(diff_lvl),
                "overall_mae_diff_7_14_28d": _mbb_7_14_28(m_eia[k]["d_overall_mae"] - m_eia["EIA930_BA"]["d_overall_mae"]),
                "shape_mae_diff_7_14_28d": _mbb_7_14_28(m_eia[k]["d_shape_mae"] - m_eia["EIA930_BA"]["d_shape_mae"]),
                "ramp_mae_diff_7_14_28d": _mbb_7_14_28(m_eia[k]["d_ramp_mae"] - m_eia["EIA930_BA"]["d_ramp_mae"]),
            }
        part7_summary["common_w3_eia930_benchmark_and_winloss"][g_c] = {
            "n_common_complete24_days": n_eia,
            "n_common_hours": int(n_eia * 24),
            "daily_level_and_5dim_vs_eia930": wl_eia,
        }

        # Part 7.5: GFS d1/d2 splice audit at 05:00 -> 06:00 local ramp — strictly separated:
        #   (a) internal complete-24h sample (ERCO: 332d, ISNE: 332d) WITHOUT EIA930_BA;
        #   (b) common complete-24h sample WITH EIA930_BA (ERCO: 331d, ISNE: 332d) where ALL schemes share exact days/hours.
        def _splice_stats(arr_r23: np.ndarray) -> dict[str, Any]:
            hr_mae_23 = np.abs(arr_r23).mean(axis=0)
            mx_i = int(np.argmax(hr_mae_23))
            return {
                "h04_to_05_mw": round(float(hr_mae_23[4]), 2),
                "h05_to_06_gfs_d1_d2_splice_mw": round(float(hr_mae_23[5]), 2),
                "h06_to_07_mw": round(float(hr_mae_23[6]), 2),
                "avg_23_transitions_mw": round(float(hr_mae_23.mean()), 2),
                "max_transition_hour": f"{mx_i:02d}->{mx_i + 1:02d}",
                "max_transition_mw": round(float(hr_mae_23[mx_i]), 2),
            }

        m_eia_med = _cap5_metrics_complete24(yt_e, p_r_med[c24_eia])
        part7_summary["gfs_d1_d2_splice_05_to_06_audit"][g_c] = {
            "internal_complete24_sample": {
                "n_days": n_c24,
                "schemes": {
                    k_s: _splice_stats(m_int[k_s]["ramp_err_23"])
                    for k_s in ("Ridge_raw", "Ridge_med28d", "Ridge_S2", "SARIMAX_raw", "SARIMAX_S2")
                },
            },
            "common_complete24_with_eia930_sample": {
                "n_days": n_eia,
                "schemes": {
                    "Ridge_raw": _splice_stats(m_eia["Ridge_raw"]["ramp_err_23"]),
                    "Ridge_med28d": _splice_stats(m_eia_med["ramp_err_23"]),
                    "Ridge_S2": _splice_stats(m_eia["Ridge_S2"]["ramp_err_23"]),
                    "SARIMAX_raw": _splice_stats(m_eia["SARIMAX_raw"]["ramp_err_23"]),
                    "SARIMAX_S2": _splice_stats(m_eia["SARIMAX_S2"]["ramp_err_23"]),
                    "EIA930_BA": _splice_stats(m_eia["EIA930_BA"]["ramp_err_23"]),
                },
            },
        }

        # Part 7.2 & 7.4: ERCO LOMO & extreme-day MSE sensitivity
        if g_c == "ERCO":
            mos_int = np.array([int(d.split("-")[1]) for d in d_c24])
            lomo_R: dict[str, float] = {}
            for mo in sorted(set(mos_int.tolist())):
                km = mos_int != mo
                d_r = float(m_int["Ridge_raw"]["d_overall_mae"][km].mean())
                d_l = float(m_int["Ridge_S2_LevelOnly"]["d_overall_mae"][km].mean())
                d_s = float(m_int["Ridge_S2"]["d_overall_mae"][km].mean())
                lomo_R[f"omit_2025-{mo:02d}"] = round(100.0 * (d_r - d_l) / (d_r - d_s), 2)

            mos_eia = np.array([int(d.split("-")[1]) for d in d_eia])
            lomo_eia_lvl: dict[str, float] = {}
            for mo in sorted(set(mos_eia.tolist())):
                km = mos_eia != mo
                m_s_sub = _cap5_metrics_complete24(yt_e[km], sch_eia["Ridge_S2"][km])
                m_e_sub = _cap5_metrics_complete24(yt_e[km], sch_eia["EIA930_BA"][km])
                lomo_eia_lvl[f"omit_2025-{mo:02d}"] = round(
                    100.0 * (m_s_sub["mse_level"] - m_e_sub["mse_level"]) / (m_s_sub["mse_total"] - m_e_sub["mse_total"]), 2
                )

            day_mse_s2_int = ((prs_c - yt_c) ** 2).mean(axis=1)
            order_worst_int = np.argsort(day_mse_s2_int)[::-1]
            top5_worst_dates = [
                {"local_date": d_c24[int(i)], "ridge_s2_rmse_mw": round(float(np.sqrt(day_mse_s2_int[int(i)])), 2)}
                for i in order_worst_int[:5]
            ]
            day_mse_s2_eia = ((sch_eia["Ridge_S2"] - yt_e) ** 2).mean(axis=1)
            order_worst_eia = np.argsort(day_mse_s2_eia)[::-1]
            ext_sens = {}
            for k_drop in (1, 5):
                keep_int = np.ones(n_c24, dtype=bool)
                keep_int[order_worst_int[:k_drop]] = False
                mr_sub = _cap5_metrics_complete24(yt_c[keep_int], pr0_c[keep_int])
                ms_sub = _cap5_metrics_complete24(yt_c[keep_int], prs_c[keep_int])
                gain_lvl_sh = 100.0 * (mr_sub["mse_level"] - ms_sub["mse_level"]) / (mr_sub["mse_total"] - ms_sub["mse_total"])

                keep_eia = np.ones(n_eia, dtype=bool)
                keep_eia[order_worst_eia[:k_drop]] = False
                ms_e_sub = _cap5_metrics_complete24(yt_e[keep_eia], sch_eia["Ridge_S2"][keep_eia])
                me_e_sub = _cap5_metrics_complete24(yt_e[keep_eia], sch_eia["EIA930_BA"][keep_eia])
                gap_lvl_sh = 100.0 * (ms_e_sub["mse_level"] - me_e_sub["mse_level"]) / (ms_e_sub["mse_total"] - me_e_sub["mse_total"])
                ext_sens[f"drop_top_{k_drop}_worst_ridge_s2_mse_days"] = {
                    "raw_to_s2_gain_level_mse_share_pct": round(gain_lvl_sh, 2),
                    "ridge_s2_minus_eia930_gap_level_mse_share_pct": round(gap_lvl_sh, 2),
                }
            part7_summary["erco_lomo_and_extreme_day_sensitivity"] = {
                "lomo_level_only_retention_R_min_max_pct": [min(lomo_R.values()), max(lomo_R.values())],
                "lomo_level_only_retention_R_by_month": lomo_R,
                "lomo_ridge_s2_minus_eia930_level_mse_share_min_max_pct": [min(lomo_eia_lvl.values()), max(lomo_eia_lvl.values())],
                "lomo_ridge_s2_minus_eia930_level_mse_share_by_month": lomo_eia_lvl,
                "top5_worst_ridge_s2_mse_days": top5_worst_dates,
                "extreme_day_mse_sensitivity": ext_sens,
            }

        # Part 7.3: 2024 Development-Period Directional Replication (2024-03-01..2024-12-30, 303 complete days)
        f24_r = _load_2024_base_frame(g_c, "Ridge_Compact")
        f24_s = _load_2024_base_frame(g_c, "SARIMAX_DynamicReg")
        d24_all = sorted(f24_r["local_date"].unique().tolist())
        f24_r_med = apply_causal_error_correction(
            f24_r, rule="median_28d_complete", load_pub_buffer_hours=pub_buf, cold_start_fill_zero=False, temp_weight_tau_c=s2_tau
        )
        f24_r_s2 = apply_causal_error_correction(
            f24_r, rule="temp_weighted_28d_complete", load_pub_buffer_hours=pub_buf, cold_start_fill_zero=False, temp_weight_tau_c=s2_tau
        )
        d24_cal = [d for d in d24_all if "2024-03-01" <= d <= "2024-12-30"]
        yt24, p24_r0 = pivot_hourly_frame_2d(f24_r, d24_cal)
        _, p24_rm = pivot_hourly_frame_2d(f24_r_med, d24_cal)
        _, p24_rs = pivot_hourly_frame_2d(f24_r_s2, d24_cal)
        _, p24_s0 = pivot_hourly_frame_2d(f24_s, d24_cal)
        c24_24 = (
            np.all(np.isfinite(yt24), axis=1)
            & np.all(np.isfinite(p24_r0), axis=1)
            & np.all(np.isfinite(p24_rm), axis=1)
            & np.all(np.isfinite(p24_rs), axis=1)
            & np.all(np.isfinite(p24_s0), axis=1)
        )
        n24 = int(c24_24.sum())
        yt24_c = yt24[c24_24]
        p24_r0_c, p24_rm_c, p24_rs_c, p24_s0_c = p24_r0[c24_24], p24_rm[c24_24], p24_rs[c24_24], p24_s0[c24_24]
        p24_lvl_c = p24_r0_c + (p24_rs_c - p24_r0_c).mean(axis=1, keepdims=True)
        dev_tier = "dev_period_2024_directional_check"
        sch24 = {
            "Ridge_raw": p24_r0_c,
            "Ridge_med28d": p24_rm_c,
            "Ridge_S2_LevelOnly": p24_lvl_c,
            "Ridge_S2": p24_rs_c,
            "SARIMAX_raw": p24_s0_c,
        }
        m24 = {k: _cap5_metrics_complete24(yt24_c, arr) for k, arr in sch24.items()}
        for k in sch24:
            cap5_rows.append(_cap5_row("dev_2024_mardec_complete24", g_c, "2024_MarDec", n24, len(d24_cal), k, m24[k], tier=dev_tier))
        mse_decomp_rows.append(
            _mse_decomp_row("dev_2024_mardec_complete24", g_c, "2024_MarDec", n24, "Raw_Ridge_to_S2", "gain_ref_minus_cand", m24["Ridge_raw"], m24["Ridge_S2"], tier=dev_tier)
        )
        d24_denom = m24["Ridge_raw"]["overall_hourly_mae_mw"] - m24["Ridge_S2"]["overall_hourly_mae_mw"]
        d24_num = m24["Ridge_raw"]["overall_hourly_mae_mw"] - m24["Ridge_S2_LevelOnly"]["overall_hourly_mae_mw"]
        part7_summary["dev_2024_directional_replication"][g_c] = {
            "evidence_tier": dev_tier,
            "n_complete24_days": n24,
            "raw_minus_s2_mae_mw": round(d24_denom, 2),
            "retention_ratio_R_pct": round(100.0 * d24_num / d24_denom, 2) if abs(d24_denom) > 1e-6 else None,
            "raw_to_s2_mse_gain_level_share_pct": round(
                100.0 * (m24["Ridge_raw"]["mse_level"] - m24["Ridge_S2"]["mse_level"]) / (m24["Ridge_raw"]["mse_total"] - m24["Ridge_S2"]["mse_total"]), 2
            ),
            "ridge_s2_ramp_minus_raw_mw": round(m24["Ridge_S2"]["adj_hourly_ramp_mae_mw"] - m24["Ridge_raw"]["adj_hourly_ramp_mae_mw"], 2),
        }

    cap5_df = pd.DataFrame(cap5_rows)
    mse_decomp_df = pd.DataFrame(mse_decomp_rows)
    cap5_df.to_csv(out_dir / "exp_post_5dim_capability_and_level_decomp.csv", index=False)
    mse_decomp_df.to_csv(out_dir / "exp_post_mse_orthogonal_decomposition.csv", index=False)
    verifications["part7_error_source_deepening"] = part7_summary

    # =========================================================================
    # PART 8: Academic Fixes (Paired Ratio R CI, Cross-Day Seam, ERCO Feb 19
    #         Complementarity Audit, Weather-Only GFS Splice), Intense-Ramp
    #         Stratification & Max-Ramp Hour Audit, and Minimal Separated
    #         Shape Shrinkage (lambda in {0.0, 0.5, 1.0}) — Exploratory Only
    # =========================================================================
    def _mbb_idx_p8(T_len: int, blk_sz: int, n_boot: int = 2000, seed: int = 42) -> np.ndarray:
        blk = max(1, min(int(blk_sz), T_len))
        n_st = T_len - blk + 1
        n_bl = int(np.ceil(T_len / blk))
        rng_p8 = np.random.default_rng(seed)
        st = rng_p8.integers(0, n_st, size=(n_boot, n_bl))
        return (st[:, :, None] + np.arange(blk)[None, None, :]).reshape(n_boot, -1)[:, :T_len]

    def _mbb_ratio_7_14_28(num_1d: np.ndarray, den_1d: np.ndarray, scale: float = 100.0) -> dict[str, Any]:
        n_a = np.asarray(num_1d, dtype=float)
        d_a = np.asarray(den_1d, dtype=float)
        pt = float(scale * n_a.sum() / d_a.sum()) if abs(d_a.sum()) > 1e-12 else float("nan")
        out_r: dict[str, Any] = {
            "point_pct": round(pt, 2),
            "num_mean_mw": round(float(n_a.mean()), 2),
            "den_mean_mw": round(float(d_a.mean()), 2),
        }
        for b_sz in (7, 14, 28):
            idx_b = _mbb_idx_p8(len(n_a), b_sz, 2000, 42)
            ns_b = n_a[idx_b].sum(axis=1)
            ds_b = d_a[idx_b].sum(axis=1)
            out_r[f"den_le_0_draws_{b_sz}d"] = int(np.sum(ds_b <= 0.0))
            ok_b = np.abs(ds_b) > 1e-12
            rat_b = scale * ns_b[ok_b] / ds_b[ok_b]
            out_r[f"ci95_{b_sz}d_pct"] = [round(float(np.quantile(rat_b, 0.025)), 2), round(float(np.quantile(rat_b, 0.975)), 2)]
        return out_r

    def _mbb_strat_7_14_28(sum_diff_1d: np.ndarray, cnt_1d: np.ndarray) -> dict[str, Any]:
        s_a = np.asarray(sum_diff_1d, dtype=float)
        c_a = np.asarray(cnt_1d, dtype=float)
        out_s: dict[str, Any] = {"mean": round(float(s_a.sum() / c_a.sum()), 2)}
        for b_sz in (7, 14, 28):
            idx_b = _mbb_idx_p8(len(s_a), b_sz, 2000, 42)
            bs = s_a[idx_b].sum(axis=1)
            bc = np.maximum(c_a[idx_b].sum(axis=1), 1.0)
            bm = bs / bc
            out_s[f"ci95_{b_sz}d"] = [round(float(np.quantile(bm, 0.025)), 2), round(float(np.quantile(bm, 0.975)), 2)]
        return out_s

    part8_summary: dict[str, Any] = {
        "evidence_tier": EVIDENCE_TIER,
        "scope_disclaimer": (
            "All Part 8 analyses (paired ratio bootstrap for R, cross-day seam continuity, ERCO Feb-19 "
            "complementarity audit, weather-input-only GFS splice diagnostic, intense-ramp stratification, "
            "ex-post vs ex-ante max-ramp audit, and fixed lambda in {0.0, 0.5, 1.0} linear shape shrinkage) "
            "are post-unlock exploratory analyses using existing hourly predictions only (no model retraining, "
            "no hyperparameter tuning, no new independent holdout sample)."
        ),
        "paired_ratio_bootstrap_R": {},
        "cross_day_seam_continuity_w3": {},
        "erco_ridge_sarimax_complementarity_audit": {},
        "gfs_weather_input_only_splice_w3": {},
        "max_ramp_ex_post_vs_ex_ante": {},
        "separated_shape_shrinkage_lambda_summary": {},
    }
    ramp_strat_rows: list[dict[str, Any]] = []
    sep_lam_rows: list[dict[str, Any]] = []
    gfs_wx_rows: list[dict[str, Any]] = []

    # Prepare complete-24h datasets for 2025 W3 & 2024 Dev
    p8_datasets: list[tuple[str, str, str, list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]] = []
    for g_c in ("ERCO", "ISNE"):
        # 2025 W3 complete-24h
        vd_25 = grid_frames[g_c]["dates"]["W3"]
        f25_r0 = grid_frames[g_c]["Ridge_Compact"]["none"]
        yt25, pr0_25 = pivot_hourly_frame_2d(f25_r0, vd_25)
        _, prm_25 = pivot_hourly_frame_2d(grid_frames[g_c]["Ridge_Compact"]["median_28d_complete"], vd_25)
        _, prs_25 = pivot_hourly_frame_2d(grid_frames[g_c]["Ridge_Compact"]["temp_weighted_28d_complete"], vd_25)
        _, ps0_25 = pivot_hourly_frame_2d(grid_frames[g_c]["SARIMAX_DynamicReg"]["none"], vd_25)
        _, pss_25 = pivot_hourly_frame_2d(grid_frames[g_c]["SARIMAX_DynamicReg"]["temp_weighted_28d_complete"], vd_25)
        c24_25 = (
            np.all(np.isfinite(yt25), axis=1)
            & np.all(np.isfinite(pr0_25), axis=1)
            & np.all(np.isfinite(prm_25), axis=1)
            & np.all(np.isfinite(prs_25), axis=1)
            & np.all(np.isfinite(ps0_25), axis=1)
            & np.all(np.isfinite(pss_25), axis=1)
        )
        d25_c = [vd_25[i] for i in range(len(vd_25)) if c24_25[i]]
        p8_datasets.append((g_c, "2025_W3", EVIDENCE_TIER, d25_c, yt25[c24_25], pr0_25[c24_25], prm_25[c24_25], prs_25[c24_25], f25_r0))

        # Part 2.3: ERCO Ridge_S2 vs SARIMAX_S2 Feb-19 & MSE uncertainty audit
        if g_c == "ERCO":
            yt_ec, prs_ec, pss_ec = yt25[c24_25], prs_25[c24_25], pss_25[c24_25]
            d_tot_day = ((prs_ec - yt_ec) ** 2).mean(axis=1) - ((pss_ec - yt_ec) ** 2).mean(axis=1)
            d_lvl_day = ((prs_ec - yt_ec).mean(axis=1)) ** 2 - ((pss_ec - yt_ec).mean(axis=1)) ** 2
            d_shp_day = (
                (((prs_ec - prs_ec.mean(axis=1, keepdims=True)) - (yt_ec - yt_ec.mean(axis=1, keepdims=True))) ** 2).mean(axis=1)
                - (((pss_ec - pss_ec.mean(axis=1, keepdims=True)) - (yt_ec - yt_ec.mean(axis=1, keepdims=True))) ** 2).mean(axis=1)
            )
            d_lvl_mae_day = np.abs((prs_ec - yt_ec).mean(axis=1)) - np.abs((pss_ec - yt_ec).mean(axis=1))
            idx_19 = d25_c.index("2025-02-19")
            keep_no19 = np.arange(len(d25_c)) != idx_19
            part8_summary["erco_ridge_sarimax_complementarity_audit"] = {
                "n_complete24_days": len(d25_c),
                "daily_level_mae_diff_7_14_28d": _mbb_7_14_28(d_lvl_mae_day),
                "total_mse_diff_7_14_28d": _mbb_7_14_28(d_tot_day),
                "level_mse_diff_7_14_28d": _mbb_7_14_28(d_lvl_day),
                "shape_mse_diff_7_14_28d": _mbb_7_14_28(d_shp_day),
                "feb19_single_day_share_of_level_mse_net_gap_pct": round(100.0 * float(d_lvl_day[idx_19] / d_lvl_day.sum()), 2),
                "feb19_single_day_share_of_total_mse_net_gap_pct": round(100.0 * float(d_tot_day[idx_19] / d_tot_day.sum()), 2),
                "drop_feb19_total_mse_diff_7_14_28d": _mbb_7_14_28(d_tot_day[keep_no19]),
                "drop_feb19_level_mae_diff_7_14_28d": _mbb_7_14_28(d_lvl_mae_day[keep_no19]),
                "interpretation": "candidate_hypothesis_only_not_proven_combination_gain",
            }

        # Part 2.5: Weather-input-only GFS splice diagnostic (strictly causal options only)
        raw_wx = pd.read_csv(resolve_project_path(f"data/processed/{g_c.lower()}_hourly_2021_2025.csv"))
        sub_wx = raw_wx[raw_wx["local_date"].isin(d25_c)].sort_values(["local_date", "local_hour"]).reset_index(drop=True)
        n_dw = len(d25_c)
        t_true = sub_wx["temperature_c"].to_numpy(dtype=float).reshape(n_dw, 24)
        t_d1 = sub_wx["fcst_temp_d1_c"].to_numpy(dtype=float).reshape(n_dw, 24)
        t_d2 = sub_wx["fcst_temp_d2_c"].to_numpy(dtype=float).reshape(n_dw, 24)
        assert np.all(np.isfinite(t_true)) and np.all(np.isfinite(t_d1)) and np.all(np.isfinite(t_d2))
        wx_opts = (
            ("1_current_d1_00_05_plus_d2_06_23", np.where(np.arange(24)[None, :] <= 5, t_d1, t_d2)),
            ("2_shift_h05_d1_00_04_plus_d2_05_23", np.where(np.arange(24)[None, :] <= 4, t_d1, t_d2)),
            ("3_all_day_d2_00_23", t_d2.copy()),
        )
        part8_summary["gfs_weather_input_only_splice_w3"][g_c] = []
        for opt_lbl, tf_opt in wx_opts:
            dt_e = np.abs(np.diff(tf_opt, axis=1) - np.diff(t_true, axis=1)).mean(axis=0)
            mx_wx = int(np.argmax(dt_e))
            w_rec = {
                "evidence_tier": EVIDENCE_TIER,
                "grid": g_c,
                "window": "W3",
                "n_complete24_days": n_dw,
                "weather_input_option": opt_lbl,
                "temp_mae_24h_c": round(float(np.abs(tf_opt - t_true).mean()), 3),
                "temp_mae_00_05_c": round(float(np.abs(tf_opt[:, :6] - t_true[:, :6]).mean()), 3),
                "adj_temp_change_mae_23h_c": round(float(dt_e.mean()), 3),
                "dt_03_to_04_c": round(float(dt_e[3]), 3),
                "dt_04_to_05_c": round(float(dt_e[4]), 3),
                "dt_05_to_06_c": round(float(dt_e[5]), 3),
                "dt_06_to_07_c": round(float(dt_e[6]), 3),
                "max_dt_transition_hour": f"{mx_wx:02d}->{mx_wx + 1:02d}",
                "max_dt_transition_c": round(float(dt_e[mx_wx]), 3),
            }
            gfs_wx_rows.append(w_rec)
            part8_summary["gfs_weather_input_only_splice_w3"][g_c].append(w_rec)

        # 2024 Dev complete-24h (303d)
        f24_r0 = _load_2024_base_frame(g_c, "Ridge_Compact")
        f24_rm = apply_causal_error_correction(f24_r0, rule="median_28d_complete", load_pub_buffer_hours=pub_buf, cold_start_fill_zero=False, temp_weight_tau_c=s2_tau)
        f24_rs = apply_causal_error_correction(f24_r0, rule="temp_weighted_28d_complete", load_pub_buffer_hours=pub_buf, cold_start_fill_zero=False, temp_weight_tau_c=s2_tau)
        vd_24 = sorted([d for d in f24_r0["local_date"].unique().tolist() if "2024-03-01" <= d <= "2024-12-30"])
        yt24, pr0_24 = pivot_hourly_frame_2d(f24_r0, vd_24)
        _, prm_24 = pivot_hourly_frame_2d(f24_rm, vd_24)
        _, prs_24 = pivot_hourly_frame_2d(f24_rs, vd_24)
        c24_24 = np.all(np.isfinite(yt24), axis=1) & np.all(np.isfinite(pr0_24), axis=1) & np.all(np.isfinite(prm_24), axis=1) & np.all(np.isfinite(prs_24), axis=1)
        d24_c = [vd_24[i] for i in range(len(vd_24)) if c24_24[i]]
        p8_datasets.append((g_c, "2024_MarDec_Dev", "dev_period_2024_directional_check", d24_c, yt24[c24_24], pr0_24[c24_24], prm_24[c24_24], prs_24[c24_24], f24_r0))

    for g_c, w_lbl, tier_lbl, d_list, yt_a, pr0_a, prm_a, prs_a, f_ref0 in p8_datasets:
        N_d = len(d_list)
        key_gw = f"{g_c}_{w_lbl}"
        c_mat = prs_a - pr0_a
        L_mat = c_mat.mean(axis=1, keepdims=True)
        S_mat = c_mat - L_mat
        max_abs_s_sum = float(np.max(np.abs(S_mat.sum(axis=1))))
        assert max_abs_s_sum < 1e-8, f"Daily shape adjustment sum not zero on {key_gw}: {max_abs_s_sum}"

        p_l0 = pr0_a + L_mat
        p_l05 = pr0_a + L_mat + 0.5 * S_mat
        p_l1 = prs_a
        assert np.allclose(np.diff(p_l0, axis=1), np.diff(pr0_a, axis=1), atol=1e-10)

        # Part 2.1: Paired moving-block ratio bootstrap for R
        d_mae_raw = np.abs(pr0_a - yt_a).mean(axis=1)
        d_mae_l0 = np.abs(p_l0 - yt_a).mean(axis=1)
        d_mae_l1 = np.abs(p_l1 - yt_a).mean(axis=1)
        part8_summary["paired_ratio_bootstrap_R"][key_gw] = {
            "evidence_tier": tier_lbl,
            "n_complete24_days": N_d,
            "ratio_R_paired_block_bootstrap": _mbb_ratio_7_14_28(d_mae_raw - d_mae_l0, d_mae_raw - d_mae_l1, scale=100.0),
            "abs_s2_minus_raw_mw": _mbb_7_14_28(d_mae_l1 - d_mae_raw),
            "abs_level_only_minus_raw_mw": _mbb_7_14_28(d_mae_l0 - d_mae_raw),
        }

        # Part 2.2: Cross-day seam continuity (23:00 -> next 00:00) on 2025 W3
        seam_idx_list: list[int] = []
        sub_ts = f_ref0[f_ref0["local_date"].isin(d_list)].sort_values(["local_date", "local_hour"])
        t_utc_2d = pd.to_datetime(sub_ts["target_utc"], utc=True).to_numpy().reshape(N_d, 24)
        d_utc_2d = pd.to_datetime(sub_ts["dispatch_utc"], utc=True).to_numpy().reshape(N_d, 24)
        for i_d in range(N_d - 1):
            cal_ok = (pd.Timestamp(d_list[i_d + 1]) - pd.Timestamp(d_list[i_d])).days == 1
            utc_dt_h = (t_utc_2d[i_d + 1, 0] - t_utc_2d[i_d, 23]) / np.timedelta64(1, "h")
            disp_dt_h = (d_utc_2d[i_d + 1, 0] - d_utc_2d[i_d, 23]) / np.timedelta64(1, "h")
            if cal_ok and abs(utc_dt_h - 1.0) < 1e-6 and abs(disp_dt_h - 24.0) < 1e-6:
                seam_idx_list.append(i_d)
        seam_idx = np.asarray(seam_idx_list, dtype=int)
        dy_in = np.diff(yt_a, axis=1)
        dy_seam = yt_a[seam_idx + 1, 0] - yt_a[seam_idx, 23]
        comb_cnts = np.full(N_d, 23.0)
        for i_s in seam_idx:
            comb_cnts[i_s] += 1.0

        sch_all = {
            "Ridge_raw": pr0_a,
            "Ridge_med28d": prm_a,
            "LevelOnly_l0": p_l0,
            "HalfShape_l05": p_l05,
            "FullS2_l1": p_l1,
        }
        seam_err_map = {}
        comb_sum_map = {}
        e_rmp_map = {}
        for k_nm, p_arr in sch_all.items():
            e_in = np.abs(np.diff(p_arr, axis=1) - dy_in)
            e_sm = np.abs((p_arr[seam_idx + 1, 0] - p_arr[seam_idx, 23]) - dy_seam)
            e_rmp_map[k_nm] = e_in
            seam_err_map[k_nm] = e_sm
            ds_comb = e_in.sum(axis=1).copy()
            for k_s, i_s in enumerate(seam_idx):
                ds_comb[i_s] += e_sm[k_s]
            comb_sum_map[k_nm] = ds_comb

        if w_lbl == "2025_W3":
            sm_rec: dict[str, Any] = {
                "n_complete24_days": N_d,
                "n_within_day_transitions": int(N_d * 23),
                "n_valid_cross_day_seams": int(len(seam_idx)),
                "n_combined_transitions": int(comb_cnts.sum()),
                "levels": {
                    k_nm: {
                        "within23_mae_mw": round(float(e_rmp_map[k_nm].mean()), 2),
                        "seam_23_to_00_mae_mw": round(float(seam_err_map[k_nm].mean()), 2),
                        "combined_mae_mw": round(float(comb_sum_map[k_nm].sum() / comb_cnts.sum()), 2),
                    }
                    for k_nm in sch_all
                },
                "paired_diffs": {},
            }
            for c_nm, r_nm in (
                ("LevelOnly_l0", "Ridge_raw"),
                ("HalfShape_l05", "Ridge_raw"),
                ("FullS2_l1", "Ridge_raw"),
                ("HalfShape_l05", "FullS2_l1"),
            ):
                s_d = np.zeros(N_d)
                s_c = np.zeros(N_d)
                for k_s, i_s in enumerate(seam_idx):
                    s_d[i_s] = seam_err_map[c_nm][k_s] - seam_err_map[r_nm][k_s]
                    s_c[i_s] = 1.0
                sm_rec["paired_diffs"][f"{c_nm}_minus_{r_nm}"] = {
                    "seam_23_to_00": _mbb_strat_7_14_28(s_d, s_c),
                    "combined": _mbb_strat_7_14_28(comb_sum_map[c_nm] - comb_sum_map[r_nm], comb_cnts),
                }
            part8_summary["cross_day_seam_continuity_w3"][g_c] = sm_rec

        # Part 3.1: Ex-post stratified hourly load changes (Top-20% vs Remaining-80%)
        abs_dy = np.abs(dy_in)
        q80_r = float(np.quantile(abs_dy, 0.80))
        m20_r = abs_dy >= q80_r
        m80_r = ~m20_r
        n_top20_t = int(m20_r.sum())
        n_rest80_t = int(m80_r.sum())
        n_top20_d = int(m20_r.any(axis=1).sum())
        c20_d = m20_r.sum(axis=1).astype(float)
        c80_d = m80_r.sum(axis=1).astype(float)

        # Part 3.2: Ex-post realized max-ramp hour vs Ex-ante Ridge_raw max-ramp hour
        dy_raw = np.diff(pr0_a, axis=1)
        rows_i = np.arange(N_d)
        h_real = np.argmax(abs_dy, axis=1)
        h_pred = np.argmax(np.abs(dy_raw), axis=1)
        keep22 = [j for j in range(23) if j != 5]
        h_real22 = np.argmax(abs_dy[:, keep22], axis=1)
        h_pred22 = np.argmax(np.abs(dy_raw[:, keep22]), axis=1)

        for k_nm in ("Ridge_raw", "Ridge_med28d", "LevelOnly_l0", "HalfShape_l05", "FullS2_l1"):
            e_k = e_rmp_map[k_nm]
            ci20 = _mbb_strat_7_14_28(np.where(m20_r, e_k - e_rmp_map["Ridge_raw"], 0.0).sum(axis=1), c20_d)
            ci80 = _mbb_strat_7_14_28(np.where(m80_r, e_k - e_rmp_map["Ridge_raw"], 0.0).sum(axis=1), c80_d)
            ci_hr = _mbb_7_14_28(e_k[rows_i, h_real] - e_rmp_map["Ridge_raw"][rows_i, h_real])
            ci_hp = _mbb_7_14_28(e_k[rows_i, h_pred] - e_rmp_map["Ridge_raw"][rows_i, h_pred])
            ramp_strat_rows.append(
                {
                    "evidence_tier": tier_lbl,
                    "grid": g_c,
                    "window": w_lbl,
                    "n_complete24_days": N_d,
                    "q80_abs_change_mw": round(q80_r, 2),
                    "n_top20_transitions": n_top20_t,
                    "n_top20_days": n_top20_d,
                    "n_rest80_transitions": n_rest80_t,
                    "scheme": k_nm,
                    "all23_ramp_mae_mw": round(float(e_k.mean()), 2),
                    "top20_ramp_mae_mw": round(float(e_k[m20_r].mean()), 2),
                    "top20_diff_vs_raw_mw": ci20["mean"],
                    "top20_diff_ci95_7d_low": ci20["ci95_7d"][0],
                    "top20_diff_ci95_7d_high": ci20["ci95_7d"][1],
                    "top20_diff_ci95_28d_low": ci20["ci95_28d"][0],
                    "top20_diff_ci95_28d_high": ci20["ci95_28d"][1],
                    "rest80_ramp_mae_mw": round(float(e_k[m80_r].mean()), 2),
                    "rest80_diff_vs_raw_mw": ci80["mean"],
                    "rest80_diff_ci95_7d_low": ci80["ci95_7d"][0],
                    "rest80_diff_ci95_7d_high": ci80["ci95_7d"][1],
                    "rest80_diff_ci95_28d_low": ci80["ci95_28d"][0],
                    "rest80_diff_ci95_28d_high": ci80["ci95_28d"][1],
                    "ex_post_max_hour_mae_mw": round(float(e_k[rows_i, h_real].mean()), 2),
                    "ex_post_max_diff_vs_raw_mw": ci_hr["mean"],
                    "ex_post_max_ci95_7d_low": ci_hr["ci95_7d"][0],
                    "ex_post_max_ci95_7d_high": ci_hr["ci95_7d"][1],
                    "ex_ante_max_hour_mae_mw": round(float(e_k[rows_i, h_pred].mean()), 2),
                    "ex_ante_max_diff_vs_raw_mw": ci_hp["mean"],
                    "ex_ante_max_ci95_7d_low": ci_hp["ci95_7d"][0],
                    "ex_ante_max_ci95_7d_high": ci_hp["ci95_7d"][1],
                }
            )

        diff_hr_s2 = e_rmp_map["FullS2_l1"][rows_i, h_real] - e_rmp_map["Ridge_raw"][rows_i, h_real]
        diff_hp_s2 = e_rmp_map["FullS2_l1"][rows_i, h_pred] - e_rmp_map["Ridge_raw"][rows_i, h_pred]
        d22_hr_s2 = e_rmp_map["FullS2_l1"][:, keep22][rows_i, h_real22] - e_rmp_map["Ridge_raw"][:, keep22][rows_i, h_real22]
        d22_hp_s2 = e_rmp_map["FullS2_l1"][:, keep22][rows_i, h_pred22] - e_rmp_map["Ridge_raw"][:, keep22][rows_i, h_pred22]
        ord_rmp = np.argsort(abs_dy[rows_i, h_real])[::-1]
        keep_no5 = np.ones(N_d, dtype=bool)
        keep_no5[ord_rmp[:5]] = False
        part8_summary["max_ramp_ex_post_vs_ex_ante"][key_gw] = {
            "evidence_tier": tier_lbl,
            "n_complete24_days": N_d,
            "exact_hour_hit_rate_pct": round(100.0 * float(np.mean(h_pred == h_real)), 2),
            "pm1h_hit_rate_pct": round(100.0 * float(np.mean(np.abs(h_pred - h_real) <= 1)), 2),
            "timing_mae_hr": round(float(np.mean(np.abs(h_pred - h_real))), 2),
            "n_days_h_real_is_05_to_06": int(np.sum(h_real == 5)),
            "n_days_h_pred_is_05_to_06": int(np.sum(h_pred == 5)),
            "unpaired_max_ramp_magnitude_mae_raw_mw": round(float(np.abs(np.max(np.abs(dy_raw), axis=1) - np.max(abs_dy, axis=1)).mean()), 2),
            "unpaired_max_ramp_magnitude_mae_s2_mw": round(float(np.abs(np.max(np.abs(np.diff(p_l1, axis=1)), axis=1) - np.max(abs_dy, axis=1)).mean()), 2),
            "selection_bias_mean_abs_dy_raw_minus_abs_dy_at_h_real_mw": round(float(np.mean(np.abs(dy_raw[rows_i, h_real]) - abs_dy[rows_i, h_real])), 2),
            "selection_bias_mean_abs_dy_raw_minus_abs_dy_at_h_pred_mw": round(float(np.mean(np.abs(dy_raw[rows_i, h_pred]) - abs_dy[rows_i, h_pred])), 2),
            "s2_minus_raw_at_h_real_7_14_28d": _mbb_7_14_28(diff_hr_s2),
            "s2_minus_raw_at_h_pred_7_14_28d": _mbb_7_14_28(diff_hp_s2),
            "s2_minus_raw_at_h_real_excl_05_to_06_7_14_28d": _mbb_7_14_28(d22_hr_s2),
            "s2_minus_raw_at_h_pred_excl_05_to_06_7_14_28d": _mbb_7_14_28(d22_hp_s2),
            "drop_top5_realized_ramp_days_at_h_real_mw": round(float(diff_hr_s2[keep_no5].mean()), 2),
            "drop_top5_realized_ramp_days_at_h_pred_mw": round(float(diff_hp_s2[keep_no5].mean()), 2),
        }

        # Part 4: Separated linear shrinkage lambda in {0.0, 0.5, 1.0}
        lam_store: dict[float, dict[str, Any]] = {}
        raw_within23 = float(e_rmp_map["Ridge_raw"].mean())
        for lam_v, k_nm in ((0.0, "LevelOnly_l0"), (0.5, "HalfShape_l05"), (1.0, "FullS2_l1")):
            p_arr = sch_all[k_nm]
            err_l = p_arr - yt_a
            d_mae = np.abs(err_l).mean(axis=1)
            d_lvl = np.abs(err_l.mean(axis=1))
            d_shp = np.abs((p_arr - p_arr.mean(axis=1, keepdims=True)) - (yt_a - yt_a.mean(axis=1, keepdims=True))).mean(axis=1)
            d_pk = np.abs(p_arr.max(axis=1) - yt_a.max(axis=1))
            d_pkt = np.abs(np.argmax(p_arr, axis=1) - np.argmax(yt_a, axis=1)).astype(float)
            e_r23 = e_rmp_map[k_nm]
            d_rmp = e_r23.mean(axis=1)
            wrs_m = d_mae > d_mae_raw
            exc_u = np.maximum(0.0, d_mae - d_mae_raw)
            exc_c = float(exc_u[wrs_m].mean()) if wrs_m.any() else 0.0
            c24_chk, a24_w = compute_complete24_all_hour_worsening_mask(yt_a, p_arr, pr0_a)
            assert np.all(c24_chk)
            lam_store[lam_v] = {
                "mae": d_mae, "lvl": d_lvl, "shp": d_shp, "pk": d_pk, "pkt": d_pkt, "rmp": d_rmp,
                "e_r23": e_r23, "wrs": wrs_m.astype(float), "a24": a24_w.astype(float), "exc": exc_u,
                "h_real": e_r23[rows_i, h_real], "h_pred": e_r23[rows_i, h_pred],
            }
            sep_lam_rows.append(
                {
                    "evidence_tier": tier_lbl,
                    "grid": g_c,
                    "window": w_lbl,
                    "n_complete24_days": N_d,
                    "row_type": "scheme_level",
                    "lambda_val": lam_v,
                    "scheme_or_contrast": k_nm,
                    "max_abs_shape_sum_mw": round(max_abs_s_sum, 10),
                    "raw_ridge_within23_ramp_mae_mw": round(raw_within23, 2),
                    "overall_mae_mw": round(float(d_mae.mean()), 2),
                    "daily_level_mae_mw": round(float(d_lvl.mean()), 2),
                    "intraday_shape_mae_mw": round(float(d_shp.mean()), 2),
                    "daily_peak_mae_mw": round(float(d_pk.mean()), 2),
                    "peak_timing_mae_hr": round(float(d_pkt.mean()), 2),
                    "peak_timing_hit_pm1h_pct": round(100.0 * float(np.mean(d_pkt <= 1.0)), 2),
                    "within23_ramp_mae_mw": round(float(d_rmp.mean()), 2),
                    "seam_23_to_00_mae_mw": round(float(seam_err_map[k_nm].mean()), 2),
                    "top20_ramp_mae_mw": round(float(e_r23[m20_r].mean()), 2),
                    "ex_post_max_ramp_mae_mw": round(float(e_r23[rows_i, h_real].mean()), 2),
                    "ex_ante_max_ramp_mae_mw": round(float(e_r23[rows_i, h_pred].mean()), 2),
                    "worsened_days": int(wrs_m.sum()),
                    "worsened_pct": round(100.0 * float(wrs_m.mean()), 2),
                    "all24h_worsened_days": int(a24_w.sum()),
                    "all24h_worsened_pct": round(100.0 * float(a24_w.mean()), 2),
                    "cond_excess_mae_mw": round(exc_c, 2),
                    "uncond_excess_mae_mw": round(float(exc_u.mean()), 2),
                }
            )

        # Store 7/14/28d paired CIs for lambda=0.5 vs lambda=0.0 and lambda=0.5 vs lambda=1.0
        lam_ci_rec: dict[str, Any] = {}
        for c_l, r_l, c_tag in ((0.5, 0.0, "lambda05_minus_lambda00"), (0.5, 1.0, "lambda05_minus_lambda10")):
            lam_ci_rec[c_tag] = {
                k_m: _mbb_7_14_28(lam_store[c_l][k_m] - lam_store[r_l][k_m])
                for k_m in ("mae", "shp", "pk", "rmp", "exc", "h_real", "h_pred")
            }
            lam_ci_rec[c_tag]["top20_ramp"] = _mbb_strat_7_14_28(
                np.where(m20_r, lam_store[c_l]["e_r23"] - lam_store[r_l]["e_r23"], 0.0).sum(axis=1), c20_d
            )
            lam_ci_rec[c_tag]["worsened_pp"] = _mbb_7_14_28(100.0 * (lam_store[c_l]["wrs"] - lam_store[r_l]["wrs"]))
            lam_ci_rec[c_tag]["all24h_pp"] = _mbb_7_14_28(100.0 * (lam_store[c_l]["a24"] - lam_store[r_l]["a24"]))
        part8_summary["separated_shape_shrinkage_lambda_summary"][key_gw] = lam_ci_rec

    ramp_strat_df = pd.DataFrame(ramp_strat_rows)
    sep_lam_df = pd.DataFrame(sep_lam_rows)
    gfs_wx_df = pd.DataFrame(gfs_wx_rows)
    ramp_strat_df.to_csv(out_dir / "exp_post_ramp_stratification_and_max_hour.csv", index=False)
    sep_lam_df.to_csv(out_dir / "exp_post_separated_shape_shrinkage_lambda.csv", index=False)
    gfs_wx_df.to_csv(out_dir / "exp_post_gfs_weather_splice_input_diagnostic.csv", index=False)
    verifications["part8_separated_level_shape_and_ramp_audit"] = part8_summary

    # =========================================================================
    # PART 9: Deepening Audit — Directional Peak Risk, All-24h Frequency vs.
    #         Severity Redistribution, Excl-05->06 & Self-Predicted Max-Ramp,
    #         and 2022–2025 Cross-Year GFS Weather Input Audit (Exploratory Only)
    # =========================================================================
    TOL_MAE = 1e-6
    peak_dir_rows: list[dict[str, Any]] = []
    all24_trans_rows: list[dict[str, Any]] = []
    ramp_0506_self_rows: list[dict[str, Any]] = []
    gfs_xy_rows: list[dict[str, Any]] = []
    part9_summary: dict[str, Any] = {
        "evidence_tier": EVIDENCE_TIER,
        "float_equality_tolerance_mw": TOL_MAE,
        "directional_peak_contrasts": {},
        "all24h_transition_summaries": {},
        "excl_05_to_06_ramp_sensitivity": {},
        "self_predicted_max_ramp_contrasts": {},
        "cross_year_gfs_weather_2022_2025": {},
    }

    for g_c, w_lbl, tier_lbl, d_list, yt_a, pr0_a, prm_a, prs_a, _ in p8_datasets:
        N_d = len(d_list)
        key_gw = f"{g_c}_{w_lbl}"
        rows_i = np.arange(N_d)
        c_mat = prs_a - pr0_a
        L_mat = c_mat.mean(axis=1, keepdims=True)
        S_mat = c_mat - L_mat
        sch5 = {
            "Ridge_raw": pr0_a,
            "Ridge_med28d": prm_a,
            "LevelOnly_l0": pr0_a + L_mat,
            "HalfShape_l05": pr0_a + L_mat + 0.5 * S_mat,
            "FullS2_l1": prs_a,
        }

        # 9A: Directional Peak Risk (Daily peak U/O/Freq, Realized Peak Hour, P6 Top-20% load hours)
        y_pk = yt_a.max(axis=1)
        h_pk_true = np.argmax(yt_a, axis=1)
        q80_ld = float(np.quantile(yt_a.reshape(-1), 0.80))
        pk20_m = yt_a >= q80_ld
        n_pk20_h = int(pk20_m.sum())
        n_pk20_d = int(pk20_m.any(axis=1).sum())
        pk20_cnt_d = pk20_m.sum(axis=1).astype(float)

        pk_store: dict[str, dict[str, np.ndarray]] = {}
        for k_nm, p_arr in sch5.items():
            p_pk = p_arr.max(axis=1)
            u_d = np.maximum(y_pk - p_pk, 0.0)
            o_d = np.maximum(p_pk - y_pk, 0.0)
            mae_pk = np.abs(p_pk - y_pk)
            assert np.allclose(mae_pk, u_d + o_d, atol=1e-9)
            e_hpk = p_arr[rows_i, h_pk_true] - yt_a[rows_i, h_pk_true]
            u_hpk = np.maximum(-e_hpk, 0.0)
            o_hpk = np.maximum(e_hpk, 0.0)
            e_all = p_arr - yt_a
            u_p20 = np.where(pk20_m, np.maximum(-e_all, 0.0), 0.0)
            o_p20 = np.where(pk20_m, np.maximum(e_all, 0.0), 0.0)
            a_p20 = np.where(pk20_m, np.abs(e_all), 0.0)
            pk_store[k_nm] = {
                "p_pk": p_pk, "u_d": u_d, "o_d": o_d, "mae_pk": mae_pk,
                "u_hpk": u_hpk, "o_hpk": o_hpk,
                "u_p20_d": u_p20.sum(axis=1), "o_p20_d": o_p20.sum(axis=1), "a_p20_d": a_p20.sum(axis=1),
            }
            peak_dir_rows.append(
                {
                    "evidence_tier": tier_lbl,
                    "grid": g_c,
                    "window": w_lbl,
                    "n_complete24_days": N_d,
                    "top20_load_threshold_mw": round(q80_ld, 2),
                    "n_top20_hours": n_pk20_h,
                    "n_top20_days": n_pk20_d,
                    "scheme": k_nm,
                    "mean_pred_peak_mw": round(float(p_pk.mean()), 2),
                    "daily_peak_mae_mw": round(float(mae_pk.mean()), 2),
                    "peak_under_mean_mw": round(float(u_d.mean()), 2),
                    "peak_over_mean_mw": round(float(o_d.mean()), 2),
                    "peak_under_freq_pct": round(100.0 * float(np.mean(p_pk < y_pk)), 2),
                    "peak_over_freq_pct": round(100.0 * float(np.mean(p_pk > y_pk)), 2),
                    "real_peak_hour_under_mw": round(float(u_hpk.mean()), 2),
                    "real_peak_hour_over_mw": round(float(o_hpk.mean()), 2),
                    "top20_under_mean_mw": round(float(u_p20.sum() / n_pk20_h), 2),
                    "top20_over_mean_mw": round(float(o_p20.sum() / n_pk20_h), 2),
                    "top20_mae_mw": round(float(a_p20.sum() / n_pk20_h), 2),
                }
            )

        r05, r1, rraw = pk_store["HalfShape_l05"], pk_store["FullS2_l1"], pk_store["Ridge_raw"]
        s_at_l1_pk = S_mat[rows_i, np.argmax(prs_a, axis=1)]
        s_at_true_pk = S_mat[rows_i, h_pk_true]
        part9_summary["directional_peak_contrasts"][key_gw] = {
            "evidence_tier": tier_lbl,
            "l05_minus_l1_pred_peak_mw": _mbb_7_14_28(r05["p_pk"] - r1["p_pk"]),
            "l05_minus_l1_peak_under_mw": _mbb_7_14_28(r05["u_d"] - r1["u_d"]),
            "l05_minus_l1_peak_over_mw": _mbb_7_14_28(r05["o_d"] - r1["o_d"]),
            "l05_minus_l1_peak_mae_mw": _mbb_7_14_28(r05["mae_pk"] - r1["mae_pk"]),
            "l05_minus_l1_real_peak_hour_under_mw": _mbb_7_14_28(r05["u_hpk"] - r1["u_hpk"]),
            "l05_minus_l1_real_peak_hour_over_mw": _mbb_7_14_28(r05["o_hpk"] - r1["o_hpk"]),
            "l05_minus_l1_top20_under_mw": _mbb_strat_7_14_28(r05["u_p20_d"] - r1["u_p20_d"], pk20_cnt_d),
            "l05_minus_l1_top20_over_mw": _mbb_strat_7_14_28(r05["o_p20_d"] - r1["o_p20_d"], pk20_cnt_d),
            "l05_minus_l1_top20_mae_mw": _mbb_strat_7_14_28(r05["a_p20_d"] - r1["a_p20_d"], pk20_cnt_d),
            "mean_S_at_l1_peak_mw": round(float(s_at_l1_pk.mean()), 2),
            "pct_days_S_pos_at_l1_peak": round(100.0 * float(np.mean(s_at_l1_pk > 0.0)), 2),
            "mean_S_at_true_peak_mw": round(float(s_at_true_pk.mean()), 2),
            "pct_days_pred_peak_lower_in_l05": round(100.0 * float(np.mean(r05["p_pk"] < r1["p_pk"])), 2),
            "retention_of_s2_daily_peak_under_gain_pct": _mbb_ratio_7_14_28(rraw["u_d"] - r05["u_d"], rraw["u_d"] - r1["u_d"]),
            "retention_of_s2_real_peak_hour_under_gain_pct": _mbb_ratio_7_14_28(rraw["u_hpk"] - r05["u_hpk"], rraw["u_hpk"] - r1["u_hpk"]),
        }

        # 9B: All-24h worsening transitions & per-day redistribution audit (lambda in {0, 0.5, 1})
        ae_raw = np.abs(pr0_a - yt_a)
        mae_raw = ae_raw.mean(axis=1)
        a24_m: dict[str, np.ndarray] = {}
        ae_m: dict[str, np.ndarray] = {}
        mae_m: dict[str, np.ndarray] = {}
        for k_nm in ("LevelOnly_l0", "HalfShape_l05", "FullS2_l1"):
            p_arr = sch5[k_nm]
            _, m_a24 = compute_complete24_all_hour_worsening_mask(yt_a, p_arr, pr0_a)
            a24_m[k_nm] = m_a24
            ae_m[k_nm] = np.abs(p_arr - yt_a)
            mae_m[k_nm] = ae_m[k_nm].mean(axis=1)

        new_05 = a24_m["HalfShape_l05"] & (~a24_m["FullS2_l1"])
        persist_05 = a24_m["HalfShape_l05"] & a24_m["FullS2_l1"]
        exit_05 = (~a24_m["HalfShape_l05"]) & a24_m["FullS2_l1"]
        neither_05 = (~a24_m["HalfShape_l05"]) & (~a24_m["FullS2_l1"])
        inc_c = eq_c = dec_c = opp_c = 0
        for idx_n in np.where(new_05)[0]:
            d_mae = float(mae_m["HalfShape_l05"][idx_n] - mae_m["FullS2_l1"][idx_n])
            if d_mae > TOL_MAE:
                cls_s = "INCREASED"
                inc_c += 1
            elif d_mae < -TOL_MAE:
                cls_s = "DECREASED"
                dec_c += 1
            else:
                cls_s = "EQUAL_WITHIN_TOL"
                eq_c += 1
            l_req = float((yt_a[idx_n] - pr0_a[idx_n]).mean())
            l_app = float(L_mat[idx_n, 0])
            is_opp = bool(l_req * l_app < 0.0)
            opp_c += int(is_opp)
            e_l1 = sch5["FullS2_l1"][idx_n] - yt_a[idx_n]
            e_l05 = sch5["HalfShape_l05"][idx_n] - yt_a[idx_n]
            all24_trans_rows.append(
                {
                    "evidence_tier": tier_lbl,
                    "grid": g_c,
                    "window": w_lbl,
                    "local_date": d_list[int(idx_n)],
                    "worsened_hours_l1": int(np.sum(ae_m["FullS2_l1"][idx_n] > ae_raw[idx_n])),
                    "worsened_hours_l05": int(np.sum(ae_m["HalfShape_l05"][idx_n] > ae_raw[idx_n])),
                    "raw_mae_mw": round(float(mae_raw[idx_n]), 2),
                    "l1_mae_mw": round(float(mae_m["FullS2_l1"][idx_n]), 2),
                    "l05_mae_mw": round(float(mae_m["HalfShape_l05"][idx_n]), 2),
                    "l05_excess_vs_raw_mw": round(float(mae_m["HalfShape_l05"][idx_n] - mae_raw[idx_n]), 2),
                    "l05_minus_l1_mae_mw": round(d_mae, 6),
                    "mae_change_class": cls_s,
                    "applied_level_shift_mw": round(l_app, 2),
                    "required_level_shift_mw": round(l_req, 2),
                    "level_shift_opposite_direction": is_opp,
                    "all24_same_error_sign_l1": bool(np.all(e_l1 > 0.0) or np.all(e_l1 < 0.0)),
                    "all24_same_error_sign_l05": bool(np.all(e_l05 > 0.0) or np.all(e_l05 < 0.0)),
                }
            )
        part9_summary["all24h_transition_summaries"][key_gw] = {
            "evidence_tier": tier_lbl,
            "n_complete24_days": N_d,
            "counts": {
                "lambda0": int(a24_m["LevelOnly_l0"].sum()),
                "lambda05": int(a24_m["HalfShape_l05"].sum()),
                "lambda1": int(a24_m["FullS2_l1"].sum()),
            },
            "transition_l1_to_l05": {
                "persist": int(persist_05.sum()),
                "newly_all24h": int(new_05.sum()),
                "exit": int(exit_05.sum()),
                "neither": int(neither_05.sum()),
            },
            "newly_all24h_mae_vs_l1": {
                "increased": inc_c,
                "equal_within_tol": eq_c,
                "decreased": dec_c,
                "level_shift_opposite_dir": opp_c,
                "mean_l05_minus_l1_mae_mw": round(float((mae_m["HalfShape_l05"][new_05] - mae_m["FullS2_l1"][new_05]).mean()), 2) if new_05.any() else 0.0,
            },
        }

        # 9C: Excl 05->06 ramp sensitivity & 9D: Self-predicted max-ramp timing/magnitude across all 5 schemes
        dy_t = np.diff(yt_a, axis=1)
        k22 = [j for j in range(23) if j != 5]
        e_r_all = {k_nm: np.abs(np.diff(p_arr, axis=1) - dy_t) for k_nm, p_arr in sch5.items()}
        for ref_nm, ref_lbl in (("Ridge_raw", "l05_minus_raw"), ("FullS2_l1", "l05_minus_l1")):
            d23 = e_r_all["HalfShape_l05"].mean(axis=1) - e_r_all[ref_nm].mean(axis=1)
            d22 = e_r_all["HalfShape_l05"][:, k22].mean(axis=1) - e_r_all[ref_nm][:, k22].mean(axis=1)
            d56 = e_r_all["HalfShape_l05"][:, 5] - e_r_all[ref_nm][:, 5]
            sh56 = 100.0 * float(d56.sum() / (e_r_all["HalfShape_l05"] - e_r_all[ref_nm]).sum())
            part9_summary["excl_05_to_06_ramp_sensitivity"][f"{key_gw}_{ref_lbl}"] = {
                "all23_mw": _mbb_7_14_28(d23),
                "excl_05_to_06_22_mw": _mbb_7_14_28(d22),
                "h05_to_06_only_mw": round(float(d56.mean()), 2),
                "h05_to_06_share_of_net_gap_pct": round(sh56, 2),
            }

        h_real_pk = np.argmax(np.abs(dy_t), axis=1)
        mag_real_pk = np.max(np.abs(dy_t), axis=1)
        self_store: dict[str, dict[str, np.ndarray]] = {}
        for k_nm, p_arr in sch5.items():
            dp_k = np.diff(p_arr, axis=1)
            hp_k = np.argmax(np.abs(dp_k), axis=1)
            mp_k = np.max(np.abs(dp_k), axis=1)
            ex_k = (hp_k == h_real_pk).astype(float) * 100.0
            pm1_k = (np.abs(hp_k - h_real_pk) <= 1).astype(float) * 100.0
            te_k = np.abs(hp_k - h_real_pk).astype(float)
            me_k = np.abs(mp_k - mag_real_pk)
            self_store[k_nm] = {"exact": ex_k, "pm1": pm1_k, "t_err": te_k, "m_err": me_k}
            ramp_0506_self_rows.append(
                {
                    "evidence_tier": tier_lbl,
                    "grid": g_c,
                    "window": w_lbl,
                    "n_complete24_days": N_d,
                    "scheme": k_nm,
                    "all23_ramp_mae_mw": round(float(e_r_all[k_nm].mean()), 2),
                    "excl_05_to_06_22_ramp_mae_mw": round(float(e_r_all[k_nm][:, k22].mean()), 2),
                    "h05_to_06_ramp_mae_mw": round(float(e_r_all[k_nm][:, 5].mean()), 2),
                    "self_max_ramp_exact_hit_pct": round(float(ex_k.mean()), 2),
                    "self_max_ramp_pm1h_hit_pct": round(float(pm1_k.mean()), 2),
                    "self_max_ramp_timing_mae_hr": round(float(te_k.mean()), 2),
                    "self_max_ramp_mag_mae_mw": round(float(me_k.mean()), 2),
                }
            )
        part9_summary["self_predicted_max_ramp_contrasts"][key_gw] = {
            f"{ca}_minus_{rb}": {
                m_k: _mbb_7_14_28(self_store[ca][m_k] - self_store[rb][m_k])
                for m_k in ("exact", "pm1", "t_err", "m_err")
            }
            for ca, rb in (("HalfShape_l05", "Ridge_raw"), ("FullS2_l1", "Ridge_raw"), ("HalfShape_l05", "FullS2_l1"))
        }

    # 9E: 2022–2025 Cross-Year GFS Weather Splice Audit (same MM-DD across 2022–2025 + all valid complete days)
    for g_c in ("ERCO", "ISNE"):
        dfw = pd.read_csv(resolve_project_path(f"data/processed/{g_c.lower()}_hourly_2021_2025.csv"))
        dfw = dfw[dfw["local_year"].between(2022, 2025)].copy()
        valid_by_yr: dict[int, list[str]] = {}
        for yr in (2022, 2023, 2024, 2025):
            sub_y = dfw[dfw["local_year"] == yr]
            grp_y = sub_y.groupby("local_date").agg(
                n_r=("local_hour", "size"),
                n_uh=("local_hour", "nunique"),
                n_d1=("fcst_temp_d1_c", lambda s: int(s.notna().sum())),
                n_d2=("fcst_temp_d2_c", lambda s: int(s.notna().sum())),
                n_te=("temperature_c", lambda s: int(s.notna().sum())),
            )
            valid_by_yr[yr] = sorted(
                grp_y[(grp_y.n_r == 24) & (grp_y.n_uh == 24) & (grp_y.n_d1 == 24) & (grp_y.n_d2 == 24) & (grp_y.n_te == 24)].index.tolist()
            )
        common_mmdd = sorted(set.intersection(*[set(d[5:] for d in valid_by_yr[yr]) for yr in (2022, 2023, 2024, 2025)]))
        xy_g_list = []
        for scope_lbl, use_comm in (("all_valid_complete24_days", False), ("common_mm_dd_2022_2025", True)):
            for yr in (2022, 2023, 2024, 2025):
                d_yr = [d for d in valid_by_yr[yr] if (not use_comm or d[5:] in common_mmdd)]
                sub = dfw[dfw["local_date"].isin(d_yr)].sort_values(["local_date", "local_hour"])
                nd_y = len(d_yr)
                t_e = sub["temperature_c"].to_numpy(dtype=float).reshape(nd_y, 24)
                t1 = sub["fcst_temp_d1_c"].to_numpy(dtype=float).reshape(nd_y, 24)
                t2 = sub["fcst_temp_d2_c"].to_numpy(dtype=float).reshape(nd_y, 24)
                cur = np.where(np.arange(24)[None, :] <= 5, t1, t2)
                rec_xy = {
                    "evidence_tier": EVIDENCE_TIER,
                    "grid": g_c,
                    "date_scope": scope_lbl,
                    "year": int(yr),
                    "n_complete24_days": nd_y,
                    "dt_05_to_06_mae_vs_era5_c": round(float(np.abs((cur[:, 6] - cur[:, 5]) - (t_e[:, 6] - t_e[:, 5])).mean()), 3),
                    "dt_23h_mae_vs_era5_c": round(float(np.abs(np.diff(cur, axis=1) - np.diff(t_e, axis=1)).mean()), 3),
                    "d1_00_05_bias_vs_era5_c": round(float((t1[:, :6] - t_e[:, :6]).mean()), 3),
                    "d1_00_05_mae_vs_era5_c": round(float(np.abs(t1[:, :6] - t_e[:, :6]).mean()), 3),
                    "d2_00_05_bias_vs_era5_c": round(float((t2[:, :6] - t_e[:, :6]).mean()), 3),
                    "d2_00_05_mae_vs_era5_c": round(float(np.abs(t2[:, :6] - t_e[:, :6]).mean()), 3),
                    "d2_06_23_bias_vs_era5_c": round(float((t2[:, 6:] - t_e[:, 6:]).mean()), 3),
                    "d2_06_23_mae_vs_era5_c": round(float(np.abs(t2[:, 6:] - t_e[:, 6:]).mean()), 3),
                    "bias_h05_d1_vs_era5_c": round(float((t1[:, 5] - t_e[:, 5]).mean()), 3),
                    "bias_h06_d2_vs_era5_c": round(float((t2[:, 6] - t_e[:, 6]).mean()), 3),
                }
                gfs_xy_rows.append(rec_xy)
                if use_comm:
                    xy_g_list.append(rec_xy)
        part9_summary["cross_year_gfs_weather_2022_2025"][g_c] = xy_g_list

    peak_dir_df = pd.DataFrame(peak_dir_rows)
    all24_trans_df = pd.DataFrame(all24_trans_rows)
    ramp_0506_self_df = pd.DataFrame(ramp_0506_self_rows)
    gfs_xy_df = pd.DataFrame(gfs_xy_rows)
    peak_dir_df.to_csv(out_dir / "exp_post_directional_peak_audit.csv", index=False)
    all24_trans_df.to_csv(out_dir / "exp_post_all24h_worsening_transitions.csv", index=False)
    ramp_0506_self_df.to_csv(out_dir / "exp_post_ramp_0506_and_self_max_audit.csv", index=False)
    gfs_xy_df.to_csv(out_dir / "exp_post_gfs_cross_year_weather_splice_2022_2025.csv", index=False)
    verifications["part9_peak_direction_all24h_and_weather_crossyear"] = part9_summary

    fact_df = pd.DataFrame(factorial_rows)
    boot_df = pd.DataFrame(boot_rows)
    did_df = pd.DataFrame(did_rows)
    block_sens_df = pd.DataFrame(block_sens_rows)
    mech_df = pd.DataFrame(mech_rows)

    fact_df.to_csv(out_dir / "exp_mod3_groups_a_to_f_factorial.csv", index=False)
    boot_df.to_csv(out_dir / "exp_mod3_paired_cost_bootstrap.csv", index=False)
    did_df.to_csv(out_dir / "exp_mod3_interaction_did_tests.csv", index=False)
    block_sens_df.to_csv(out_dir / "exp_mod3_block_alignment_sensitivity.csv", index=False)
    mech_df.to_csv(out_dir / "exp_mod3_mechanism_diagnostics.csv", index=False)

    # Record verified headline tables directly from DataFrames so chat reports never transcribe by hand
    verifications["section_3_2_erco_w1_r2_groups_a_to_f_bootstrap"] = boot_df[
        (boot_df["grid"] == "ERCO")
        & (boot_df["window"] == "W1")
        & (boot_df["model_id"] == "Ridge_Compact")
        & (boot_df["asymmetry_ratio"] == 2.0)
    ].to_dict("records")
    verifications["section_3_2_erco_w3_r2_groups_a_to_f_bootstrap"] = boot_df[
        (boot_df["grid"] == "ERCO")
        & (boot_df["window"] == "W3")
        & (boot_df["model_id"] == "Ridge_Compact")
        & (boot_df["asymmetry_ratio"] == 2.0)
    ].to_dict("records")
    verifications["section_3_2_isne_w3_r2_groups_a_to_f_bootstrap"] = boot_df[
        (boot_df["grid"] == "ISNE")
        & (boot_df["window"] == "W3")
        & (boot_df["model_id"] == "Ridge_Compact")
        & (boot_df["asymmetry_ratio"] == 2.0)
    ].to_dict("records")
    verifications["section_3_2_interaction_did_r2_all_models"] = did_df[
        did_df["asymmetry_ratio"] == 2.0
    ].to_dict("records")
    verifications["section_3_2_block_alignment_sensitivity_ridge_r2"] = block_sens_df.to_dict("records")
    verifications["section_3_2_erco_w3_r2_ridge_mechanism_decomp"] = mech_df[
        (mech_df["grid"] == "ERCO") & (mech_df["model_id"] == "Ridge_Compact")
    ].to_dict("records")

    sanitized = _sanitize_for_strict_json(verifications)
    json_text = json.dumps(sanitized, indent=2, allow_nan=False)
    consistency_report = verify_post_unlock_result_consistency(
        boot_df=boot_df,
        did_df=did_df,
        window_df=window_df,
        json_text=json_text,
        matched_gap_df=matched_gap_df,
        failure_risk_df=failure_risk_df,
        hac_sens_df=hac_sens_df,
        avoid15_df=avoid15_df,
        p6_decomp_df=p6_decomp_df,
        eia930_w3_df=eia930_w3_df,
        cap5_df=cap5_df,
        mse_decomp_df=mse_decomp_df,
        ramp_strat_df=ramp_strat_df,
        sep_lam_df=sep_lam_df,
        gfs_wx_df=gfs_wx_df,
        peak_dir_df=peak_dir_df,
        all24_trans_df=all24_trans_df,
        gfs_xy_df=gfs_xy_df,
    )
    sanitized["automated_consistency_audit"] = consistency_report
    final_json_text = json.dumps(sanitized, indent=2, allow_nan=False)
    # Re-parse final text to guarantee strict RFC-8259 compliance
    verify_post_unlock_result_consistency(
        boot_df=boot_df,
        did_df=did_df,
        window_df=window_df,
        json_text=final_json_text,
        matched_gap_df=matched_gap_df,
        failure_risk_df=failure_risk_df,
        hac_sens_df=hac_sens_df,
        avoid15_df=avoid15_df,
        p6_decomp_df=p6_decomp_df,
        eia930_w3_df=eia930_w3_df,
        cap5_df=cap5_df,
        mse_decomp_df=mse_decomp_df,
        ramp_strat_df=ramp_strat_df,
        sep_lam_df=sep_lam_df,
        gfs_wx_df=gfs_wx_df,
        peak_dir_df=peak_dir_df,
        all24_trans_df=all24_trans_df,
        gfs_xy_df=gfs_xy_df,
    )
    (out_dir / "post_unlock_review_verifications.json").write_text(final_json_text, encoding="utf-8")
    print(f"[Post-Unlock Decision & Review Analysis] COMPLETE & CONSISTENCY-VERIFIED -> {out_dir}", flush=True)
    return sanitized


if __name__ == "__main__":
    run_post_unlock_decision_and_review_analysis()
