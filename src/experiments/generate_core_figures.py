"""Draw the three paper figures from saved results. No model fitting or writes to final_2025."""
from __future__ import annotations

import calendar
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.config import load_config, resolve_project_path
from src.evaluation.hourly_diagnostics import compute_daily_mae_series, pivot_hourly_frame_2d
from src.evaluation.statistical_tests import paired_block_bootstrap_ci


# Page and type dimensions in points at two-column width. Keep text selectable in the PDF.
W, L, R = 520, 13, 507
INK, SOFT, RULE, GUIDE = "#172832", "#455866", "#9AABB1", "#DAE1E4"
BLUE, RUST = "#006787", "#AE4B1D"
FONT = ["Arial", "DejaVu Sans"]
SERIF = ["Georgia", "DejaVu Serif"]
MODELS = {
    "Raw Ridge": ("Ridge_Compact", "none"),
    "Ridge + median": ("Ridge_Compact", "median_28d_complete"),
    "Ridge + S2": ("Ridge_Compact", "temp_weighted_28d_complete"),
    "SARIMAX": ("SARIMAX_DynamicReg", "none"),
    "HistGB": ("HistGB_Compact", "none"),
    "LSTM": ("LSTM_FullRefit_3SeedEns", "none"),
    "Similar day": ("SimilarDay_Expanding_K5", "none"),
}


def signed(x: float, precision: int = 1) -> str:
    q = Decimal("1") if precision == 0 else Decimal(f"1e-{precision}")
    val = Decimal(f"{float(x):.8f}").quantize(q, rounding=ROUND_HALF_UP)
    fmt = f"{val:+,.{precision}f}"
    return fmt.replace("-", "−")


def label(fig, x, y, text, size=8.2, color=INK, align="left", bold=False, family=FONT):
    height = fig.get_figheight() * 72
    return fig.text(
        x / W,
        1 - y / height,
        text,
        fontsize=size,
        color=color,
        fontfamily=family,
        fontweight="bold" if bold else "normal",
        ha=align,
        va="center",
    )


def rule(fig, y, x0=L, x1=R, color=RULE, width=0.5):
    yy = 1 - y / (72 * fig.get_figheight())
    fig.add_artist(
        Line2D(
            [x0 / W, x1 / W],
            [yy, yy],
            transform=fig.transFigure,
            lw=width,
            c=color,
            solid_capstyle="butt",
        )
    )


def page(num: int, title: str, context: str, height: int):
    fig = plt.figure(figsize=(W / 72, height / 72), facecolor="white")
    label(fig, L, 17, f"Fig. {num}", 12, BLUE, bold=True, family=SERIF)
    label(fig, 58, 17, title, 11.8, bold=True, family=SERIF)
    label(fig, R, 18, context, 7.9, SOFT, "right")
    rule(fig, 31, color=INK, width=0.75)
    return fig


def panel(fig, x, y, letter: str, title: str):
    label(fig, x, y, letter, 10, BLUE, bold=True)
    label(fig, x + 14, y, title, 9.4, bold=True)


def notes(fig, y, lines: list[str]):
    rule(fig, y)
    for i, line in enumerate(lines):
        label(fig, L, y + 11.5 + 10.3 * i, line, 7.6, SOFT)


def strip(fig, x0, x1, top, bottom, limits, ticks, zero=True):
    """A horizontal data scale aligned with table rows in page coordinates."""
    height = 72 * fig.get_figheight()
    ax = fig.add_axes([x0 / W, 1 - bottom / height, (x1 - x0) / W, (bottom - top) / height])
    ax.set(xlim=limits, ylim=(bottom, top), yticks=[])
    ax.set_xticks(ticks, [f"{v:,}".replace("-", "−") for v in ticks])
    ax.tick_params(axis="x", length=0, pad=3, labelsize=7.5, colors=SOFT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=0.45, color=GUIDE)
    if zero:
        ax.axvline(0, lw=0.85, color=SOFT, zorder=1)
    return ax


def interval(ax, y, est, low, high, color=BLUE, marker="o", filled=None):
    if not (np.isfinite([est, low, high]).all() and ax.get_xlim()[0] <= low <= est <= high <= ax.get_xlim()[1]):
        raise ValueError(f"Check plot limits or interval at {y}: {(low, est, high)}")
    use_fill = (marker == "o") if filled is None else bool(filled)
    ax.errorbar(
        est,
        y,
        xerr=[[est - low], [high - est]],
        fmt=marker,
        color=color,
        ms=4.5,
        mec=color,
        mfc=color if use_fill else "white",
        mew=1.0,
        elinewidth=1.05,
        capsize=2.2,
        zorder=4,
    )


def _period_gap_intervals(final: Path) -> dict[str, tuple[int, float, float, float]]:
    """Compute exploratory 7-day block-bootstrap 95% CIs for ERCO Ridge+S2 minus raw SARIMAX."""
    cfg = load_config()
    stats = cfg["statistics"]
    boot = dict(block_size=stats["bootstrap_block_days"], n_boot=stats["bootstrap_n_resamples"], seed=42)
    hr_dir = final / "hourly_predictions"
    f_s2 = pd.read_csv(hr_dir / "erco__ridge_compact__temp_weighted_28d_complete.csv")
    f_sx = pd.read_csv(hr_dir / "erco__sarimax_dynamicreg__none.csv")
    out: dict[str, tuple[int, float, float, float]] = {}
    for key, d0, d1 in [
        ("W2", "2025-01-01", "2025-01-29"),
        ("W3", "2025-01-30", "2025-12-31"),
        ("W1", "2025-01-01", "2025-12-31"),
    ]:
        s2_w = f_s2[f_s2.local_date.between(d0, d1) & f_s2.y_true_mw.notna()].sort_values(["local_date", "local_hour"])
        sx_w = f_sx[f_sx.local_date.between(d0, d1) & f_sx.y_true_mw.notna()].sort_values(["local_date", "local_hour"])
        dates = s2_w.local_date.unique().tolist()
        (y, p_s2), (_, p_sx) = pivot_hourly_frame_2d(s2_w, dates), pivot_hourly_frame_2d(sx_w, dates)
        a, b = compute_daily_mae_series(y, p_s2), compute_daily_mae_series(y, p_sx)
        ci = paired_block_bootstrap_ci(a, b, **boot)
        out[key] = (len(dates), float(np.mean(a - b)), float(ci["ci_low"]), float(ci["ci_high"]))
    return out


def accuracy(final: Path):
    tests = pd.read_csv(final / "station4_primary_p1_p8_holm.csv").set_index("id", verify_integrity=True)
    mm = pd.read_csv(final / "station4_model_metrics.csv")
    tx = mm[mm.grid == "ERCO"].set_index(["window", "model_id", "correction_rule"], verify_integrity=True)
    w4 = pd.read_csv(final / "station4_w4_regime_x_load_tails.csv")
    w4_p6 = w4[
        (w4.grid == "ERCO")
        & (w4.window == "W3")
        & (w4.model_id == "Ridge_Compact")
        & (w4.event_regime == "Full_Sample")
        & (w4.expost_load_tail == "ExPost_Top20_Peak")
    ].set_index("correction_rule", verify_integrity=True)
    mg = pd.read_csv(final.parent / "post_unlock_decision_value" / "exp_post_matched_ridge_sarimax_gaps.csv")
    mg_tx = mg[mg.grid == "ERCO"].set_index(["window", "correction_rule"], verify_integrity=True)

    def value(window, model, field="overall_mae_mw"):
        return tx.at[(window, *MODELS[model]), field]

    fig = page(1, "Forecasting specifications and rolling error correction", "US day-ahead grids, 2025", 456)
    panel(fig, L, 46, "A", "Prespecified confirmatory tests on daily MAE")
    label(fig, R, 46, "Negative values favor the first method  (● Texas   □ New England)", 7.7, SOFT, "right")
    for x, name, aln in [
        (L, "Test", "left"),
        (35, "Region", "left"),
        (109, "Days", "right"),
        (119, "Comparison", "left"),
        (298, "Daily MAE difference (MW)", "center"),
        (463, "Estimate [95% CI]", "right"),
        (R, "Holm p", "right"),
    ]:
        label(fig, x, 63, name, 7.5, SOFT, aln, True)
    rule(fig, 70, color=GUIDE)
    ax = strip(fig, 236, 360, 90, 211, (-1050, 750), [-1000, -500, 0, 500])
    for y, phase in [(81, "Full evaluation year (W1)"), (157, "Steady-state period, 30 Jan – 31 Dec (W3)")]:
        label(fig, L, y, phase, 8.0, bold=True)
    for y, key, name in [
        (97, "P1", "LSTM vs raw Ridge"),
        (112, "P2", "Similar day vs raw Ridge"),
        (127, "P3", "SARIMAX vs raw Ridge"),
        (142, "P4", "LSTM vs raw Ridge"),
        (173, "P5", "Ridge + median vs raw Ridge"),
        (188, "P7", "Ridge + S2 vs Ridge + median"),
        (203, "P8", "Ridge + median vs raw Ridge"),
    ]:
        r = tests.loc[key]
        texas = r.grid == "ERCO"
        est, lo, hi = r.delta_cand_minus_ref_mw, r.ci95_low_mw, r.ci95_high_mw
        label(fig, L, y, key, 7.8, SOFT, bold=True)
        label(fig, 35, y, "Texas" if texas else "New England", 8.0)
        label(fig, 109, y, f"{int(r.n_eval_units)}", 7.9, SOFT, align="right")
        label(fig, 119, y, name, 8.0)
        interval(ax, y, est, lo, hi, BLUE if texas else RUST, "o" if texas else "s")
        label(fig, 463, y, f"{signed(est, 1)}  [{signed(lo, 1)}, {signed(hi, 1)}]", 7.9, align="right")
        p = r.p_holm_exact
        label(fig, R, y, "<0.001" if p < 0.001 else f"{p:.4f}", 7.9, align="right")

    rule(fig, 229)
    panel(fig, L, 243, "B", "Descriptive Texas scheme errors")
    panel(fig, 272, 243, "C", "Exploratory matched gap (Texas W3)")
    n_hrs = {int(value("W3", m, "n_valid_hours")) for m in MODELS}
    if len(n_hrs) != 1:
        raise ValueError("Model sample sizes differ")
    w3_days = int(mg_tx.at[("W3", "none"), "n_valid_days"])
    label(fig, L, 256, f"30 Jan – 31 Dec ({w3_days}d, {n_hrs.pop():,} h)  ·  MAE (MW)", 7.7, SOFT)
    label(fig, 272, 256, "Ridge minus SARIMAX under same rule  ·  [95% CI] (MW)", 7.6, SOFT)

    ax_b = strip(fig, 96, 217, 265, 362, (1630, 3730), [1800, 2400, 3000, 3600], zero=False)
    for k, name in enumerate(sorted(MODELS, key=lambda m: value("W3", m))):
        y, val = 272 + k * 13.5, value("W3", name)
        is_ridge = "Ridge" in name
        label(fig, L, y, name, 8.0)
        ax_b.plot([1630, val], [y, y], ls=":", lw=0.55, color=GUIDE, zorder=1)
        ax_b.plot(
            val,
            y,
            marker="o" if is_ridge else "s",
            ms=4.5,
            mec=BLUE if is_ridge else INK,
            mfc=BLUE if is_ridge else "white",
            mew=1.0,
            zorder=4,
        )
        label(fig, 255, y, f"{val:,.1f}", 7.9, align="right")

    ax_c = strip(fig, 355, 444, 265, 362, (-160, 920), [0, 400, 800], zero=True)
    matched_rows = [
        (281, "none", "Both uncorrected"),
        (313, "median_28d_complete", "Both + median"),
        (345, "temp_weighted_28d_complete", "Both + S2"),
    ]
    for y, r_key, r_label in matched_rows:
        m_row = mg_tx.loc[("W3", r_key)]
        est = float(m_row["signed_gap_ridge_minus_sarimax_mw"])
        lo = float(m_row["ci95_gap_7d_low_mw"])
        hi = float(m_row["ci95_gap_7d_high_mw"])
        abs_g = float(m_row["mean_abs_daily_gap_mw"])
        spans_zero = (lo <= 0.0 <= hi)
        label(fig, 272, y - 3.5, r_label, 7.9)
        label(fig, 272, y + 5.5, f"mean |Δ| {abs_g:,.1f} MW", 7.1, SOFT)
        interval(ax_c, y, est, lo, hi, BLUE, marker="o", filled=(not spans_zero))
        label(fig, R, y - 3.8, signed(est, 1), 8.0, align="right", bold=(not spans_zero))
        label(fig, R, y + 5.5, f"[{signed(lo, 1)}, {signed(hi, 1)}]", 7.1, SOFT, align="right")

    peak = tests.loc["P6"]
    p6_hours = int(w4_p6.at["median_28d_complete", "n_hours"])
    p6_peak_days = int(w4_p6.at["median_28d_complete", "n_days"])
    if p6_hours != int(peak.n_eval_units) or p6_hours != int(w4_p6.at["none", "n_hours"]) or p6_peak_days != int(w4_p6.at["none", "n_days"]):
        raise ValueError("P6 peak-hour or peak-day count mismatch between primary table and W4 tail table")
    w2_s2_gap = float(mg_tx.at[("W2", "temp_weighted_28d_complete"), "signed_gap_ridge_minus_sarimax_mw"])
    did_s2 = float(mg_tx.at[("W3", "temp_weighted_28d_complete"), "ridge_extra_gain_vs_sarimax_did_mw"])
    abs_s2_w3 = float(mg_tx.at[("W3", "temp_weighted_28d_complete"), "mean_abs_daily_gap_mw"])
    notes(fig, 381, [
        "A reports prespecified two-sided tests comparing concrete forecasting specifications (7-day block-bootstrap 95% CIs; Holm p across P1–P8).",
        f"B is descriptive (● Ridge; □ other schemes). C is exploratory: under matched S2, Ridge gains {signed(did_s2, 1)} MW extra vs SARIMAX,",
        f"    yet mean |daily gap| stays {abs_s2_w3:,.1f} MW (not equivalent) and descriptive 1–29 Jan (29d) matched S2 gap is {signed(w2_s2_gap, 1)} MW.",
        f"P6 (confirmatory, Texas W3: {p6_hours:,} top-20% load hours occurring on {p6_peak_days} of {w3_days} valid evaluation days):",
        f"    mean shortfall, Ridge + median vs raw Ridge {signed(peak.delta_cand_minus_ref_mw, 1)} MW [{signed(peak.ci95_low_mw, 1)}, {signed(peak.ci95_high_mw, 1)}], Holm p = {peak.p_holm_exact:.4f}.",
    ])
    return fig


def sensitivity(post: Path):
    final = post.parent / "final_2025"
    temp = pd.read_csv(post / "exp_post_s2_daily_temp_breakdown.csv").set_index("daily_mean_gfs_temp_bin")
    lomo = pd.read_csv(post / "exp_post_lomo_sensitivity.csv").sort_values("omitted_month")
    mm = pd.read_csv(final / "station4_model_metrics.csv")
    tx_w3 = mm[(mm.grid == "ERCO") & (mm.window == "W3")].set_index(["model_id", "correction_rule"], verify_integrity=True)
    w4 = pd.read_csv(final / "station4_w4_regime_x_load_tails.csv")
    w4_tx = w4[
        (w4.grid == "ERCO")
        & (w4.window == "W3")
        & (w4.model_id == "Ridge_Compact")
        & (w4.event_regime == "Full_Sample")
    ].set_index(["correction_rule", "expost_load_tail"], verify_integrity=True)
    expl = pd.read_csv(final / "station4_exploratory_comparisons.csv")
    expl_s2_tail = expl[
        (expl.grid == "ERCO")
        & (expl.window == "W3")
        & (expl.comparison == "Ridge_Compact(temp_weighted_28d_complete) vs Ridge_Compact(median_28d_complete)")
    ].set_index("metric", verify_integrity=True)

    # Cross-check W4 tail counts and metrics against raw W3 hourly predictions and model_metrics table
    hr_w3 = pd.read_csv(final / "hourly_predictions" / "erco__ridge_compact__median_28d_complete.csv")
    hr_w3 = hr_w3[hr_w3.local_date.between("2025-01-30", "2025-12-31") & hr_w3.y_true_mw.notna()]
    y_valid = hr_w3.y_true_mw.to_numpy(dtype=float)
    if int(w4_tx.at[("median_28d_complete", "All_Hours"), "n_hours"]) != len(y_valid):
        raise ValueError("W4 All_Hours count does not match valid W3 hourly observations")

    fr = pd.read_csv(post / "exp_post_correction_failure_risk.csv")
    fr_tx = fr[(fr.grid == "ERCO") & (fr.window == "W3")].set_index("rule_or_contrast", verify_integrity=True)

    fig = page(2, "Applicability, sensitivity and failure risks of S2 weighting", "Texas & New England, 2025", 432)
    panel(fig, L, 46, "A", "Exploratory S2 vs median gain by daily forecast temperature")
    label(fig, R, 46, "Texas, 30 Jan – 31 Dec (332 days)", 7.8, SOFT, "right")
    for x, name, aln in [
        (L, "Daily mean forecast", "left"),
        (120, "Days", "right"),
        (274, "Daily MAE difference, S2 minus median (MW)", "center"),
        (456, "MW", "right"),
        (R, "Net share", "right"),
    ]:
        label(fig, x, 63, name, 7.5, SOFT, aln, True)
    rule(fig, 70, color=GUIDE)
    ax1 = strip(fig, 145, 415, 76, 152, (-255, 55), [-250, -200, -150, -100, -50, 0, 50])
    groups = ["<18C", "18-25C", "25-32C", ">=32C"]
    bands = ["Below 18 °C", "18 to <25 °C", "25 to <32 °C", "32 °C or higher"]
    for k, (key, band) in enumerate(zip(groups, bands)):
        row = temp.loc[key]
        y = 85 + 19 * k
        diff = -float(row.mean_s2_gain_over_med28d_mw)
        share_pct = float(row.share_of_cum_net_gain_pct)
        label(fig, L, y, band, 8.0)
        label(fig, 120, y, f"{int(row.n_valid_days)}", 7.9, SOFT, align="right")
        if diff < 0:
            ax1.barh(y, diff, height=8.8, color=BLUE, edgecolor=BLUE, lw=0.8)
        else:
            ax1.barh(y, diff, height=8.8, color="white", edgecolor=RUST, lw=1.05, hatch="////")
        label(fig, 456, y, signed(diff, 1), 8.0, align="right")
        label(fig, R, y, f"{share_pct:.1f}%".replace("-", "−"), 7.9, SOFT, align="right")

    rule(fig, 166)
    panel(fig, L, 180, "B", "Exploratory model ranking after leaving one month out of scoring")
    label(fig, R, 180, "Texas, 30 Jan – 31 Dec", 7.8, SOFT, "right")
    label(fig, L, 194, "Hourly MAE difference, Ridge + S2 minus uncorrected SARIMAX (MW)  [asymmetric reference, not matched S2]", 7.7, SOFT)
    x = lomo.omitted_month.to_numpy()
    gap = lomo.erco_w3_ridge_s2_minus_sarimax_none_mw.to_numpy()
    if not np.array_equal(x, np.arange(1, 13)):
        raise ValueError("Expected one observation per omitted month")
    full_gap = float(
        tx_w3.at[("Ridge_Compact", "temp_weighted_28d_complete"), "overall_mae_mw"]
        - tx_w3.at[("SARIMAX_DynamicReg", "none"), "overall_mae_mw"]
    )
    ax2 = fig.add_axes([42 / W, (432 - 268) / 432, 355 / W, (268 - 206) / 432])
    ax2.set(xlim=(0.45, 12.55), ylim=(-85, 110))
    ax2.set_xticks(x, [calendar.month_abbr[i] for i in x])
    ax2.set_yticks([-60, 0, 60], ["−60", "0", "+60"])
    ax2.tick_params(axis="both", length=0, pad=3, labelsize=7.8, colors=SOFT)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.grid(axis="y", color=GUIDE, lw=0.45)
    ax2.axhline(0, color=SOFT, lw=0.85, zorder=1)
    ax2.axhline(full_gap, color=SOFT, lw=0.75, ls="--", zorder=1)
    neg = gap < 0
    ax2.plot(x[neg], gap[neg], linestyle="none", marker="D", ms=4.7, mec=BLUE, mfc=BLUE, mew=1.0, zorder=4)
    ax2.plot(x[~neg], gap[~neg], linestyle="none", marker="o", ms=4.8, mec=RUST, mfc="white", mew=1.15, zorder=4)
    for i in [int(gap.argmin()), int(gap.argmax())]:
        ax2.annotate(
            signed(gap[i], 1),
            (x[i], gap[i]),
            xytext=(6, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color=INK,
            fontsize=7.7,
        )
    label(fig, 405, 219, "○ Lower for raw SARIMAX", 7.8, RUST, bold=True)
    label(fig, 405, 234, f"- - Full W3 ({signed(full_gap, 1)} MW)", 7.6, SOFT)
    label(fig, 405, 254, "◆ Lower for Ridge + S2", 7.9, BLUE, bold=True)

    rule(fig, 283)
    panel(fig, L, 297, "C", "Exploratory ex-post peak-load tail boundary (Texas, 30 Jan – 31 Dec)")
    for x_c, col_c, aln in [
        (L, "Observed load slice", "left"),
        (153, "Hours (days)", "right"),
        (237, "Ridge + median MAE", "right"),
        (320, "Ridge + S2 MAE", "right"),
        (408, "S2 minus median", "right"),
        (R, "Shortfall Δ", "right"),
    ]:
        label(fig, x_c, 312, col_c, 7.5, SOFT, aln, True)
    rule(fig, 319, color=GUIDE)
    med_mm = tx_w3.loc[("Ridge_Compact", "median_28d_complete")]
    s2_mm = tx_w3.loc[("Ridge_Compact", "temp_weighted_28d_complete")]
    tail_specs = [
        ("Top 20% observed load", "ExPost_Top20_Peak", 0.80, "peak20_mae_mw", "peak20_under_mean_mw"),
        ("Top 5% observed load", "ExPost_Top5_Peak", 0.95, "peak5_mae_mw", "peak5_under_mean_mw"),
        ("Top 1% observed load", "ExPost_Top1_Peak", 0.99, "peak1_mae_mw", "peak1_under_mean_mw"),
    ]
    for idx, (slice_lbl, tail_key, q_val, mae_col, uf_col) in enumerate(tail_specs):
        y = 329 + 14 * idx
        w4_med = w4_tx.loc[("median_28d_complete", tail_key)]
        w4_s2 = w4_tx.loc[("temp_weighted_28d_complete", tail_key)]
        n_h = int(w4_med["n_hours"])
        n_d = int(w4_med["n_days"])
        thr = float(np.quantile(y_valid, q_val))
        mask_q = hr_w3.y_true_mw.to_numpy(dtype=float) >= thr
        raw_h = int(np.sum(mask_q))
        raw_d = int(hr_w3.loc[mask_q, "local_date"].nunique())
        if (n_h, n_d) != (int(w4_s2["n_hours"]), int(w4_s2["n_days"])) or (n_h, n_d) != (raw_h, raw_d):
            raise ValueError(f"Tail sample-size mismatch for {tail_key}: W4={(n_h, n_d)} vs raw={(raw_h, raw_d)}")
        m_mae, s_mae = float(w4_med["mae_mw"]), float(w4_s2["mae_mw"])
        m_uf, s_uf = float(w4_med["under_mean_mw"]), float(w4_s2["under_mean_mw"])
        if not (
            np.isclose(m_mae, float(med_mm[mae_col]), atol=1e-2)
            and np.isclose(s_mae, float(s2_mm[mae_col]), atol=1e-2)
            and np.isclose(m_uf, float(med_mm[uf_col]), atol=1e-2)
            and np.isclose(s_uf, float(s2_mm[uf_col]), atol=1e-2)
        ):
            raise ValueError(f"W4 vs model_metrics mismatch on {tail_key}")
        uf_diff = s_uf - m_uf
        if not np.isclose(uf_diff, float(expl_s2_tail.at[uf_col, "delta_mw"]), atol=0.015):
            raise ValueError(f"W4 shortfall delta mismatch vs exploratory table on {uf_col}")
        label(fig, L, y, slice_lbl, 7.9)
        label(fig, 153, y, f"{n_h:,} ({n_d}d)", 7.8, SOFT, align="right")
        label(fig, 237, y, f"{m_mae:,.1f} MW", 7.9, align="right")
        label(fig, 320, y, f"{s_mae:,.1f} MW", 7.9, align="right")
        label(fig, 408, y, f"{signed(s_mae - m_mae, 1)} MW", 7.9, align="right", bold=(idx == 2))
        label(fig, R, y, f"{signed(uf_diff, 1)} MW", 7.9, SOFT if idx < 2 else RUST, align="right")

    cool = temp.loc[groups[:2]]
    share = cool.cum_net_gain_mw_days.sum() / temp.cum_net_gain_mw_days.sum()
    isne_aug = float(lomo.loc[lomo.omitted_month == 8, "isne_w3_med28d_gain_vs_none_mw"].iloc[0])
    top1_ci = expl_s2_tail.loc["peak1_under_mean_mw"]
    top1_h = int(w4_tx.at[("median_28d_complete", "ExPost_Top1_Peak"), "n_hours"])
    top1_d = int(w4_tx.at[("median_28d_complete", "ExPost_Top1_Peak"), "n_days"])
    w_med_d = int(fr_tx.at["median_28d_complete", "worsened_days"])
    w_s2_d = int(fr_tx.at["temp_weighted_28d_complete", "worsened_days"])
    a24_med = int(fr_tx.at["median_28d_complete", "all24h_worsened_days"])
    a24_s2 = int(fr_tx.at["temp_weighted_28d_complete", "all24h_worsened_days"])
    c24_tx = int(fr_tx.at["median_28d_complete", "n_complete24_days"])
    notes(fig, 368, [
        f"A  Days with forecast mean <25 °C ({int(cool.n_valid_days.sum())}d) contribute {share:.1%} of net gain; ≥32 °C (hatched) has only {int(temp.loc['>=32C', 'n_valid_days'])} days.",
        f"B  Compares Ridge + S2 vs uncorrected SARIMAX (omitting Jan drops 30–31 Jan); in ISNE W3, omitting Aug flips median from −11.6 to {signed(-isne_aug, 1)} MW.",
        f"C  Ex-post load slices (top-5% cutoff 75,900 MW includes a tie: 400 h). In top 1% ({top1_h} h / {top1_d}d), no clear extra protection",
        f"    was observed (shortfall Δ {signed(float(top1_ci.delta_mw), 1)} MW, exploratory 95% CI [{signed(float(top1_ci.ci95_low_mw), 1)}, {signed(float(top1_ci.ci95_high_mw), 1)}]).",
        f"Exploratory failure risk (Texas W3 vs raw Ridge): daily MAE worsened on {w_med_d}/332d (median) vs {w_s2_d}/332d (S2); all-24h ({c24_tx} complete d) fell {a24_med}→{a24_s2}d.",
    ])
    return fig


def costs(post: Path):
    data = pd.read_csv(post / "exp_mod3_paired_cost_bootstrap.csv")
    rows = data[(data.model_id == "Ridge_Compact") & (data.window == "W3")].copy()
    rows["pair"] = rows.contrast.str.split().str[0]
    rows = rows.set_index(["grid", "asymmetry_ratio", "pair"], verify_integrity=True)
    did = pd.read_csv(post / "exp_mod3_interaction_did_tests.csv")
    did_med = did[
        (did.grid == "ERCO")
        & (did.window == "W3")
        & (did.model_id == "Ridge_Compact")
        & (did.asymmetry_ratio == 2.0)
        & (did.interaction_id.str.startswith("DID_median28d_x_NV"))
    ].iloc[0]

    fig = page(3, "Simulated decision costs and calibration overlap", "2025 stylized scenarios", 408)
    panel(fig, L, 46, "A", "Exploratory cost change from median correction vs raw Ridge")
    label(fig, R, 46, "30 Jan – 31 Dec  (● Texas 332d   □ New England 334d)", 7.7, SOFT, "right")

    def plot_area(header, bottom, col1, col2):
        for x, title in [(L, col1), (105, col2)]:
            label(fig, x, header, title, 7.5, SOFT, bold=True)
        label(fig, 282, header, "Change in simulated cost (%)", 7.6, SOFT, "center", True)
        label(fig, R, header, "Change [95% CI] (%)", 7.6, SOFT, "right", True)
        rule(fig, header + 7, color=GUIDE)
        return strip(fig, 184, 382, header + 11, bottom, (-52, 22), np.arange(-50, 21, 10))

    def point(ax, y, key, text, color, shape, filled):
        row = rows.loc[key]
        v, lo, hi = row.rel_total_cost_change_pct, row.ci95_rel_pct_low, row.ci95_rel_pct_high
        label(fig, 105, y, text, 8.0)
        interval(ax, y, v, lo, hi, color, shape, filled=filled)
        label(fig, R, y, f"{signed(v, 2)}   [{signed(lo, 2)}, {signed(hi, 2)}]", 8.0, align="right")

    ax = plot_area(63, 197, "Penalty ratio", "Region")
    for k, r in enumerate([1, 1.5, 2, 3]):
        y = 87 + k * 31
        label(fig, L, y, f"{r:g} to 1", 8.4, bold=True)
        point(ax, y - 6.7, ("ERCO", r, "B_vs_A"), "Texas", BLUE, "o", True)
        point(ax, y + 6.7, ("ISNE", r, "B_vs_A"), "New England", RUST, "s", False)

    rule(fig, 213)
    panel(fig, L, 227, "B", "Exploratory Texas cost changes at 2 to 1 penalty")
    label(fig, R, 227, "332d (7,968 h)  ·  ● Median   ◇ Weighted (S2)   □ Cal. only", 7.5, SOFT, "right")
    ax_b = plot_area(244, 344, "Reference stage", "Method compared")

    label(fig, L, 275, "Vs raw Ridge", 8.1, bold=True)
    label(fig, L, 284, "(uncalibrated)", 7.3, SOFT)
    point(ax_b, 264, ("ERCO", 2, "B_vs_A"), "Ridge + median", BLUE, "o", True)
    point(ax_b, 279, ("ERCO", 2, "C_vs_A"), "Ridge + S2", BLUE, "D", False)
    point(ax_b, 294, ("ERCO", 2, "D_vs_A"), "2024 quantile cal. only", INK, "s", False)
    rule(fig, 306, x0=L, x1=176, color=GUIDE, width=0.45)

    label(fig, L, 320, "Vs cal. Ridge", 8.1, bold=True)
    label(fig, L, 329, "(after 2024 cal.)", 7.3, SOFT)
    point(ax_b, 318, ("ERCO", 2, "E_vs_D"), "Cal. Ridge + median", BLUE, "o", True)
    point(ax_b, 333, ("ERCO", 2, "F_vs_D"), "Cal. Ridge + S2", BLUE, "D", False)

    did_est = float(did_med.did_interaction_usd_per_hr)
    did_lo = float(did_med.ci95_did_usd_per_hr_low)
    did_hi = float(did_med.ci95_did_usd_per_hr_high)
    notes(fig, 356, [
        "Stylized linear cost assumes 45 USD/MWh over-forecast cost and 45 × ratio USD/MWh under-forecast penalty (not realized grid savings).",
        "B uses uncalibrated raw Ridge for the first three rows and 2024-quantile-calibrated Ridge after each method is calibrated on 2024 residuals.",
        f"Direct paired interaction (median × calibration): {signed(did_est, 0)} USD/h [{signed(did_lo, 0)}, {signed(did_hi, 0)}].",
        "All 95% intervals use 7-day valid-day block bootstraps and are exploratory (unadjusted across 288 paired cost contrasts).",
    ])
    return fig


def generate_core_figures() -> list[str]:
    root = resolve_project_path("results/station4")
    post = root / "post_unlock_decision_value"
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (accuracy, root / "final_2025", "fig1_complexity_correction_and_early_year"),
        (sensitivity, post, "fig2_s2_temp_gain_and_lomo_robustness"),
        (costs, post, "fig3_decision_value_asymmetry_and_overlap"),
    ]
    bundle = out / "research_figures.pdf"
    style = {"font.family": FONT, "font.size": 8.2, "pdf.fonttype": 42, "axes.unicode_minus": True}
    saved = []
    with plt.rc_context(style), PdfPages(
        bundle,
        metadata={"Title": "Day-ahead load forecasting | 2025 results", "CreationDate": None},
    ) as pdf:
        for draw, source, stem in jobs:
            fig = draw(source)
            png = out / f"{stem}.png"
            fig.savefig(png, dpi=450, facecolor="white")
            pdf.savefig(fig)
            plt.close(fig)
            saved.append(str(png))
    return saved + [str(bundle)]


if __name__ == "__main__":
    for file in generate_core_figures():
        print(file)
