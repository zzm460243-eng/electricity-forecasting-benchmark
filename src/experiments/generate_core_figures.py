"""Draw Figures 1–3 from saved results using the unified visual system. No model fitting or writes to final_2025."""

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

# Unified visual system shared with generate_hero_figure.py (echoing docs/load-atlas.png)
W, L, R = 520, 16, 504
BG = "#FAF9F5"
INK = "#171716"
SOFT = "#575D63"
SLATE = "#757E87"
RULE = "#B3B9BE"
GUIDE = "#E7E7E1"
BLUE = "#2B44B8"   # Softened academic ultramarine
RUST = "#C44326"   # Softened vermilion orange-red
FONT = ["Arial", "Segoe UI", "DejaVu Sans"]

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


def rule(fig, y, x0=L, x1=R, color=RULE, width=0.65):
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


def page(title: str, subtitle: str, height: int):
    fig = plt.figure(figsize=(W / 72, height / 72), facecolor=BG)
    label(fig, L, 20, title, 12.6, INK, bold=True)
    label(fig, L, 35.5, subtitle, 8.2, SOFT)
    return fig


def section_bar(fig, y_rule: float, x0: float, x1: float, letter: str, title: str, right_tag: str | None = None):
    rule(fig, y_rule, x0=x0, x1=x1, color=INK, width=1.1)
    label(fig, x0, y_rule + 12.5, f"{letter}  {title}", 9.6, INK, bold=True)
    if right_tag:
        label(fig, x1, y_rule + 12.8, right_tag, 7.85, SOFT, align="right")


def notes(fig, y, lines: list[str]):
    rule(fig, y, color=GUIDE, width=0.7)
    for i, line in enumerate(lines):
        label(fig, L, y + 10.5 + 10.4 * i, line, 7.45, SOFT)


def _assert_no_text_overflow(fig) -> None:
    """Verify via Agg renderer bounding boxes that no figure-level text clips past page margins."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_px, h_px = fig.canvas.get_width_height()
    for t in fig.texts:
        s = t.get_text().strip()
        if not s:
            continue
        bb = t.get_window_extent(renderer=renderer)
        if bb.x0 < 4 or bb.x1 > w_px - 6 or bb.y0 < 3 or bb.y1 > h_px - 3:
            raise ValueError(f"Text overflow ({bb.x0:.1f}..{bb.x1:.1f} of {w_px}px): {s!r}")


def strip(fig, x0, x1, top, bottom, limits, ticks, zero=True):
    """A horizontal data scale aligned with table rows in page coordinates."""
    height = 72 * fig.get_figheight()
    ax = fig.add_axes([x0 / W, 1 - bottom / height, (x1 - x0) / W, (bottom - top) / height])
    ax.set_facecolor(BG)
    ax.set(xlim=limits, ylim=(bottom, top), yticks=[])
    ax.set_xticks(ticks, [f"{v:,}".replace("-", "−") for v in ticks])
    ax.tick_params(axis="x", length=0, pad=3.5, labelsize=7.8, colors=SOFT)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=0.55, color=GUIDE)
    if zero:
        ax.axvline(0, lw=0.95, color=SLATE, zorder=1)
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
        ms=4.8,
        mec=color,
        mfc=color if use_fill else BG,
        mew=1.15,
        elinewidth=1.15,
        capsize=2.3,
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

    fig = page(
        "Model Specifications and Rolling Error Correction in 2025",
        "Simulated 10:00 a.m. D−1 cutoff · Negative values favor the first method · 7-day block-bootstrap 95% CIs",
        472,
    )
    section_bar(
        fig, 50, L, R, "A", "Primary daily MAE comparisons",
        "Confirmatory tests (Holm p)  ·  ● Texas   □ New England",
    )
    for x, name, aln in [
        (L, "ID", "left"),
        (38, "Region", "left"),
        (110, "Days", "right"),
        (120, "Comparison", "left"),
        (298, "Daily MAE difference (MW)", "center"),
        (461, "Estimate [95% CI]", "right"),
        (R, "Holm p", "right"),
    ]:
        label(fig, x, 79, name, 7.75, SOFT, aln, True)
    rule(fig, 86, color=GUIDE)

    ax = strip(fig, 236, 360, 106, 229, (-1050, 750), [-1000, -500, 0, 500])
    for y, phase in [
        (97, "Full evaluation year, Jan 1 – Dec 31 (W1)"),
        (175, "Stable 28-day history window, Jan 30 – Dec 31 (W3)"),
    ]:
        label(fig, L, y, phase, 8.1, INK, bold=True)

    for y, key, name in [
        (113, "P1", "LSTM vs. raw Ridge"),
        (128.5, "P2", "Similar day vs. raw Ridge"),
        (144, "P3", "SARIMAX vs. raw Ridge"),
        (159.5, "P4", "LSTM vs. raw Ridge"),
        (191, "P5", "Ridge + median vs. raw Ridge"),
        (206.5, "P7", "Ridge + S2 vs. Ridge + median"),
        (222, "P8", "Ridge + median vs. raw Ridge"),
    ]:
        r = tests.loc[key]
        texas = r.grid == "ERCO"
        est, lo, hi = r.delta_cand_minus_ref_mw, r.ci95_low_mw, r.ci95_high_mw
        label(fig, L, y, key, 8.0, SOFT, bold=True)
        label(fig, 38, y, "Texas" if texas else "New England", 8.1)
        label(fig, 110, y, f"{int(r.n_eval_units)}", 8.0, SOFT, align="right")
        label(fig, 120, y, name, 8.1)
        interval(ax, y, est, lo, hi, BLUE if texas else RUST, "o" if texas else "s")
        label(fig, 461, y, f"{signed(est, 1)}  [{signed(lo, 1)}, {signed(hi, 1)}]", 8.0, align="right")
        p = r.p_holm_exact
        label(fig, R, y, "<0.001" if p < 0.001 else f"{p:.4f}", 8.0, align="right", bold=(p < 0.05))

    n_hrs = {int(value("W3", m, "n_valid_hours")) for m in MODELS}
    if len(n_hrs) != 1:
        raise ValueError("Model sample sizes differ")
    w3_days = int(mg_tx.at[("W3", "none"), "n_valid_days"])

    section_bar(fig, 249, L, 252, "B", "Texas W3 scheme errors")
    label(fig, L, 274.5, f"Descriptive hourly MAE (MW) · {w3_days}d  ·  ● Ridge  □ Other", 7.65, SOFT)

    section_bar(fig, 249, 272, R, "C", "Matched gap (Ridge − SARIMAX)")
    label(fig, 272, 274.5, "Texas W3 · Signed mean daily MAE gap (MW) [95% CI]", 7.8, SOFT)

    ax_b = strip(fig, 98, 214, 284, 382, (1630, 3730), [1800, 2400, 3000, 3600], zero=False)
    for k, name in enumerate(sorted(MODELS, key=lambda m: value("W3", m))):
        y, val = 291 + k * 13.7, value("W3", name)
        is_ridge = "Ridge" in name
        label(fig, L, y, name, 8.1)
        ax_b.plot([1630, val], [y, y], ls=":", lw=0.6, color=GUIDE, zorder=1)
        ax_b.plot(
            val,
            y,
            marker="o" if is_ridge else "s",
            ms=4.7,
            mec=BLUE if is_ridge else INK,
            mfc=BLUE if is_ridge else BG,
            mew=1.1,
            zorder=4,
        )
        label(fig, 252, y, f"{val:,.1f}", 8.0, align="right")

    ax_c = strip(fig, 354, 441, 284, 382, (-160, 920), [0, 400, 800], zero=True)
    matched_rows = [
        (300, "none", "Both uncorrected"),
        (332, "median_28d_complete", "Both + median"),
        (364, "temp_weighted_28d_complete", "Both + S2"),
    ]
    for y, r_key, r_label in matched_rows:
        m_row = mg_tx.loc[("W3", r_key)]
        est = float(m_row["signed_gap_ridge_minus_sarimax_mw"])
        lo = float(m_row["ci95_gap_7d_low_mw"])
        hi = float(m_row["ci95_gap_7d_high_mw"])
        abs_g = float(m_row["mean_abs_daily_gap_mw"])
        spans_zero = (lo <= 0.0 <= hi)
        label(fig, 272, y - 4.0, r_label, 8.05)
        label(fig, 272, y + 5.8, f"mean |Δ| {abs_g:,.1f} MW", 7.35, SOFT)
        interval(ax_c, y, est, lo, hi, BLUE, marker="o", filled=True)
        label(fig, R, y - 4.0, signed(est, 1), 8.1, align="right", bold=(not spans_zero))
        label(fig, R, y + 5.8, f"[{signed(lo, 1)}, {signed(hi, 1)}]", 7.3, SOFT, align="right")

    peak = tests.loc["P6"]
    p6_hours = int(w4_p6.at["median_28d_complete", "n_hours"])
    p6_peak_days = int(w4_p6.at["median_28d_complete", "n_days"])
    if p6_hours != int(peak.n_eval_units) or p6_hours != int(w4_p6.at["none", "n_hours"]) or p6_peak_days != int(w4_p6.at["none", "n_days"]):
        raise ValueError("P6 peak-hour or peak-day count mismatch between primary table and W4 tail table")
    w2_s2_gap = float(mg_tx.at[("W2", "temp_weighted_28d_complete"), "signed_gap_ridge_minus_sarimax_mw"])
    abs_s2_w3 = float(mg_tx.at[("W3", "temp_weighted_28d_complete"), "mean_abs_daily_gap_mw"])

    notes(fig, 404, [
        "P4 loses significance when the HAC lag increases from 6 to 7. Non-rejection does not imply equivalence.",
        f"Confirmatory peak test P6 · Texas W3 · {p6_hours:,} top-20% load hours on {p6_peak_days} of {w3_days} valid days.",
        f"  Ridge + median vs. raw Ridge mean shortfall {signed(peak.delta_cand_minus_ref_mw, 1)} MW [{signed(peak.ci95_low_mw, 1)}, {signed(peak.ci95_high_mw, 1)}], Holm p = {peak.p_holm_exact:.4f}.",
        f"C  Exploratory · Both + S2 · W3 mean absolute daily gap {abs_s2_w3:,.1f} MW · W2 (Jan 1–29) signed mean daily gap {signed(w2_s2_gap, 1)} MW.",
    ])
    _assert_no_text_overflow(fig)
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

    hr_w3 = pd.read_csv(final / "hourly_predictions" / "erco__ridge_compact__median_28d_complete.csv")
    hr_w3 = hr_w3[hr_w3.local_date.between("2025-01-30", "2025-12-31") & hr_w3.y_true_mw.notna()]
    y_valid = hr_w3.y_true_mw.to_numpy(dtype=float)
    if int(w4_tx.at[("median_28d_complete", "All_Hours"), "n_hours"]) != len(y_valid):
        raise ValueError("W4 All_Hours count does not match valid W3 hourly observations")

    fr = pd.read_csv(post / "exp_post_correction_failure_risk.csv")
    fr_tx = fr[(fr.grid == "ERCO") & (fr.window == "W3")].set_index("rule_or_contrast", verify_integrity=True)

    fig = page(
        "Where Temperature Weighting (S2) Helps—and Its Boundaries",
        "Post-hoc analysis · Texas W3 (Jan 30–Dec 31, 2025, 332 valid days) · Simulated 10:00 a.m. D−1 cutoff",
        448,
    )
    section_bar(fig, 50, L, R, "A", "S2 vs. ordinary median by daily forecast temperature", "Negative = lower error with S2")
    for x, name, aln in [
        (L, "Mean temp.", "left"),
        (124, "Days", "right"),
        (280, "Daily MAE difference, S2 minus median (MW)", "center"),
        (454, "MW", "right"),
        (R, "Net share", "right"),
    ]:
        label(fig, x, 79, name, 7.75, SOFT, aln, True)
    rule(fig, 86, color=GUIDE)

    ax1 = strip(fig, 148, 414, 92, 168, (-255, 55), [-250, -200, -150, -100, -50, 0, 50])
    groups = ["<18C", "18-25C", "25-32C", ">=32C"]
    bands = ["Below 18 °C", "18 to <25 °C", "25 to <32 °C", "32 °C or higher"]
    for k, (key, band) in enumerate(zip(groups, bands)):
        row = temp.loc[key]
        y = 101 + 19 * k
        diff = -float(row.mean_s2_gain_over_med28d_mw)
        share_pct = float(row.share_of_cum_net_gain_pct)
        label(fig, L, y, band, 8.1)
        label(fig, 124, y, f"{int(row.n_valid_days)}", 8.0, SOFT, align="right")
        if diff < 0:
            ax1.barh(y, diff, height=9.0, color=BLUE, edgecolor=BLUE, lw=0.8)
        else:
            ax1.barh(y, diff, height=9.0, color=BG, edgecolor=RUST, lw=1.1, hatch="////")
        label(fig, 454, y, signed(diff, 1), 8.05, align="right")
        label(fig, R, y, f"{share_pct:.1f}%".replace("-", "−"), 8.0, SOFT, align="right")

    section_bar(fig, 184, L, R, "B", "Leave-one-month-out ranking sensitivity")
    label(fig, L, 209.5, "Hourly MAE difference: Ridge + S2 minus uncorrected SARIMAX (MW), omitting one month at a time", 7.85, SOFT)

    x_m = lomo.omitted_month.to_numpy()
    gap = lomo.erco_w3_ridge_s2_minus_sarimax_none_mw.to_numpy()
    if not np.array_equal(x_m, np.arange(1, 13)):
        raise ValueError("Expected one observation per omitted month")
    full_gap = float(
        tx_w3.at[("Ridge_Compact", "temp_weighted_28d_complete"), "overall_mae_mw"]
        - tx_w3.at[("SARIMAX_DynamicReg", "none"), "overall_mae_mw"]
    )
    ax2 = fig.add_axes([42 / W, (448 - 281) / 448, 336 / W, (281 - 220) / 448])
    ax2.set_facecolor(BG)
    ax2.set(xlim=(0.45, 12.55), ylim=(-85, 110))
    ax2.set_xticks(x_m, [calendar.month_abbr[i] for i in x_m])
    ax2.set_yticks([-60, 0, 60], ["−60", "0", "+60"])
    ax2.tick_params(axis="both", length=0, pad=3.5, labelsize=7.95, colors=SOFT)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.grid(axis="y", color=GUIDE, lw=0.55)
    ax2.axhline(0, color=SLATE, lw=0.9, zorder=1)
    ax2.axhline(full_gap, color=SOFT, lw=0.8, ls="--", zorder=1)
    neg = gap < 0
    ax2.plot(x_m[neg], gap[neg], linestyle="none", marker="D", ms=4.9, mec=BLUE, mfc=BLUE, mew=1.0, zorder=4)
    ax2.plot(x_m[~neg], gap[~neg], linestyle="none", marker="o", ms=5.0, mec=RUST, mfc=BG, mew=1.2, zorder=4)
    for i in [int(gap.argmin()), int(gap.argmax())]:
        ax2.annotate(
            signed(gap[i], 1),
            (x_m[i], gap[i]),
            xytext=(6, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color=INK,
            fontsize=7.9,
            fontweight="bold",
        )
    label(fig, 388, 233, "○ Raw SARIMAX lower", 7.65, RUST, bold=True)
    label(fig, 388, 249, f"- - Full W3 ({signed(full_gap, 1)} MW)", 7.65, SOFT)
    label(fig, 388, 265, "◆ Ridge + S2 lower", 7.75, BLUE, bold=True)

    section_bar(fig, 297, L, R, "C", "Observed peak-load tail slices (ex-post quantiles)", "Metrics in MW · 7-day block-bootstrap 95% CIs")
    for x_c, col_c, aln in [
        (L, "Load slice", "left"),
        (146, "Hours (days)", "right"),
        (214, "Median MAE", "right"),
        (278, "S2 MAE", "right"),
        (348, "S2 − med MAE", "right"),
        (R, "Shortfall Δ [95% CI]", "right"),
    ]:
        label(fig, x_c, 325.5, col_c, 7.7, SOFT, aln, True)
    rule(fig, 332.5, color=GUIDE)

    med_mm = tx_w3.loc[("Ridge_Compact", "median_28d_complete")]
    s2_mm = tx_w3.loc[("Ridge_Compact", "temp_weighted_28d_complete")]
    tail_specs = [
        ("Top 20% load", "ExPost_Top20_Peak", 0.80, "peak20_mae_mw", "peak20_under_mean_mw"),
        ("Top 5% load", "ExPost_Top5_Peak", 0.95, "peak5_mae_mw", "peak5_under_mean_mw"),
        ("Top 1% load", "ExPost_Top1_Peak", 0.99, "peak1_mae_mw", "peak1_under_mean_mw"),
    ]
    for idx, (slice_lbl, tail_key, q_val, mae_col, uf_col) in enumerate(tail_specs):
        y = 343.5 + 15.5 * idx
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
        ci_row = expl_s2_tail.loc[uf_col]
        if not np.isclose(uf_diff, float(ci_row["delta_mw"]), atol=0.015):
            raise ValueError(f"W4 shortfall delta mismatch vs exploratory table on {uf_col}")
        ci_lo, ci_hi = float(ci_row["ci95_low_mw"]), float(ci_row["ci95_high_mw"])
        spans_zero = (ci_lo <= 0.0 <= ci_hi)

        label(fig, L, y, slice_lbl, 8.05)
        label(fig, 146, y, f"{n_h:,} ({n_d}d)", 7.95, SOFT, align="right")
        label(fig, 214, y, f"{m_mae:,.1f}", 8.0, align="right")
        label(fig, 278, y, f"{s_mae:,.1f}", 8.0, align="right")
        label(fig, 348, y, signed(s_mae - m_mae, 1), 8.0, align="right")
        # Include 95% CI directly alongside shortfall delta; avoid red highlight on zero-spanning Top-1% estimate
        label(
            fig, R, y,
            f"{signed(uf_diff, 1)}  [{signed(ci_lo, 1)}, {signed(ci_hi, 1)}]",
            7.95, SOFT if spans_zero else BLUE, align="right", bold=(not spans_zero),
        )

    cool = temp.loc[groups[:2]]
    share = cool.cum_net_gain_mw_days.sum() / temp.cum_net_gain_mw_days.sum()
    isne_aug = float(lomo.loc[lomo.omitted_month == 8, "isne_w3_med28d_gain_vs_none_mw"].iloc[0])
    w_med_d = int(fr_tx.at["median_28d_complete", "worsened_days"])
    w_s2_d = int(fr_tx.at["temp_weighted_28d_complete", "worsened_days"])
    a24_med = int(fr_tx.at["median_28d_complete", "all24h_worsened_days"])
    a24_s2 = int(fr_tx.at["temp_weighted_28d_complete", "all24h_worsened_days"])

    notes(fig, 396, [
        f"A  Forecasts below 25 °C ({int(cool.n_valid_days.sum())} days) account for {share:.1%} of S2's net MAE gain. Only {int(temp.loc['>=32C', 'n_valid_days'])} days averaged ≥32 °C (hatched).",
        "C  A tie at 75,900 MW puts 400 hours in the top 5%. The top 1% (80 h, 22 days) shows no clear extra shortfall protection.",
        f"Texas vs. raw Ridge · Higher daily MAE on {w_med_d} days (median) and {w_s2_d} (S2). All 24 hours worsened on {a24_med} and {a24_s2} days, respectively.",
        f"New England W3 excluding August · MAE difference between median-corrected and raw Ridge {signed(-isne_aug, 1)} MW.",
    ])
    _assert_no_text_overflow(fig)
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

    fig = page(
        "Stylized Asymmetric Decision Costs and Calibration Overlap",
        "Simulated linear cost (45 USD/MWh over-forecast; penalty ratio = under- vs. over-forecast cost) · Jan 30 – Dec 31, 2025",
        432,
    )
    section_bar(
        fig, 50, L, R, "A", "28-day median vs. raw Ridge",
        "● Texas (332d)   □ New England (334d)",
    )

    def plot_area(header, bottom, col1, col2):
        for x, title in [(L, col1), (112, col2)]:
            label(fig, x, header, title, 7.75, SOFT, bold=True)
        label(fig, 286, header, "Change in simulated cost (%)", 7.75, SOFT, "center", True)
        label(fig, R, header, "Change [95% CI] (%)", 7.75, SOFT, "right", True)
        rule(fig, header + 7, color=GUIDE)
        return strip(fig, 192, 380, header + 11, bottom, (-52, 22), np.arange(-50, 21, 10))

    def point(ax, y, key, text, color, shape, filled):
        row = rows.loc[key]
        v, lo, hi = row.rel_total_cost_change_pct, row.ci95_rel_pct_low, row.ci95_rel_pct_high
        label(fig, 112, y, text, 8.1)
        interval(ax, y, v, lo, hi, color, shape, filled=filled)
        label(fig, R, y, f"{signed(v, 2)}   [{signed(lo, 2)}, {signed(hi, 2)}]", 8.05, align="right")

    ax = plot_area(78, 212, "Under : over cost", "Region")
    for k, r in enumerate([1, 1.5, 2, 3]):
        y = 102 + k * 31
        label(fig, L, y, f"{r:g} : 1", 8.4, INK, bold=True)
        point(ax, y - 6.8, ("ERCO", r, "B_vs_A"), "Texas", BLUE, "o", True)
        point(ax, y + 6.8, ("ISNE", r, "B_vs_A"), "New England", RUST, "s", False)

    section_bar(
        fig, 229, L, R, "B", "Texas at 2:1, before and after 2024 calibration",
        "● Median   ◇ S2   □ Calibration only",
    )
    ax_b = plot_area(257, 360, "Reference baseline", "Scheme compared")

    label(fig, L, 289, "Vs. raw Ridge", 8.1, INK, bold=True)
    label(fig, L, 298.5, "(uncalibrated)", 7.45, SOFT)
    point(ax_b, 278, ("ERCO", 2, "B_vs_A"), "Ridge + median", BLUE, "o", True)
    point(ax_b, 293.5, ("ERCO", 2, "C_vs_A"), "Ridge + S2", BLUE, "D", False)
    point(ax_b, 309, ("ERCO", 2, "D_vs_A"), "Quantile cal. only", INK, "s", False)
    rule(fig, 321.5, x0=L, x1=184, color=GUIDE, width=0.55)

    label(fig, L, 336, "Vs. cal. Ridge", 8.1, INK, bold=True)
    label(fig, L, 345.5, "(after 2024 cal.)", 7.45, SOFT)
    point(ax_b, 334, ("ERCO", 2, "E_vs_D"), "Cal. Ridge + median", BLUE, "o", True)
    point(ax_b, 349.5, ("ERCO", 2, "F_vs_D"), "Cal. Ridge + S2", BLUE, "D", False)

    did_est = float(did_med.did_interaction_usd_per_hr)
    did_lo = float(did_med.ci95_did_usd_per_hr_low)
    did_hi = float(did_med.ci95_did_usd_per_hr_high)
    notes(fig, 377, [
        "Exploratory 7-day block-bootstrap 95% CIs (unadjusted across multiple cost contrasts).",
        "The single-period model estimates hypothetical costs. Actual dispatch savings were not measured.",
        f"B  Raw Ridge (rows 1–3), calibrated Ridge (4–5). Median × calibration overlap {signed(did_est, 0)} USD/h [{signed(did_lo, 0)}, {signed(did_hi, 0)}].",
    ])
    _assert_no_text_overflow(fig)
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
    style = {"font.family": FONT, "font.size": 8.2, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True}
    saved = []
    with plt.rc_context(style), PdfPages(
        bundle,
        metadata={"Title": "Day-ahead load forecasting | 2025 results", "CreationDate": None},
    ) as pdf:
        for draw, source, stem in jobs:
            fig = draw(source)
            png = out / f"{stem}.png"
            fig.savefig(png, dpi=450, facecolor=BG)
            pdf.savefig(fig, facecolor=BG)
            plt.close(fig)
            saved.append(str(png))
    return saved + [str(bundle)]


if __name__ == "__main__":
    for file in generate_core_figures():
        print(file)
