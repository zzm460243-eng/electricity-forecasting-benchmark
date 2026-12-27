"""Generate the official homepage Hero figure from saved 2025 hourly predictions.

Reads only persisted 2025 hourly prediction CSVs and writes:
  - results/station4/figures/hero_rolling_correction_examples.png (450 dpi)
  - results/station4/figures/hero_rolling_correction_examples.pdf (vector PDF)

No model training, no PyTorch dependency, and zero writes to final_2025/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.config import resolve_project_path

# Visual palette & typography consistent with generate_core_figures.py
W, L, R = 520, 14, 506
INK, SOFT, RULE, GUIDE = "#172832", "#455866", "#9AABB1", "#E2E8EB"
BLUE, RUST, SLATE = "#006787", "#AE4B1D", "#6E808C"
FONT = ["Arial", "DejaVu Sans"]
SERIF = ["Georgia", "DejaVu Serif"]


def _load_day(hr_dir: Path, grid: str, date_str: str) -> dict[str, pd.DataFrame]:
    g = grid.lower()
    out: dict[str, pd.DataFrame] = {}
    for key, rule in (
        ("raw", "none"),
        ("med", "median_28d_complete"),
        ("s2", "temp_weighted_28d_complete"),
    ):
        df = pd.read_csv(hr_dir / f"{g}__ridge_compact__{rule}.csv")
        sub = df[df["local_date"] == date_str].sort_values("local_hour").reset_index(drop=True)
        if len(sub) != 24:
            raise ValueError(f"Expected 24 valid hours for {grid} {date_str}, got {len(sub)}")
        out[key] = sub
    return out


def _label(fig, x, y, text, size=8.2, color=INK, align="left", bold=False, family=FONT):
    h = fig.get_figheight() * 72
    return fig.text(
        x / W,
        1 - y / h,
        text,
        fontsize=size,
        color=color,
        fontfamily=family,
        fontweight="bold" if bold else "normal",
        ha=align,
        va="center",
    )


def _rule(fig, y, x0=L, x1=R, color=RULE, width=0.55):
    h = fig.get_figheight() * 72
    fig.add_artist(
        Line2D(
            [x0 / W, x1 / W],
            [1 - y / h, 1 - y / h],
            transform=fig.transFigure,
            lw=width,
            c=color,
            solid_capstyle="butt",
        )
    )


def _style_ax(ax, show_x: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.45, color=GUIDE)
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 6, 12, 18, 23])
    if show_x:
        ax.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "23:00"], fontsize=7.3, color=SOFT, fontfamily=FONT)
    else:
        ax.set_xticklabels([])
    ax.tick_params(axis="y", labelsize=7.3, colors=SOFT, length=2.5, width=0.5, pad=3)
    ax.tick_params(axis="x", length=2.5 if show_x else 0, width=0.5, pad=3)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, pos: f"{int(round(x)):,}".replace("-", "−")))


def build_hero_figure(out_dir: Path | None = None) -> tuple[Path, Path]:
    """Render the official Hero figure (PNG + vector PDF) directly from saved 2025 predictions."""
    hr_dir = resolve_project_path("results/station4/final_2025/hourly_predictions")
    target_dir = Path(out_dir) if out_dir is not None else resolve_project_path("results/station4/figures")
    target_dir.mkdir(parents=True, exist_ok=True)

    # Compute full stable-window (Jan 30 - Dec 31) average daily MAE directly from saved files for footnote parity
    stable_summary = {}
    for grid in ("ERCO", "ISNE"):
        vals = {}
        for key, rule in (("raw", "none"), ("s2", "temp_weighted_28d_complete")):
            df_all = pd.read_csv(hr_dir / f"{grid.lower()}__ridge_compact__{rule}.csv")
            sub = df_all[df_all["local_date"].between("2025-01-30", "2025-12-31")].dropna(subset=["y_true_mw", "y_pred_mw"])
            daily_mae = sub.assign(ae=(sub["y_pred_mw"] - sub["y_true_mw"]).abs()).groupby("local_date")["ae"].mean()
            vals[key] = (float(daily_mae.mean()), int(len(daily_mae)))
        stable_summary[grid] = vals

    h_pt = 382
    fig = plt.figure(figsize=(W / 72, h_pt / 72), facecolor="white")

    # Clean publication header — minimal internal jargon
    _label(fig, L, 17, "How Rolling Error Correction Can Help or Hurt Forecasts", 11.4, INK, bold=True, family=SERIF)
    _label(fig, R, 17, "Illustrative 2025 days · Two U.S. grids", 7.6, SOFT, "right")
    _rule(fig, 31, color=INK, width=0.75)

    leg_handles = [
        Line2D([0], [0], color=INK, lw=1.9, label="Actual load (EIA-930)"),
        Line2D([0], [0], color=SLATE, lw=1.4, ls="--", label="Baseline Ridge (issued 10:00 AM D−1)"),
        Line2D([0], [0], color=BLUE, lw=1.8, ls="-", label="Temperature-weighted correction (28d causal pool)"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 34 / h_pt),
        ncol=3,
        frameon=False,
        handlelength=2.0,
        columnspacing=1.2,
        handletextpad=0.45,
        prop={"family": FONT[0], "size": 7.0},
    )

    specs = [
        (
            "ERCO", "2025-01-30", "A", "Texas (ERCOT) · 30 Jan 2025 (first full 28d pool)",
            46, 248, 82, 184, (39000, 56000), [40000, 45000, 50000, 55000], False,
            "worsens", RUST, (0.98, 0.06), "bottom", "right",
        ),
        (
            "ISNE", "2025-01-30", "B", "New England (ISO-NE) · 30 Jan 2025",
            298, 502, 82, 184, (11500, 20000), [12000, 14000, 16000, 18000, 20000], False,
            "improves", BLUE, (0.98, 0.06), "bottom", "right",
        ),
        (
            "ERCO", "2025-04-01", "C", "Texas (ERCOT) · 1 Apr 2025 (start of Q2)",
            46, 248, 218, 320, (38000, 65000), [40000, 45000, 50000, 55000, 60000], True,
            "improves_bias", BLUE, (0.03, 0.95), "top", "left",
        ),
        (
            "ISNE", "2025-04-01", "D", "New England (ISO-NE) · 1 Apr 2025",
            298, 502, 218, 320, (7000, 16800), [8000, 10000, 12000, 14000, 16000], True,
            "improves", SOFT, (0.03, 0.94), "top", "left",
        ),
    ]

    for (
        grid, dt_s, ltr, ptitle, x0, x1, top, bot, ylim, yticks, show_x,
        tag_mode, tag_col, xy_pos, va_p, ha_p,
    ) in specs:
        d = _load_day(hr_dir, grid, dt_s)
        h_arr = d["raw"]["local_hour"].to_numpy()
        y_act = d["raw"]["y_true_mw"].to_numpy()
        y_raw = d["raw"]["y_pred_mw"].to_numpy()
        y_med = d["med"]["y_pred_mw"].to_numpy()
        y_s2 = d["s2"]["y_pred_mw"].to_numpy()

        mae_raw = float(np.abs(y_raw - y_act).mean())
        mae_med = float(np.abs(y_med - y_act).mean())
        mae_s2 = float(np.abs(y_s2 - y_act).mean())
        bias_raw = float((y_raw - y_act).mean())
        bias_s2 = float((y_s2 - y_act).mean())

        if tag_mode == "worsens":
            tag_txt = f"Correction worsens: {mae_raw:,.0f} → {mae_s2:,.0f} MW\n(ordinary 28d median: {mae_med:,.0f} MW)"
        elif tag_mode == "improves_bias":
            b_r = f"{bias_raw:+,.0f}".replace("-", "−")
            b_s = f"{bias_s2:+,.0f}".replace("-", "−")
            tag_txt = f"Correction improves: {mae_raw:,.0f} → {mae_s2:,.0f} MW\n(mean bias {b_r} → {b_s} MW)"
        else:
            tag_txt = f"Correction improves: {mae_raw:,.0f} → {mae_s2:,.0f} MW\n(ordinary 28d median: {mae_med:,.0f} MW)"

        _label(fig, x0 - 28, top - 14, ltr, 9.5, BLUE, bold=True)
        _label(fig, x0 - 15, top - 14, ptitle, 8.5, INK, bold=True)

        ax = fig.add_axes([x0 / W, 1 - bot / h_pt, (x1 - x0) / W, (bot - top) / h_pt])
        ax.fill_between(h_arr, y_act, y_raw, color=SLATE, alpha=0.11, lw=0, zorder=1)
        ax.plot(h_arr, y_act, color=INK, lw=1.9, zorder=5)
        ax.plot(h_arr, y_raw, color=SLATE, lw=1.35, ls="--", zorder=3)
        ax.plot(h_arr, y_s2, color=BLUE, lw=1.75, zorder=4)
        ax.set_ylim(ylim)
        ax.set_yticks(yticks)
        _style_ax(ax, show_x=show_x)
        if x0 < 100:
            ax.set_ylabel("Load (MW)", fontsize=7.4, color=SOFT, fontfamily=FONT[0], labelpad=2)
        if show_x:
            tz_lbl = "Local hour (Texas, CST / CDT)" if grid == "ERCO" else "Local hour (New England, EST / EDT)"
            ax.set_xlabel(tz_lbl, fontsize=7.2, color=SOFT, fontfamily=FONT[0], labelpad=3)

        ax.text(
            xy_pos[0],
            xy_pos[1],
            tag_txt,
            transform=ax.transAxes,
            ha=ha_p,
            va=va_p,
            fontsize=6.65,
            color=tag_col,
            fontfamily=FONT[0],
            fontweight="bold" if tag_col in (BLUE, RUST) else "normal",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GUIDE, lw=0.55, alpha=0.94),
            zorder=6,
        )

    er_r, er_n = stable_summary["ERCO"]["raw"]
    er_s, _ = stable_summary["ERCO"]["s2"]
    is_r, is_n = stable_summary["ISNE"]["raw"]
    is_s, _ = stable_summary["ISNE"]["s2"]

    _rule(fig, 344)
    _label(
        fig, L, 354,
        "Illustrative display only: both dates follow simple calendar anchors (30 Jan = first full 28d pool; 1 Apr = Q2 start), selected after 2025",
        6.95, SOFT,
    )
    _label(
        fig, L, 363.5,
        "results were observed to show both gains and degradation—not prespecified case studies. Shaded band marks baseline Ridge error.",
        6.95, SOFT,
    )
    _label(
        fig, L, 373,
        f"Full Jan 30–Dec 31 avg daily MAE: Texas ({er_n}d) {er_r:,.0f} → {er_s:,.0f} MW; New England ({is_n}d) {is_r:,.0f} → {is_s:,.0f} MW (overall gain unclear).",
        6.95, SOFT,
    )

    png_path = target_dir / "hero_rolling_correction_examples.png"
    pdf_path = target_dir / "hero_rolling_correction_examples.pdf"
    fig.savefig(png_path, dpi=450, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the homepage Hero figure from saved 2025 predictions.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output directory (defaults to results/station4/figures).")
    args = parser.parse_args()
    png_p, pdf_p = build_hero_figure(args.out_dir)
    print(f"Wrote {png_p} and {pdf_p}")


if __name__ == "__main__":
    main()
