"""Generate Figure 0 (illustrative day-ahead load curves & rolling error correction) from saved 2025 predictions.

Reads only persisted 2025 hourly prediction CSVs and verification summaries, writing:
  - results/station4/figures/hero_rolling_correction_examples.png (450 dpi)
  - results/station4/figures/hero_rolling_correction_examples.pdf (vector PDF)

No model training, no PyTorch dependency, and zero writes to final_2025/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.config import resolve_project_path

# Unified visual system shared with generate_core_figures.py (echoing docs/load-atlas.png)
W_PT = 520
L_PT, R_PT = 16, 504
BG = "#FAF9F5"
INK = "#171716"
MUTED = "#575D63"
SLATE = "#757E87"
ERR_FILL = "#E0E4E8"
GRID_COL = "#E7E7E1"
AXIS_COL = "#B3B9BE"
ULTRA = "#2B44B8"
VERMILION = "#C44326"
FONT_SANS = ["Arial", "Segoe UI", "DejaVu Sans"]


def _load_day(hr_dir: Path, grid: str, date_str: str) -> dict[str, pd.DataFrame]:
    g = grid.lower()
    out: dict[str, pd.DataFrame] = {}
    for key, rule in (
        ("raw", "none"),
        ("s2", "temp_weighted_28d_complete"),
    ):
        df = pd.read_csv(hr_dir / f"{g}__ridge_compact__{rule}.csv")
        sub = df[df["local_date"] == date_str].sort_values("local_hour").reset_index(drop=True)
        if len(sub) != 24:
            raise ValueError(f"Expected 24 valid hours for {grid} {date_str}, got {len(sub)}")
        out[key] = sub
    return out


def _compute_and_verify_stable_means(hr_dir: Path, post_dir: Path) -> dict[str, dict[str, tuple[float, int]]]:
    summary: dict[str, dict[str, tuple[float, int]]] = {}
    for grid in ("ERCO", "ISNE"):
        vals: dict[str, tuple[float, int]] = {}
        for key, rule in (("raw", "none"), ("s2", "temp_weighted_28d_complete")):
            df_all = pd.read_csv(hr_dir / f"{grid.lower()}__ridge_compact__{rule}.csv")
            sub = df_all[df_all["local_date"].between("2025-01-30", "2025-12-31")].dropna(subset=["y_true_mw", "y_pred_mw"])
            daily_mae = sub.assign(ae=(sub["y_pred_mw"] - sub["y_true_mw"]).abs()).groupby("local_date")["ae"].mean()
            vals[key] = (float(daily_mae.mean()), int(len(daily_mae)))
        summary[grid] = vals

    # Both regional summaries must agree with the saved W3 comparisons, rounded to 0.01 MW.
    ver_path = post_dir / "post_unlock_review_verifications.json"
    rows = json.loads(ver_path.read_text(encoding="utf-8"))["part6_w1_vs_w3_relative_improvements"]
    for grid, vals in summary.items():
        matches = [
            r for r in rows
            if r["grid"] == grid and r["window"] == "W3" and r["comparison"] == "s2_vs_raw"
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one {grid} W3 s2_vs_raw record in {ver_path.name}")
        rec = matches[0]
        raw_m, raw_n = vals["raw"]
        s2_m, s2_n = vals["s2"]
        saved = [rec["ref_daily_mae_mw"], rec["cand_daily_mae_mw"], rec["delta_mw"]]
        if not (raw_n == s2_n == rec["n_valid_days"]) or not np.allclose(
            [raw_m, s2_m, s2_m - raw_m], saved, rtol=0, atol=0.005001
        ):
            raise ValueError(f"{grid} W3 s2_vs_raw summary mismatch against {ver_path.name}")
        if grid == "ISNE" and not rec["ci95_delta_7d_low_mw"] < 0 < rec["ci95_delta_7d_high_mw"]:
            raise ValueError("ISNE W3 interval no longer supports the 'no clear gain' label")
    return summary


def _txt(fig, x_pt: float, y_pt: float, s: str, size: float = 8.4, color: str = INK,
         align: str = "left", weight: str = "normal"):
    h_pt = fig.get_figheight() * 72.0
    return fig.text(
        x_pt / W_PT,
        1.0 - y_pt / h_pt,
        s,
        fontsize=size,
        color=color,
        fontfamily=FONT_SANS,
        fontweight=weight,
        ha=align,
        va="center",
    )


def _hline(fig, y_pt: float, x0_pt: float = L_PT, x1_pt: float = R_PT, color: str = AXIS_COL, lw: float = 0.7):
    h_pt = fig.get_figheight() * 72.0
    fig.add_artist(
        Line2D(
            [x0_pt / W_PT, x1_pt / W_PT],
            [1.0 - y_pt / h_pt, 1.0 - y_pt / h_pt],
            transform=fig.transFigure,
            lw=lw,
            color=color,
            solid_capstyle="butt",
        )
    )


def _style_ax(ax, show_x: bool = True) -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS_COL)
    ax.spines["bottom"].set_color(AXIS_COL)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.55, color=GRID_COL)
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 6, 12, 18, 23])
    if show_x:
        ax.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "23:00"], fontsize=8.0, color=MUTED, fontfamily=FONT_SANS)
    else:
        ax.set_xticklabels([])
    ax.tick_params(axis="y", labelsize=8.0, colors=MUTED, length=2.8, width=0.6, pad=3.5)
    ax.tick_params(axis="x", length=2.8 if show_x else 0, width=0.6, pad=3.5)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, pos: f"{int(round(x)):,}".replace("-", "−")))


def _assert_no_text_overflow(fig) -> None:
    """Verify via Agg renderer bounding boxes that no text string clips past figure margins."""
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


def build_hero_figure(out_dir: Path | None = None) -> tuple[Path, Path]:
    """Render Figure 0 (PNG + vector PDF) directly from saved 2025 hourly predictions."""
    hr_dir = resolve_project_path("results/station4/final_2025/hourly_predictions")
    post_dir = resolve_project_path("results/station4/post_unlock_decision_value")
    target_dir = Path(out_dir) if out_dir is not None else resolve_project_path("results/station4/figures")
    target_dir.mkdir(parents=True, exist_ok=True)

    stable = _compute_and_verify_stable_means(hr_dir, post_dir)
    er_r, er_n = stable["ERCO"]["raw"]
    er_s, _ = stable["ERCO"]["s2"]
    is_r, is_n = stable["ISNE"]["raw"]
    is_s, _ = stable["ISNE"]["s2"]

    h_pt = 428
    style = {"font.family": FONT_SANS, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(W_PT / 72.0, h_pt / 72.0), facecolor=BG)

        _txt(fig, L_PT, 21, "How Rolling Error Correction Can Help or Hurt Forecasts",
             size=12.8, color=INK, weight="bold")
        _txt(
            fig, L_PT, 37,
            "Simulated 10:00 a.m. D−1 day-ahead forecasting cutoff · Two illustrative 2025 dates (daily MAE in MW)",
            size=8.25, color=MUTED,
        )

        leg_handles = [
            Line2D([0], [0], color=INK, lw=2.2, label="Actual load"),
            Line2D([0], [0], color=SLATE, lw=1.55, ls=(0, (4.2, 2.4)), label="Baseline Ridge"),
            Line2D([0], [0], color=ULTRA, lw=2.05, label="Temperature-weighted correction (S2)"),
            Patch(facecolor=ERR_FILL, edgecolor="#C5CBD1", linewidth=0.5, label="Baseline forecast error"),
        ]
        fig.legend(
            handles=leg_handles,
            loc="upper left",
            bbox_to_anchor=((L_PT - 5) / W_PT, 1.0 - 47.5 / h_pt),
            ncol=4,
            frameon=False,
            handlelength=2.0,
            columnspacing=1.45,
            handletextpad=0.5,
            prop={"family": FONT_SANS, "size": 7.95},
        )

        col_x = {"ERCO": (52, 248), "ISNE": (308, 504)}
        _hline(fig, 71, x0_pt=L_PT, x1_pt=248, color=INK, lw=1.15)
        _hline(fig, 71, x0_pt=272, x1_pt=R_PT, color=INK, lw=1.15)

        _txt(fig, L_PT, 83.5, "Texas (ERCOT)", size=10.8, color=INK, weight="bold")
        _txt(fig, L_PT, 96.5, f"W3 daily MAE   {er_r:,.0f} → {er_s:,.0f} MW ({er_n}d)", size=7.85, color=MUTED)

        _txt(fig, 272, 83.5, "New England (ISO-NE)", size=10.8, color=INK, weight="bold")
        _txt(fig, 272, 96.5, f"W3 daily MAE   {is_r:,.0f} → {is_s:,.0f} MW ({is_n}d, no clear gain)", size=7.85, color=MUTED)

        panels = [
            ("ERCO", "2025-01-30", "A", "30 Jan 2025", 128, 232, (39500, 55000), [40000, 45000, 50000, 55000], False),
            ("ISNE", "2025-01-30", "B", "30 Jan 2025", 128, 232, (12000, 20000), [12000, 14000, 16000, 18000, 20000], False),
            ("ERCO", "2025-04-01", "C", "1 Apr 2025",  272, 376, (39000, 60500), [40000, 45000, 50000, 55000, 60000], True),
            ("ISNE", "2025-04-01", "D", "1 Apr 2025",  272, 376, (7500, 16000),  [8000, 10000, 12000, 14000, 16000], True),
        ]

        for grid, dt_str, ltr, date_label, top_pt, bot_pt, ylim, yticks, show_x in panels:
            x0_pt, x1_pt = col_x[grid]
            lbl_left = L_PT if grid == "ERCO" else 272
            d = _load_day(hr_dir, grid, dt_str)
            h_arr = d["raw"]["local_hour"].to_numpy()
            y_act = d["raw"]["y_true_mw"].to_numpy()
            y_raw = d["raw"]["y_pred_mw"].to_numpy()
            y_s2 = d["s2"]["y_pred_mw"].to_numpy()

            mae_raw = float(np.abs(y_raw - y_act).mean())
            mae_s2 = float(np.abs(y_s2 - y_act).mean())
            worsened = mae_s2 > mae_raw

            hdr_y = top_pt - 11.5
            _txt(fig, lbl_left, hdr_y, f"{ltr}  {date_label}", size=8.6, color=INK, weight="bold")
            outcome_word = "Higher error" if worsened else "Lower error"
            outcome_col = VERMILION if worsened else ULTRA
            _txt(
                fig,
                x1_pt,
                hdr_y,
                f"{outcome_word}: {mae_raw:,.0f} → {mae_s2:,.0f} MW",
                size=8.3,
                color=outcome_col,
                align="right",
                weight="bold",
            )

            ax = fig.add_axes([x0_pt / W_PT, 1.0 - bot_pt / h_pt, (x1_pt - x0_pt) / W_PT, (bot_pt - top_pt) / h_pt])
            ax.fill_between(h_arr, y_act, y_raw, color=ERR_FILL, alpha=0.82, lw=0, zorder=1)
            ax.plot(h_arr, y_raw, color=SLATE, lw=1.55, ls=(0, (4.2, 2.4)), zorder=3)
            ax.plot(
                h_arr, y_act, color=INK, lw=2.2, zorder=5,
                path_effects=[pe.Stroke(linewidth=3.3, foreground=BG), pe.Normal()],
            )
            ax.plot(
                h_arr, y_s2, color=ULTRA, lw=2.0, zorder=4,
                path_effects=[pe.Stroke(linewidth=3.1, foreground=BG), pe.Normal()],
            )

            ax.set_ylim(ylim)
            ax.set_yticks(yticks)
            _style_ax(ax, show_x=show_x)

            if grid == "ERCO":
                ax.set_ylabel("Load (MW)", fontsize=8.0, color=MUTED, fontfamily=FONT_SANS, labelpad=3.5)
            if show_x:
                tz = "Local hour (CST / CDT)" if grid == "ERCO" else "Local hour (EST / EDT)"
                ax.set_xlabel(tz, fontsize=7.95, color=MUTED, fontfamily=FONT_SANS, labelpad=4.5)

        _hline(fig, 405.5, x0_pt=L_PT, x1_pt=R_PT, color=GRID_COL, lw=0.7)
        _txt(
            fig,
            L_PT,
            416.5,
            "EIA-930 hourly demand · Examples selected after evaluation · W3 shows the mean across Jan 30–Dec 31, 2025.",
            size=7.75,
            color=MUTED,
        )

        _assert_no_text_overflow(fig)
        png_path = target_dir / "hero_rolling_correction_examples.png"
        pdf_path = target_dir / "hero_rolling_correction_examples.pdf"
        fig.savefig(png_path, dpi=450, facecolor=BG)
        fig.savefig(pdf_path, facecolor=BG)
        plt.close(fig)
        return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 0 from saved 2025 predictions.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output directory (defaults to results/station4/figures).")
    args = parser.parse_args()
    png_p, pdf_p = build_hero_figure(args.out_dir)
    print(f"Wrote {png_p} and {pdf_p}")


if __name__ == "__main__":
    main()
