"""Decision-Impact & Risk Layer (Scenario Extension): Cost, Carbon, Newsvendor & Conformal Intervals.

Methodological Safeguards (incorporating Peer-Review Audit):
1. Stylized U.S. Asymmetric Balancing Cost (USD) & Marginal Peaker Carbon (tCO2) are
   explicitly framed as SCENARIO SIMULATIONS (not actual utility settlement bills),
   and short sub-annual windows are NEVER extrapolated into fake full-year savings.
2. Split Conformal Prediction uses the EXACT finite-sample order statistic
   k = min(n, ceil((n + 1) * (1 - alpha))) (e.g., 82nd of 90 for alpha=0.10).
3. Both Conformal radii and Newsvendor shifts support PER-HORIZON calibration
   over 2D `(n_origins, H)` arrays, and interval evaluation explicitly separates
   per-step MARGINAL coverage from full-trajectory JOINT path coverage.
4. Calibration must use a dedicated holdout calibration split (`val_cal`) disjoint
   from both hyperparameter selection (`val_tune`) and final test evaluation (`test`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BalancingCostParams:
    """Configurable stylized scenario parameters for asymmetric balancing cost & marginal CO2."""

    under_forecast_cost_per_mwh: float = 90.0
    over_forecast_cost_per_mwh: float = 45.0
    marginal_peaker_co2_t_per_mwh: float = 0.45
    reference_peak_gw: float = 1.0

    @property
    def critical_fractile(self) -> float:
        """Supply-chain Newsvendor critical fractile q* = c_u / (c_u + c_o)."""
        return float(
            self.under_forecast_cost_per_mwh
            / (self.under_forecast_cost_per_mwh + self.over_forecast_cost_per_mwh)
        )


def evaluate_decision_impact(
    y_true_mw: np.ndarray,
    y_pred_mw: np.ndarray,
    step_hours: float = 1.0,
    params: BalancingCostParams | None = None,
    system_peak_mw: float | None = None,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Translate MW forecast errors into stylized scenario USD cost & marginal peaker CO2.

    Reports per-evaluated-hour and per-1000-MWh-demand metrics alongside total evaluated-window
    cost; avoids extrapolating short seasonal windows into misleading full-year dollar claims.
    """
    p = params or BalancingCostParams()
    yt = np.asarray(y_true_mw, dtype=float).ravel()
    yp = np.asarray(y_pred_mw, dtype=float).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    valid = np.isfinite(yt) & np.isfinite(yp)
    if valid_mask is not None:
        valid = valid & np.asarray(valid_mask, dtype=bool).ravel()

    yt, yp = yt[valid], yp[valid]
    if len(yt) == 0:
        raise ValueError("No finite observations available for decision impact evaluation.")

    under_mwh = np.maximum(0.0, yt - yp) * float(step_hours)
    over_mwh = np.maximum(0.0, yp - yt) * float(step_hours)

    under_cost_usd = float(np.sum(under_mwh) * p.under_forecast_cost_per_mwh)
    over_cost_usd = float(np.sum(over_mwh) * p.over_forecast_cost_per_mwh)
    total_cost_usd = under_cost_usd + over_cost_usd

    total_mwh_err = float(np.sum(under_mwh + over_mwh))
    under_share_pct = (
        float(100.0 * np.sum(under_mwh) / total_mwh_err) if total_mwh_err > 0 else 0.0
    )
    excess_peaker_co2_t = float(np.sum(under_mwh) * p.marginal_peaker_co2_t_per_mwh)

    evaluated_hours = float(len(yt) * step_hours)
    total_demand_mwh = float(np.sum(yt) * step_hours)
    cost_usd_per_hour = total_cost_usd / evaluated_hours
    cost_usd_per_mwh_served = total_cost_usd / max(total_demand_mwh, 1.0)
    co2_t_per_day = excess_peaker_co2_t / max(evaluated_hours / 24.0, 1e-6)

    peak_mw = float(system_peak_mw) if system_peak_mw is not None else float(np.max(yt))
    gw_scale = (p.reference_peak_gw * 1000.0) / max(peak_mw, 1.0)
    daily_cost_usd_per_gw = (cost_usd_per_hour * 24.0) * gw_scale
    daily_co2_t_per_gw = co2_t_per_day * gw_scale

    return {
        "evaluated_hours": evaluated_hours,
        "under_forecast_mwh": float(np.sum(under_mwh)),
        "over_forecast_mwh": float(np.sum(over_mwh)),
        "under_share_pct": under_share_pct,
        "total_cost_usd": total_cost_usd,
        "under_cost_usd": under_cost_usd,
        "over_cost_usd": over_cost_usd,
        "cost_usd_per_hour": cost_usd_per_hour,
        "cost_usd_per_mwh_served": cost_usd_per_mwh_served,
        "excess_peaker_co2_t": excess_peaker_co2_t,
        "daily_cost_usd_per_gw": daily_cost_usd_per_gw,
        "daily_co2_t_per_gw": daily_co2_t_per_gw,
    }


def _finite_sample_conformal_quantile(abs_err_1d: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split-conformal order statistic k = min(n, ceil((n+1)*(1-alpha)))."""
    vals = abs_err_1d[np.isfinite(abs_err_1d)]
    n = len(vals)
    if n == 0:
        raise ValueError("Cannot calibrate Conformal radius on empty calibration residuals.")
    # Guard against IEEE-754 floating representation (e.g., 91 * 0.9 = 81.9 -> ceil = 82)
    k = min(n, int(math.ceil(round((n + 1) * (1.0 - alpha), 12))))
    k = max(1, k)
    return float(np.partition(vals, k - 1)[k - 1])


def calibrate_newsvendor_shift(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    params: BalancingCostParams | None = None,
    per_horizon: bool = False,
) -> float | np.ndarray:
    """Learn optimal additive MW reserve shift STRICTLY from calibration-split residuals.

    When `per_horizon=True` and inputs have shape `(n_origins, H)`, returns an
    H-dimensional shift vector `[delta_1, ..., delta_H]` addressing horizon heteroscedasticity.
    """
    p = params or BalancingCostParams()
    yt = np.asarray(y_cal_true, dtype=float)
    yp = np.asarray(y_cal_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")

    resid = yt - yp
    if per_horizon:
        if resid.ndim != 2:
            raise ValueError("per_horizon=True requires 2D `(n_origins, H)` arrays.")
        shifts = np.empty(resid.shape[1], dtype=float)
        for h in range(resid.shape[1]):
            col = resid[:, h]
            col = col[np.isfinite(col)]
            if len(col) == 0:
                raise ValueError(f"No finite calibration residuals for horizon index {h}.")
            shifts[h] = float(np.quantile(col, p.critical_fractile))
        return shifts

    flat = resid.ravel()
    flat = flat[np.isfinite(flat)]
    if len(flat) == 0:
        raise ValueError("Cannot calibrate Newsvendor shift on empty calibration residuals.")
    return float(np.quantile(flat, p.critical_fractile))


def calibrate_conformal_radius(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    alpha: float = 0.10,
    per_horizon: bool = False,
) -> float | np.ndarray:
    """Compute exact finite-sample Split Conformal half-width(s) strictly from calibration split.

    For `n=90, alpha=0.10`, returns the exact 82nd order statistic (`ceil(91 * 0.9) = 82`).
    When `per_horizon=True` on `(n_origins, H)` arrays, returns vector `[r_1, ..., r_H]`.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")
    yt = np.asarray(y_cal_true, dtype=float)
    yp = np.asarray(y_cal_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")

    abs_err = np.abs(yt - yp)
    if per_horizon:
        if abs_err.ndim != 2:
            raise ValueError("per_horizon=True requires 2D `(n_origins, H)` arrays.")
        radii = np.empty(abs_err.shape[1], dtype=float)
        for h in range(abs_err.shape[1]):
            radii[h] = _finite_sample_conformal_quantile(abs_err[:, h], alpha=alpha)
        return radii

    return _finite_sample_conformal_quantile(abs_err.ravel(), alpha=alpha)


def evaluate_prediction_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    radius: float | np.ndarray,
    alpha: float = 0.10,
) -> dict[str, object]:
    """Evaluate marginal per-step coverage, joint path coverage (if 2D), width, and Winkler score.

    Explicitly separates marginal coverage (per hour/step) from joint trajectory coverage
    (all H steps simultaneously inside the band), as marginal 90% != joint 24h path 90%.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")

    rad = np.asarray(radius, dtype=float)
    lower = yp - rad
    upper = yp + rad
    valid = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(lower) & np.isfinite(upper)

    covered = (yt >= lower) & (yt <= upper)
    width_arr = np.broadcast_to(2.0 * rad, yt.shape)

    miss_low = np.maximum(0.0, lower - yt)
    miss_high = np.maximum(0.0, yt - upper)
    winkler_arr = width_arr + (2.0 / alpha) * (miss_low + miss_high)

    yt_v = yt[valid]
    cov_v = covered[valid]
    wid_v = width_arr[valid]
    wink_v = winkler_arr[valid]

    out: dict[str, object] = {
        "target_marginal_coverage_pct": float(100.0 * (1.0 - alpha)),
        "empirical_marginal_coverage_pct": float(100.0 * np.mean(cov_v)),
        "mean_interval_width_mw": float(np.mean(wid_v)),
        "relative_width_pct": float(100.0 * np.mean(wid_v) / max(float(np.mean(yt_v)), 1.0)),
        "winkler_score_mw": float(np.mean(wink_v)),
    }

    if yt.ndim == 2:
        # Joint trajectory coverage: fraction of valid origins where ALL valid steps are covered
        origin_has_valid = np.any(valid, axis=1)
        all_steps_covered = np.all(np.where(valid, covered, True), axis=1)[origin_has_valid]
        out["joint_path_coverage_pct"] = float(100.0 * np.mean(all_steps_covered))
        per_h_cov = []
        for h in range(yt.shape[1]):
            vh = valid[:, h]
            per_h_cov.append(float(100.0 * np.mean(covered[vh, h])) if np.any(vh) else float("nan"))
        out["per_horizon_coverage_pct"] = per_h_cov
    else:
        out["joint_path_coverage_pct"] = float("nan")

    return out


def run_asymmetry_sensitivity(
    y_true_mw: np.ndarray,
    y_pred_mw: np.ndarray,
    step_hours: float = 1.0,
    over_cost_per_mwh: float = 45.0,
    ratios: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0),
    marginal_peaker_co2_t_per_mwh: float = 0.45,
    system_peak_mw: float | None = None,
) -> list[dict[str, float]]:
    """Evaluate stylized decision cost across multiple under/over penalty asymmetry ratios."""
    results: list[dict[str, float]] = []
    for ratio in ratios:
        params = BalancingCostParams(
            under_forecast_cost_per_mwh=over_cost_per_mwh * float(ratio),
            over_forecast_cost_per_mwh=over_cost_per_mwh,
            marginal_peaker_co2_t_per_mwh=marginal_peaker_co2_t_per_mwh,
        )
        res = evaluate_decision_impact(
            y_true_mw=y_true_mw,
            y_pred_mw=y_pred_mw,
            step_hours=step_hours,
            params=params,
            system_peak_mw=system_peak_mw,
        )
        res["asymmetry_ratio"] = float(ratio)
        results.append(res)
    return results
