"""Forecasting accuracy, scale-free MASE, peak-underforecast, and multi-seed stability metrics.

Implements the standardized evaluation suite aligned with Hyndman & Athanasopoulos [2]
and Zhaoming Zhang's literature review:
  - MAE (primary scale-preserving metric), RMSE, sMAPE, Bias
  - MASE (Mean Absolute Scaled Error using strictly in-sample training seasonal naive MAE)
  - Theil's U2 relative to Seasonal Naive (Charfeddine et al., [5])
  - Peak-Load RMSE & Peak-Hour Under-Forecast MAE (top 20% highest-demand periods)
  - Missing-target reporting (explicitly excludes unmeasured/missing raw targets!)
  - Multi-seed mean ± std aggregation for stochastic models (LSTM)
"""

from __future__ import annotations

from typing import Any

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(yt - yp)))


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Symmetric Mean Absolute Percentage Error (in percentage points, 0–200)."""
    yt, yp = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(yt) + np.abs(yp), eps)
    return float(100.0 * np.mean(2.0 * np.abs(yt - yp) / denom))


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed error (y_pred - y_true). Negative indicates under-forecasting."""
    yt, yp = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(yp - yt))


def theils_u2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_naive: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Theil's U2 = RMSE(model) / RMSE(Seasonal Naive). Values < 1.0 beat naive."""
    naive_err = rmse(y_true, y_naive)
    if naive_err < eps:
        return float("nan")
    return float(rmse(y_true, y_pred) / naive_err)


def compute_insample_seasonal_naive_mae(
    y_train_raw: np.ndarray,
    seasonal_period: int,
) -> float:
    """Compute in-sample training seasonal naive MAE for Hyndman's MASE denominator."""
    y = np.asarray(y_train_raw, dtype=float).ravel()
    m = int(seasonal_period)
    if len(y) <= m:
        raise ValueError(f"Training series length {len(y)} must exceed seasonal_period={m}.")
    diffs = np.abs(y[m:] - y[:-m])
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        raise ValueError("No finite seasonal differences in training series for MASE.")
    return float(np.mean(diffs))


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    insample_naive_mae: float,
    eps: float = 1e-12,
) -> float:
    """Mean Absolute Scaled Error (Hyndman & Koehler, 2006). Scale-free across grids."""
    if not np.isfinite(insample_naive_mae) or insample_naive_mae < eps:
        return float("nan")
    return float(mae(y_true, y_pred) / insample_naive_mae)


def peak_rmse(y_true: np.ndarray, y_pred: np.ndarray, quantile: float = 0.80) -> float:
    """RMSE restricted to the top-(1-quantile) peak-demand periods."""
    yt, yp = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    threshold = float(np.quantile(yt, quantile))
    mask = yt >= threshold
    return rmse(yt[mask], yp[mask])


def peak_underforecast_mae(y_true: np.ndarray, y_pred: np.ndarray, quantile: float = 0.80) -> float:
    """Mean under-forecast shortfall max(0, y_true - y_pred) during top-(1-quantile) peaks."""
    yt, yp = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    threshold = float(np.quantile(yt, quantile))
    mask = yt >= threshold
    return float(np.mean(np.maximum(0.0, yt[mask] - yp[mask])))


def evaluate_forecast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_naive: np.ndarray | None = None,
    insample_naive_mae: float | None = None,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standardized statistical forecasting metrics ONLY on valid raw targets."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    n_total = len(yt)
    raw_valid = np.isfinite(yt) if valid_mask is None else (
        np.asarray(valid_mask, dtype=bool).ravel() & np.isfinite(yt)
    )
    pred_valid = np.isfinite(yp)
    both_valid = raw_valid & pred_valid

    n_raw_valid = int(np.sum(raw_valid))
    n_evaluated = int(np.sum(both_valid))
    unpredicted_rate = (
        float(1.0 - n_evaluated / n_raw_valid) if n_raw_valid > 0 else float("nan")
    )

    yt_v, yp_v = yt[both_valid], yp[both_valid]
    if len(yt_v) == 0:
        raise ValueError("No valid (y_true, y_pred) pairs available for evaluation.")

    out: dict[str, float] = {
        "n_total": float(n_total),
        "n_evaluated": float(n_evaluated),
        "missing_target_rate": float(1.0 - n_raw_valid / max(n_total, 1)),
        "unpredicted_rate": unpredicted_rate,
        "mae": mae(yt_v, yp_v),
        "rmse": rmse(yt_v, yp_v),
        "smape": smape(yt_v, yp_v),
        "bias": bias(yt_v, yp_v),
        "peak_rmse": peak_rmse(yt_v, yp_v),
        "peak_underforecast_mae": peak_underforecast_mae(yt_v, yp_v),
        "mase": float("nan"),
        "theils_u2": float("nan"),
        "skill_vs_naive_mae_pct": float("nan"),
    }
    if insample_naive_mae is not None:
        out["mase"] = mase(yt_v, yp_v, insample_naive_mae)
    if y_naive is not None:
        yn_v = np.asarray(y_naive, dtype=float).ravel()[both_valid]
        out["theils_u2"] = theils_u2(yt_v, yp_v, yn_v)
        naive_mae = mae(yt_v, yn_v)
        if naive_mae > 1e-12:
            out["skill_vs_naive_mae_pct"] = float(100.0 * (1.0 - out["mae"] / naive_mae))
    return out


def aggregate_seed_metrics(seed_results: list[dict[str, float]]) -> dict[str, Any]:
    """Aggregate repeated-seed runs into mean, std, min, and max per metric."""
    if not seed_results:
        raise ValueError("seed_results cannot be empty.")
    keys = list(seed_results[0].keys())
    summary: dict[str, Any] = {"n_seeds": len(seed_results)}
    for k in keys:
        vals = np.array([r[k] for r in seed_results], dtype=float)
        summary[f"{k}_mean"] = float(np.nanmean(vals))
        summary[f"{k}_std"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary[f"{k}_min"] = float(np.nanmin(vals))
        summary[f"{k}_max"] = float(np.nanmax(vals))
    return summary
