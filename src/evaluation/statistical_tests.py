"""Statistical inference for time-series forecast comparisons.

Implements:
1. Harvey-Leybourne-Newbold (HLN, 1997) finite-sample corrected Diebold-Mariano (DM)
   test with Bartlett/Newey-West HAC long-run variance (guaranteed non-negative).
2. Paired Moving-Block Bootstrap confidence intervals (default 7-day contiguous blocks)
   for daily or origin-level paired error / economic-loss differentials.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _newey_west_mean_variance(d: np.ndarray, max_lag: int) -> float:
    """Bartlett-weighted HAC variance estimator of sample mean bar(d)."""
    T = len(d)
    d_centered = d - np.mean(d)
    gamma_0 = float(np.dot(d_centered, d_centered) / T)
    long_run = gamma_0
    lag_cap = min(max(0, int(max_lag)), T - 1)
    for k in range(1, lag_cap + 1):
        weight = 1.0 - k / (lag_cap + 1.0)
        gamma_k = float(np.dot(d_centered[k:], d_centered[:-k]) / T)
        long_run += 2.0 * weight * gamma_k
    return max(0.0, long_run / T)


def diebold_mariano_test(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    horizon_lag: int = 1,
    hac_max_lag: int | None = None,
) -> dict[str, float]:
    """Two-sided HLN-corrected Diebold-Mariano test on paired loss series (loss_a - loss_b).

    Negative `mean_diff` and `dm_stat` indicate Model A achieves lower loss than Model B.

    Args:
        loss_a: 1D chronological loss series for Model A (e.g., daily MAE, MSE, or USD cost).
        loss_b: 1D chronological loss series for Model B on identical valid timestamps.
        horizon_lag: Forecast horizon parameter `h` for HLN finite-sample adjustment (>= 1).
        hac_max_lag: Newey-West Bartlett lag truncation. Defaults to `max(horizon_lag - 1, 0)`.
    """
    la = np.asarray(loss_a, dtype=float).ravel()
    lb = np.asarray(loss_b, dtype=float).ravel()
    if la.shape != lb.shape:
        raise ValueError(f"Shape mismatch: loss_a {la.shape} vs loss_b {lb.shape}")

    valid = np.isfinite(la) & np.isfinite(lb)
    d = la[valid] - lb[valid]
    T = len(d)
    if T < 5:
        raise ValueError(f"At least 5 valid paired observations required for DM test; got {T}.")

    h = max(1, int(horizon_lag))
    max_lag = max(0, h - 1) if hac_max_lag is None else max(0, int(hac_max_lag))

    mean_diff = float(np.mean(d))
    var_mean = _newey_west_mean_variance(d, max_lag=max_lag)
    if var_mean <= 1e-18:
        return {
            "n_obs": float(T),
            "mean_diff": mean_diff,
            "dm_stat": 0.0,
            "hln_dm_stat": 0.0,
            "p_value": 1.0,
        }

    dm_raw = mean_diff / float(np.sqrt(var_mean))
    # Harvey-Leybourne-Newbold (1997) finite-sample adjustment
    hln_factor_sq = (T + 1.0 - 2.0 * h + (h * (h - 1.0)) / T) / T
    hln_stat = dm_raw * float(np.sqrt(max(hln_factor_sq, 1e-6)))
    p_val = float(2.0 * stats.t.sf(abs(hln_stat), df=T - 1))

    return {
        "n_obs": float(T),
        "mean_diff": mean_diff,
        "dm_stat": float(dm_raw),
        "hln_dm_stat": float(hln_stat),
        "p_value": p_val,
    }


def paired_block_bootstrap_ci(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    block_size: int = 7,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired Moving-Block Bootstrap CI for mean(loss_a - loss_b).

    Preserves short-term serial correlation (e.g., 7-day synoptic weather episodes)
    when constructing confidence intervals for paired model differences.
    """
    la = np.asarray(loss_a, dtype=float).ravel()
    lb = np.asarray(loss_b, dtype=float).ravel()
    if la.shape != lb.shape:
        raise ValueError(f"Shape mismatch: loss_a {la.shape} vs loss_b {lb.shape}")

    valid = np.isfinite(la) & np.isfinite(lb)
    d = la[valid] - lb[valid]
    T = len(d)
    if T < 2:
        raise ValueError("Need at least 2 valid paired observations for block bootstrap.")

    b = max(1, min(int(block_size), T))
    n_starts = T - b + 1
    n_blocks = int(np.ceil(T / b))

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_starts, size=(n_boot, n_blocks))
    offsets = np.arange(b)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :T]
    boot_means = np.mean(d[idx], axis=1)

    mean_diff = float(np.mean(d))
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    # Two-sided bootstrap p-value testing H0: E[d] == 0 via centered distribution
    centered = boot_means - mean_diff
    p_boot = float((np.sum(np.abs(centered) >= abs(mean_diff)) + 1.0) / (n_boot + 1.0))

    return {
        "n_obs": float(T),
        "block_size": float(b),
        "n_boot": float(n_boot),
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_boot": p_boot,
    }


def holm_bonferroni_adjust(
    p_values: list[float] | np.ndarray,
    alpha: float = 0.05,
) -> dict[str, np.ndarray]:
    """Holm-Bonferroni step-down FWER adjustment strictly on unrounded raw float64 p-values.

    Given m hypotheses with raw p-values p_1, ..., p_m sorted as p_(1) <= ... <= p_(m):
      p_holm_(j) = min(1.0, max_{k <= j} [ (m - k + 1) * p_(k) ])
      reject_(j) iff p_holm_(j) <= alpha (equivalent to step-down stopping at first p_(k) > alpha / (m - k + 1)).
    Note: Non-rejection (p_holm > alpha) MUST NEVER be interpreted as statistical equivalence.
    """
    p_arr = np.asarray(p_values, dtype=np.float64).ravel()
    m = len(p_arr)
    if m == 0:
        raise ValueError("holm_bonferroni_adjust requires at least 1 p-value.")
    if np.any(~np.isfinite(p_arr)) or np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise ValueError(f"All p-values must be finite and in [0, 1]; got {p_arr}.")

    order = np.argsort(p_arr, kind="mergesort")
    sorted_p = p_arr[order]
    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    raw_scaled = sorted_p * multipliers
    # Step-down cumulative maximum enforces monotonicity p_holm_(1) <= ... <= p_holm_(m) <= 1.0
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(raw_scaled))

    p_holm = np.empty(m, dtype=np.float64)
    p_holm[order] = adj_sorted
    reject = p_holm <= float(alpha)

    rank_out = np.empty(m, dtype=int)
    rank_out[order] = np.arange(1, m + 1, dtype=int)

    return {
        "p_raw": p_arr,
        "p_holm": p_holm,
        "reject_h0": reject,
        "step_rank": rank_out,
    }
