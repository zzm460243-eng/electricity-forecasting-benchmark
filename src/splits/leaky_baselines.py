"""Intentionally leaky split & scaling utilities — STRICTLY for Experiment 1 (Leakage Audit).

WARNING: Never use functions in this module for valid model evaluation.
They deliberately reproduce two widespread methodological flaws identified in
the electricity forecasting literature:
  1. Non-chronological random shuffle split (destroying temporal dependence).
  2. Global normalization before train/test splitting (leaking future mean/std).
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


def leaky_random_shuffle_indices(
    n_samples: int,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return randomly shuffled train/test indices (TEMPORAL LEAKAGE)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n_samples)
    rng.shuffle(idx)
    n_test = max(1, int(round(n_samples * test_ratio)))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return train_idx, test_idx


def leaky_global_scale(values: np.ndarray) -> tuple[np.ndarray, StandardScaler]:
    """Fit a StandardScaler across the ENTIRE series including future test periods (SCALING LEAKAGE)."""
    arr = np.asarray(values, dtype=float)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr.reshape(-1, 1)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(arr)
    if was_1d:
        scaled = scaled.ravel()
    return scaled, scaler
