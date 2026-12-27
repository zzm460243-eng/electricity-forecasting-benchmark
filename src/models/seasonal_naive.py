"""Publication-delay-aware Seasonal Naive baselines for day-ahead dispatch schedules."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from src.features.pipeline import FoldFeaturePipeline, latest_causal_same_hour_indices
from src.splits.rolling_origin import DayAheadDispatchSchedule


class DayAheadSeasonalNaive:
    """Strictly causal Seasonal Naive forecaster respecting `load_avail_indices`.

    - `weekly_168`: predicts target hour using the latest observed same weekday & same
      local hour (period = 168 hours, guaranteed <= `load_avail_idx`).
    - `diurnal_24`: predicts target hour using the latest observed same local hour
      (period = 24 hours, guaranteed <= `load_avail_idx`, i.e., -24h or -48h).
    """

    def __init__(self, mode: Literal["weekly_168", "diurnal_24"] = "weekly_168") -> None:
        self.mode = mode
        self.period = 168 if mode == "weekly_168" else 24
        self.pipe_: FoldFeaturePipeline | None = None

    def fit(self, train_df: pd.DataFrame) -> "DayAheadSeasonalNaive":
        self.pipe_ = FoldFeaturePipeline(freq="h").fit(train_df)
        return self

    def predict_schedule(
        self,
        df: pd.DataFrame,
        schedule: DayAheadDispatchSchedule,
    ) -> np.ndarray:
        if self.pipe_ is None:
            raise RuntimeError("Call fit(train_df) before predict_schedule.")
        clean = self.pipe_.impute_causal_inputs(df)
        load_clean = clean["load_mw"].to_numpy(dtype=float)

        n_days, H = schedule.target_indices_2d.shape
        preds = np.empty((n_days, H), dtype=float)
        for h in range(H):
            targets_h = schedule.target_indices_2d[:, h]
            lag_idx = latest_causal_same_hour_indices(
                targets_h, schedule.load_avail_indices, period=self.period
            )
            assert np.all(lag_idx <= schedule.load_avail_indices)
            preds[:, h] = load_clean[lag_idx]
        return preds
