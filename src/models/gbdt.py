"""Direct 24-Step Histogram Gradient-Boosted Decision Trees (LightGBM-equivalent) with Symmetric Tuning.

Implements modern tabular tree-ensemble forecasting under the exact same fold-isolated
feature pipeline and `K = 12` hyperparameter search budget used for regularized linear
and neural comparators.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor

from src.evaluation.metrics import mae
from src.features.pipeline import (
    AuxWeatherMode,
    FoldFeaturePipeline,
    LoadHistoryMode,
    WeatherFeatureSpec,
    WeatherInfoMode,
)
from src.splits.rolling_origin import DayAheadDispatchSchedule

# 12 diverse, domain-standard GBDT hyperparameter configurations (symmetric K=12 budget)
HISTGB_CANDIDATES_12: tuple[dict[str, Any], ...] = (
    {"loss": "absolute_error", "max_leaf_nodes": 15, "learning_rate": 0.05, "min_samples_leaf": 20, "l2_regularization": 1.0, "max_iter": 200},
    {"loss": "absolute_error", "max_leaf_nodes": 31, "learning_rate": 0.05, "min_samples_leaf": 20, "l2_regularization": 1.0, "max_iter": 200},
    {"loss": "absolute_error", "max_leaf_nodes": 63, "learning_rate": 0.03, "min_samples_leaf": 25, "l2_regularization": 2.0, "max_iter": 250},
    {"loss": "absolute_error", "max_leaf_nodes": 15, "learning_rate": 0.08, "min_samples_leaf": 15, "l2_regularization": 0.5, "max_iter": 150},
    {"loss": "absolute_error", "max_leaf_nodes": 31, "learning_rate": 0.03, "min_samples_leaf": 30, "l2_regularization": 5.0, "max_iter": 250},
    {"loss": "absolute_error", "max_leaf_nodes": 23, "learning_rate": 0.05, "min_samples_leaf": 12, "l2_regularization": 0.1, "max_iter": 200},
    {"loss": "squared_error", "max_leaf_nodes": 15, "learning_rate": 0.05, "min_samples_leaf": 20, "l2_regularization": 1.0, "max_iter": 200},
    {"loss": "squared_error", "max_leaf_nodes": 31, "learning_rate": 0.05, "min_samples_leaf": 20, "l2_regularization": 1.0, "max_iter": 200},
    {"loss": "squared_error", "max_leaf_nodes": 63, "learning_rate": 0.03, "min_samples_leaf": 25, "l2_regularization": 2.0, "max_iter": 250},
    {"loss": "squared_error", "max_leaf_nodes": 15, "learning_rate": 0.08, "min_samples_leaf": 15, "l2_regularization": 0.5, "max_iter": 150},
    {"loss": "squared_error", "max_leaf_nodes": 31, "learning_rate": 0.03, "min_samples_leaf": 30, "l2_regularization": 5.0, "max_iter": 250},
    {"loss": "squared_error", "max_leaf_nodes": 23, "learning_rate": 0.05, "min_samples_leaf": 12, "l2_regularization": 0.1, "max_iter": 200},
)


@dataclass
class GBDTTuningResult:
    best_trial_idx: int
    best_params: dict[str, Any]
    val_mae_by_trial: dict[int, float]
    n_trials: int
    tuning_time_sec: float


class DirectHistGBForecaster:
    """Horizon-wise direct multi-step Histogram Gradient Boosting forecaster."""

    def __init__(
        self,
        gbdt_params: dict[str, Any] | None = None,
        include_calendar: bool = True,
        weather_info_mode: WeatherInfoMode | str = WeatherInfoMode.NONE,
        aux_weather_mode: AuxWeatherMode | str = AuxWeatherMode.AUTO,
        weather_feature_spec: WeatherFeatureSpec | str = WeatherFeatureSpec.NONE,
        load_history_mode: LoadHistoryMode | str = LoadHistoryMode.COMPACT_ALIGNED,
        hdd_base_temp_c: float = 18.0,
        cdd_base_temp_c: float = 22.0,
        nwp_delivery_lag_hours: int = 5,
        seed: int = 42,
    ) -> None:
        self.gbdt_params = dict(gbdt_params or HISTGB_CANDIDATES_12[1])
        self.include_calendar = bool(include_calendar)
        self.weather_info_mode = WeatherInfoMode(weather_info_mode)
        self.aux_weather_mode = AuxWeatherMode(aux_weather_mode)
        self.weather_feature_spec = WeatherFeatureSpec(weather_feature_spec)
        self.load_history_mode = LoadHistoryMode(load_history_mode)
        self.hdd_base_temp_c = float(hdd_base_temp_c)
        self.cdd_base_temp_c = float(cdd_base_temp_c)
        self.nwp_delivery_lag_hours = int(nwp_delivery_lag_hours)
        self.seed = int(seed)

        self.pipelines_: list[FoldFeaturePipeline] = []
        self.estimators_: list[HistGradientBoostingRegressor] = []
        self.feature_names_: list[str] = []
        self.fit_time_sec_: float = 0.0

    def _make_pipeline(self) -> FoldFeaturePipeline:
        return FoldFeaturePipeline(
            freq="h",
            include_calendar=self.include_calendar,
            weather_info_mode=self.weather_info_mode,
            aux_weather_mode=self.aux_weather_mode,
            weather_feature_spec=self.weather_feature_spec,
            load_history_mode=self.load_history_mode,
            hdd_base_temp_c=self.hdd_base_temp_c,
            cdd_base_temp_c=self.cdd_base_temp_c,
            nwp_delivery_lag_hours=self.nwp_delivery_lag_hours,
            seed=self.seed,
        )

    def _make_estimator(self) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            early_stopping=False,
            random_state=self.seed,
            **self.gbdt_params,
        )

    def fit(
        self,
        df: pd.DataFrame,
        train_schedule: DayAheadDispatchSchedule,
    ) -> "DirectHistGBForecaster":
        t0 = time.perf_counter()
        max_train_row = int(train_schedule.target_indices_2d.max()) + 1
        train_history_df = df.iloc[:max_train_row]

        H = train_schedule.target_indices_2d.shape[1]
        self.pipelines_ = []
        self.estimators_ = []

        for h in range(H):
            pipe = self._make_pipeline().fit(train_history_df)
            mat = pipe.build_dispatch_step_xy(
                df=df,
                load_avail_indices=train_schedule.load_avail_indices,
                dispatch_indices=train_schedule.dispatch_indices,
                target_indices=train_schedule.target_indices_2d[:, h],
                horizon_step=h + 1,
            )
            valid = mat.y_valid_mask
            est = self._make_estimator()
            est.fit(mat.X[valid], mat.y_raw[valid])

            self.pipelines_.append(pipe)
            self.estimators_.append(est)
            if h == 0:
                self.feature_names_ = list(mat.feature_names)

        self.fit_time_sec_ = time.perf_counter() - t0
        return self

    def predict_schedule(
        self,
        df: pd.DataFrame,
        schedule: DayAheadDispatchSchedule,
    ) -> tuple[np.ndarray, float]:
        if not self.estimators_:
            raise RuntimeError("Forecaster must be fitted before predict_schedule.")
        t0 = time.perf_counter()
        n_days, H = schedule.target_indices_2d.shape
        preds = np.empty((n_days, H), dtype=float)

        for h in range(H):
            pipe = self.pipelines_[h]
            est = self.estimators_[h]
            mat = pipe.build_dispatch_step_xy(
                df=df,
                load_avail_indices=schedule.load_avail_indices,
                dispatch_indices=schedule.dispatch_indices,
                target_indices=schedule.target_indices_2d[:, h],
                horizon_step=h + 1,
            )
            preds[:, h] = est.predict(mat.X)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return preds, elapsed_ms / max(n_days, 1)


def _eval_histgb_candidate(
    t_idx: int,
    params: dict[str, Any],
    X_tr_list: list[np.ndarray],
    y_tr_list: list[np.ndarray],
    X_va_list: list[np.ndarray],
    y_va_raw: np.ndarray,
    valid_va_mask: np.ndarray,
    seed: int,
) -> tuple[int, float, float]:
    t_start = time.perf_counter()
    H = len(X_tr_list)
    preds_va = np.empty_like(y_va_raw)
    for h in range(H):
        est = HistGradientBoostingRegressor(
            early_stopping=False, random_state=seed, **params
        )
        est.fit(X_tr_list[h], y_tr_list[h])
        preds_va[:, h] = est.predict(X_va_list[h])
    score = round(mae(y_va_raw[valid_va_mask], preds_va[valid_va_mask]), 4)
    return t_idx, score, time.perf_counter() - t_start


def tune_histgb_forecaster(
    df: pd.DataFrame,
    train_schedule: DayAheadDispatchSchedule,
    tune_schedule: DayAheadDispatchSchedule,
    n_trials: int = 12,
    n_jobs: int = 6,
    **model_kwargs: Any,
) -> GBDTTuningResult:
    """Symmetrically evaluate `n_trials` GBDT configurations on `train_schedule -> tune_schedule`."""
    t_prep = time.perf_counter()
    candidates = HISTGB_CANDIDATES_12[:n_trials]

    max_train_row = int(train_schedule.target_indices_2d.max()) + 1
    train_history_df = df.iloc[:max_train_row]
    H = train_schedule.target_indices_2d.shape[1]

    X_tr_list, y_tr_list, X_va_list = [], [], []
    y_va_raw = df["load_mw"].to_numpy(dtype=float)[tune_schedule.target_indices_2d]
    valid_va_mask = np.isfinite(y_va_raw)

    proto = DirectHistGBForecaster(**model_kwargs)
    for h in range(H):
        pipe = proto._make_pipeline().fit(train_history_df)
        m_tr = pipe.build_dispatch_step_xy(
            df, train_schedule.load_avail_indices, train_schedule.dispatch_indices,
            train_schedule.target_indices_2d[:, h], horizon_step=h + 1,
        )
        v_tr = m_tr.y_valid_mask
        X_tr_list.append(m_tr.X[v_tr])
        y_tr_list.append(m_tr.y_raw[v_tr])

        m_va = pipe.build_dispatch_step_xy(
            df, tune_schedule.load_avail_indices, tune_schedule.dispatch_indices,
            tune_schedule.target_indices_2d[:, h], horizon_step=h + 1,
        )
        X_va_list.append(m_va.X)
    prep_sec = time.perf_counter() - t_prep

    seed = int(model_kwargs.get("seed", 42))
    results = Parallel(n_jobs=n_jobs)(
        delayed(_eval_histgb_candidate)(
            t_idx, params, X_tr_list, y_tr_list, X_va_list, y_va_raw, valid_va_mask, seed
        )
        for t_idx, params in enumerate(candidates)
    )
    val_mae_by_trial = {t_idx: sc for t_idx, sc, _ in results}
    total_cpu_sec = prep_sec + sum(dt for _, _, dt in results)

    best_idx = min(val_mae_by_trial, key=val_mae_by_trial.get)
    return GBDTTuningResult(
        best_trial_idx=int(best_idx),
        best_params=dict(candidates[best_idx]),
        val_mae_by_trial=val_mae_by_trial,
        n_trials=len(candidates),
        tuning_time_sec=total_cpu_sec,
    )
