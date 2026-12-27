"""Direct 24-Step Regularized Dynamic Regression (Ridge & LASSO) with Symmetric Tuning.

Trains one regularized linear estimator per forecast horizon step `h = 1..H`,
strictly excluding any missing raw targets (`y_valid_mask == False`) and fitting
all scalers/splines exclusively inside the training schedule slice.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import mae
from src.features.pipeline import (
    AuxWeatherMode,
    FoldFeaturePipeline,
    LoadHistoryMode,
    WeatherFeatureSpec,
    WeatherInfoMode,
    latest_causal_same_hour_indices,
)
from src.splits.rolling_origin import DayAheadDispatchSchedule


@dataclass
class TuningResult:
    best_alpha: float
    val_mae_by_alpha: dict[float, float]
    n_trials: int
    tuning_time_sec: float


class DirectRegularizedForecaster:
    """Horizon-wise direct multi-step Ridge or LASSO forecaster."""

    def __init__(
        self,
        penalty: Literal["ridge", "lasso"] = "ridge",
        alpha: float = 10.0,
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
        self.penalty = penalty
        self.alpha = float(alpha)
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
        self.estimators_: list[Any] = []
        self.feature_names_: list[str] = []
        self.fit_time_sec_: float = 0.0

    def _make_estimator(self) -> Any:
        if self.penalty == "ridge":
            return Ridge(alpha=self.alpha, random_state=self.seed)
        if self.penalty == "lasso":
            return Lasso(alpha=self.alpha, max_iter=4000, tol=1e-3, random_state=self.seed)
        raise ValueError(f"Unsupported penalty: {self.penalty}")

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

    def fit(
        self,
        df: pd.DataFrame,
        train_schedule: DayAheadDispatchSchedule,
    ) -> "DirectRegularizedForecaster":
        """Fit H horizon-specific pipelines and regularized models strictly on train_schedule."""
        t0 = time.perf_counter()
        # Strict causal history slice up to the end of train_schedule targets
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
            X_tr = pipe.fit_transform_features(mat.X[valid])
            # Scale target to unit variance during estimation (eliminates LASSO coordinate-descent
            # ill-conditioning on 50,000 MW grid loads while keeping Ridge solution exact!)
            y_tr_sc = pipe.scale_target(mat.y_raw[valid])

            est = self._make_estimator()
            est.fit(X_tr, y_tr_sc)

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
        """Return `(preds_2d, latency_ms_per_origin)` for `schedule`."""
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
            X_sc = pipe.transform_features(mat.X)
            preds[:, h] = pipe.inverse_scale_target(est.predict(X_sc))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return preds, elapsed_ms / max(n_days, 1)


def tune_regularized_forecaster(
    df: pd.DataFrame,
    train_schedule: DayAheadDispatchSchedule,
    tune_schedule: DayAheadDispatchSchedule,
    penalty: Literal["ridge", "lasso"] = "ridge",
    n_trials: int = 12,
    **model_kwargs: Any,
) -> TuningResult:
    """Symmetrically search `n_trials` alpha candidates on `train_schedule -> tune_schedule`.

    Optimization speedup without ANY leakage: builds the unscaled `(X_train, X_tune)` feature
    matrices ONCE per horizon (fitted strictly on `train_schedule`), then evaluates all
    `n_trials` regularization strengths identically!
    """
    t0 = time.perf_counter()
    if penalty == "ridge":
        alphas = np.logspace(-2, 4, n_trials)
    else:
        # On unit-variance scaled target y, L1 alpha in [1e-4, 1e-1] spans dense -> sparse cleanly
        alphas = np.logspace(-4, -0.5, n_trials)

    max_train_row = int(train_schedule.target_indices_2d.max()) + 1
    train_history_df = df.iloc[:max_train_row]
    H = train_schedule.target_indices_2d.shape[1]

    # Pre-extract fold-isolated scaled features & scaled targets once across H horizons
    X_tr_list, y_tr_sc_list, X_va_list, pipes_list = [], [], [], []
    y_va_raw = df["load_mw"].to_numpy(dtype=float)[tune_schedule.target_indices_2d]
    valid_va_mask = np.isfinite(y_va_raw)

    proto = DirectRegularizedForecaster(penalty=penalty, alpha=1.0, **model_kwargs)
    for h in range(H):
        pipe = proto._make_pipeline().fit(train_history_df)
        m_tr = pipe.build_dispatch_step_xy(
            df,
            train_schedule.load_avail_indices,
            train_schedule.dispatch_indices,
            train_schedule.target_indices_2d[:, h],
            horizon_step=h + 1,
        )
        v_tr = m_tr.y_valid_mask
        X_tr_list.append(pipe.fit_transform_features(m_tr.X[v_tr]))
        y_tr_sc_list.append(pipe.scale_target(m_tr.y_raw[v_tr]))
        pipes_list.append(pipe)

        m_va = pipe.build_dispatch_step_xy(
            df,
            tune_schedule.load_avail_indices,
            tune_schedule.dispatch_indices,
            tune_schedule.target_indices_2d[:, h],
            horizon_step=h + 1,
        )
        X_va_list.append(pipe.transform_features(m_va.X))

    val_mae_by_alpha: dict[float, float] = {}
    seed = int(model_kwargs.get("seed", 42))
    for a in alphas:
        preds_va = np.empty_like(y_va_raw)
        for h in range(H):
            if penalty == "ridge":
                est = Ridge(alpha=float(a), random_state=seed)
            else:
                est = Lasso(alpha=float(a), max_iter=4000, tol=1e-3, random_state=seed)
            est.fit(X_tr_list[h], y_tr_sc_list[h])
            preds_va[:, h] = pipes_list[h].inverse_scale_target(est.predict(X_va_list[h]))
        val_mae_by_alpha[round(float(a), 6)] = mae(
            y_va_raw[valid_va_mask], preds_va[valid_va_mask]
        )

    best_alpha = min(val_mae_by_alpha, key=val_mae_by_alpha.get)
    return TuningResult(
        best_alpha=float(best_alpha),
        val_mae_by_alpha=val_mae_by_alpha,
        n_trials=n_trials,
        tuning_time_sec=time.perf_counter() - t0,
    )


class DirectDifferencedRidgeForecaster:
    """Lightweight causal anchor-differenced Ridge forecaster: predicts `y_{D,h} - y_{anc(D,h)}`.

    Anchors each target hour `h` to the latest causal same-hour load observation
    `anc(D, h) <= load_avail_idx` (`D-1` for `h=00..07`, `D-2` for `h=08..23`) and
    regresses the load change on strictly causal differences in dispatch-valid GFS
    temperature basis functions, calendar indicators, and recent load momentum.
    """

    def __init__(
        self,
        alpha: float = 10.0,
        include_calendar: bool = True,
        weather_info_mode: WeatherInfoMode | str = WeatherInfoMode.ARCHIVED_FORECAST_GFS,
        weather_feature_spec: WeatherFeatureSpec | str = WeatherFeatureSpec.QUADRATIC,
        hdd_base_temp_c: float = 18.0,
        cdd_base_temp_c: float = 22.0,
        nwp_delivery_lag_hours: int = 5,
        seed: int = 42,
    ) -> None:
        self.alpha = float(alpha)
        self.include_calendar = bool(include_calendar)
        self.weather_info_mode = WeatherInfoMode(weather_info_mode)
        self.weather_feature_spec = WeatherFeatureSpec(weather_feature_spec)
        self.hdd_base_temp_c = float(hdd_base_temp_c)
        self.cdd_base_temp_c = float(cdd_base_temp_c)
        self.nwp_delivery_lag_hours = int(nwp_delivery_lag_hours)
        self.seed = int(seed)

        self.base_pipe_: FoldFeaturePipeline | None = None
        self.x_scalers_: list[StandardScaler] = []
        self.estimators_: list[Ridge] = []
        self.feature_names_: list[str] = []
        self.fit_time_sec_: float = 0.0
        self.n_effective_train_days_: int = 0

    def _make_base_pipeline(self) -> FoldFeaturePipeline:
        return FoldFeaturePipeline(
            freq="h",
            include_calendar=self.include_calendar,
            weather_info_mode=self.weather_info_mode,
            aux_weather_mode=AuxWeatherMode.NONE,
            weather_feature_spec=self.weather_feature_spec,
            hdd_base_temp_c=self.hdd_base_temp_c,
            cdd_base_temp_c=self.cdd_base_temp_c,
            nwp_delivery_lag_hours=self.nwp_delivery_lag_hours,
            seed=self.seed,
        )

    def _encode_temp_basis(self, pipe: FoldFeaturePipeline, temp_c: np.ndarray) -> tuple[np.ndarray, list[str]]:
        spec = self.weather_feature_spec
        if spec == WeatherFeatureSpec.RAW_LINEAR:
            return temp_c.reshape(-1, 1), ["d_temp_c"]
        if spec == WeatherFeatureSpec.QUADRATIC:
            return np.column_stack([temp_c, temp_c ** 2]), ["d_temp_c", "d_temp_c_sq"]
        if spec == WeatherFeatureSpec.SPLINE:
            if pipe.temp_spline_ is None:
                raise RuntimeError("Spline transformer was not fitted.")
            n_out = int(pipe.temp_spline_.n_features_out_)
            sp = np.full((len(temp_c), n_out), np.nan, dtype=float)
            fin = np.isfinite(temp_c)
            if np.any(fin):
                sp[fin] = pipe.temp_spline_.transform(temp_c[fin].reshape(-1, 1))
            return sp, [f"d_temp_spline_{j}" for j in range(n_out)]
        if spec in (WeatherFeatureSpec.PHYSICAL_HDD_CDD, WeatherFeatureSpec.PHYSICAL_HDD_CDD_INTERACT):
            hdd = np.maximum(0.0, self.hdd_base_temp_c - temp_c)
            cdd = np.maximum(0.0, temp_c - self.cdd_base_temp_c)
            return np.column_stack([hdd, cdd]), ["d_hdd", "d_cdd"]
        return np.empty((len(temp_c), 0), dtype=float), []

    def _build_step_diff_xy(
        self,
        df: pd.DataFrame,
        clean: pd.DataFrame,
        pipe: FoldFeaturePipeline,
        avail: np.ndarray,
        disp: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        if np.any(avail > disp) or np.any(disp >= targets):
            raise ValueError("Temporal violation: must satisfy load_avail <= dispatch < target.")

        load_clean = clean["load_mw"].to_numpy(dtype=float)
        y_raw = df["load_mw"].to_numpy(dtype=float)[targets]
        anc = latest_causal_same_hour_indices(targets, avail, period=24)
        anc_prev2d = anc - 24
        anc_prev1w = latest_causal_same_hour_indices(targets, avail, period=168)
        assert np.all(anc <= avail) and np.all(anc_prev2d >= 0) and np.all(anc_prev1w >= 0)
        y_anc = load_clean[anc]

        cols: list[np.ndarray] = [
            y_anc - load_clean[anc_prev2d],
            y_anc - load_clean[anc_prev1w],
            load_clean[avail] - load_clean[avail - 24],
            load_clean[avail] - load_clean[avail - 168],
        ]
        names: list[str] = [
            "d_load_anc_vs_prev2d",
            "d_load_anc_vs_prev1w",
            "d_load_avail_vs_24h",
            "d_load_avail_vs_168h",
        ]

        if self.include_calendar:
            dow = clean["local_dayofweek"].to_numpy(dtype=float)
            wknd = clean["is_weekend"].to_numpy(dtype=float)
            hol = clean["is_holiday"].to_numpy(dtype=float)
            cols.extend(
                [
                    wknd[targets] - wknd[anc],
                    hol[targets] - hol[anc],
                    np.sin(2.0 * np.pi * dow[targets] / 7.0) - np.sin(2.0 * np.pi * dow[anc] / 7.0),
                    np.cos(2.0 * np.pi * dow[targets] / 7.0) - np.cos(2.0 * np.pi * dow[anc] / 7.0),
                ]
            )
            names.extend(["d_is_weekend", "d_is_holiday", "d_dow_sin", "d_dow_cos"])

        if self.weather_info_mode == WeatherInfoMode.ARCHIVED_FORECAST_GFS and self.weather_feature_spec != WeatherFeatureSpec.NONE:
            lead_h = targets - disp
            use_d1 = lead_h <= (24 - self.nwp_delivery_lag_hours)
            d1_arr = df["fcst_temp_d1_c"].to_numpy(dtype=float)
            d2_arr = df["fcst_temp_d2_c"].to_numpy(dtype=float)
            t_targ = np.where(use_d1, d1_arr[targets], d2_arr[targets])
            # Anchor archived previous_day1 forecast was issued strictly prior to anchor day (<= D-2)
            t_anc = d1_arr[anc].copy()
            # Causal fallback to previous_day2 at anchor if d1 missing
            miss_anc = ~np.isfinite(t_anc)
            if np.any(miss_anc):
                t_anc[miss_anc] = d2_arr[anc[miss_anc]]
            b_targ, b_names = self._encode_temp_basis(pipe, t_targ)
            b_anc, _ = self._encode_temp_basis(pipe, t_anc)
            diff_b = b_targ - b_anc
            for j, nm in enumerate(b_names):
                cols.append(diff_b[:, j])
                names.append(nm)

        X = np.column_stack(cols).astype(float)
        valid_mask = np.isfinite(y_raw) & np.isfinite(y_anc) & np.all(np.isfinite(X), axis=1)
        return X, y_raw, y_anc, valid_mask, names

    def fit(
        self,
        df: pd.DataFrame,
        train_schedule: DayAheadDispatchSchedule,
    ) -> "DirectDifferencedRidgeForecaster":
        t0 = time.perf_counter()
        max_train_row = int(train_schedule.target_indices_2d.max()) + 1
        self.base_pipe_ = self._make_base_pipeline().fit(df.iloc[:max_train_row])
        clean = self.base_pipe_.impute_causal_inputs(df)

        H = train_schedule.target_indices_2d.shape[1]
        self.x_scalers_ = []
        self.estimators_ = []
        eff_counts: list[int] = []

        for h in range(H):
            X_tr, y_raw, y_anc, valid, names = self._build_step_diff_xy(
                df,
                clean,
                self.base_pipe_,
                train_schedule.load_avail_indices,
                train_schedule.dispatch_indices,
                train_schedule.target_indices_2d[:, h],
            )
            eff_counts.append(int(np.sum(valid)))
            sc = StandardScaler().fit(X_tr[valid])
            est = Ridge(alpha=self.alpha, random_state=self.seed).fit(
                sc.transform(X_tr[valid]), y_raw[valid] - y_anc[valid]
            )
            self.x_scalers_.append(sc)
            self.estimators_.append(est)
            if h == 0:
                self.feature_names_ = names

        self.n_effective_train_days_ = int(min(eff_counts)) if eff_counts else 0
        self.fit_time_sec_ = time.perf_counter() - t0
        return self

    def predict_schedule(
        self,
        df: pd.DataFrame,
        schedule: DayAheadDispatchSchedule,
    ) -> tuple[np.ndarray, float]:
        if not self.estimators_ or self.base_pipe_ is None:
            raise RuntimeError("Differenced Ridge forecaster must be fitted before predict_schedule.")
        t0 = time.perf_counter()
        clean = self.base_pipe_.impute_causal_inputs(df)
        n_days, H = schedule.target_indices_2d.shape
        preds = np.empty((n_days, H), dtype=float)

        for h in range(H):
            X_ev, _, y_anc, _, _ = self._build_step_diff_xy(
                df,
                clean,
                self.base_pipe_,
                schedule.load_avail_indices,
                schedule.dispatch_indices,
                schedule.target_indices_2d[:, h],
            )
            X_ev_clean = np.nan_to_num(X_ev, nan=0.0)
            preds[:, h] = y_anc + self.estimators_[h].predict(self.x_scalers_[h].transform(X_ev_clean))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return preds, elapsed_ms / max(n_days, 1)


def tune_differenced_ridge_forecaster(
    df: pd.DataFrame,
    train_schedule: DayAheadDispatchSchedule,
    tune_schedule: DayAheadDispatchSchedule,
    n_trials: int = 12,
    **model_kwargs: Any,
) -> TuningResult:
    """Symmetrically evaluate `n_trials` Ridge alphas for `DirectDifferencedRidgeForecaster`."""
    t0 = time.perf_counter()
    alphas = np.logspace(-2, 4, n_trials)

    max_train_row = int(train_schedule.target_indices_2d.max()) + 1
    proto = DirectDifferencedRidgeForecaster(alpha=1.0, **model_kwargs)
    base_pipe = proto._make_base_pipeline().fit(df.iloc[:max_train_row])
    clean = base_pipe.impute_causal_inputs(df)

    H = train_schedule.target_indices_2d.shape[1]
    X_tr_list, dy_tr_list, X_va_list, y_anc_va_list = [], [], [], []
    y_va_raw = df["load_mw"].to_numpy(dtype=float)[tune_schedule.target_indices_2d]
    valid_va_mask = np.isfinite(y_va_raw)

    for h in range(H):
        X_tr, y_raw_tr, y_anc_tr, v_tr, _ = proto._build_step_diff_xy(
            df, clean, base_pipe,
            train_schedule.load_avail_indices, train_schedule.dispatch_indices,
            train_schedule.target_indices_2d[:, h],
        )
        sc = StandardScaler().fit(X_tr[v_tr])
        X_tr_list.append(sc.transform(X_tr[v_tr]))
        dy_tr_list.append(y_raw_tr[v_tr] - y_anc_tr[v_tr])

        X_va, _, y_anc_va, _, _ = proto._build_step_diff_xy(
            df, clean, base_pipe,
            tune_schedule.load_avail_indices, tune_schedule.dispatch_indices,
            tune_schedule.target_indices_2d[:, h],
        )
        X_va_list.append(sc.transform(np.nan_to_num(X_va, nan=0.0)))
        y_anc_va_list.append(y_anc_va)

    seed = int(model_kwargs.get("seed", 42))
    val_mae_by_alpha: dict[float, float] = {}
    for a in alphas:
        preds_va = np.empty_like(y_va_raw)
        for h in range(H):
            est = Ridge(alpha=float(a), random_state=seed).fit(X_tr_list[h], dy_tr_list[h])
            preds_va[:, h] = y_anc_va_list[h] + est.predict(X_va_list[h])
        val_mae_by_alpha[round(float(a), 6)] = mae(y_va_raw[valid_va_mask], preds_va[valid_va_mask])

    best_alpha = min(val_mae_by_alpha, key=val_mae_by_alpha.get)
    return TuningResult(
        best_alpha=float(best_alpha),
        val_mae_by_alpha=val_mae_by_alpha,
        n_trials=n_trials,
        tuning_time_sec=time.perf_counter() - t0,
    )
