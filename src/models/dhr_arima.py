"""Dynamic Regression with SARIMA / ARIMA Errors (`HourwiseSARIMAXForecaster`) & Symmetric Tuning.

Directly implements Section 2.1 of Zhaoming Zhang's literature review (and Hyndman &
Athanasopoulos, FPP3 Ch. 10: Dynamic Harmonic Regression with ARIMA errors):
  y_{d, h} = x_{d, h}^T beta_h + eta_{d, h},
  Phi(B^7) phi(B) (1 - B)^d eta_{d, h} = Theta(B^7) theta(B) eps_{d, h}

Strict 10:00 AM Local Dispatch Causality:
  - Constructs an uninterrupted daily calendar grid per local hour `h = 0..23` so weekly
    period `m = 7` always aligns with exact 7 calendar days (including across skipped DST dates).
  - For morning target hours `h = 00..07` where `y_{D-1, h}` was observed by `07:00` local on `D-1`,
    emits exact 1-step-ahead Kalman predictions `E[y_{D, h} | y_{<= D-1, h}]`.
  - For target hours `h = 08..23` where `y_{D-1, h}` has NOT occurred yet at `10:00` local on `D-1`,
    emits exact 2-step-ahead state-space forecasts `E[y_{D, h} | y_{<= D-2, h}]`, guaranteed
    never to read any observation after `load_avail_idx`!
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.evaluation.metrics import mae
from src.features.pipeline import (
    AuxWeatherMode,
    FoldFeaturePipeline,
    WeatherFeatureSpec,
    WeatherInfoMode,
)
from src.splits.rolling_origin import DayAheadDispatchSchedule

SARIMAX_CANDIDATES_12: tuple[dict[str, Any], ...] = (
    {"order": (1, 0, 0), "seasonal_order": (0, 0, 0, 7), "trend": "c"},
    {"order": (1, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"},
    {"order": (2, 0, 1), "seasonal_order": (0, 0, 0, 7), "trend": "c"},
    {"order": (1, 0, 0), "seasonal_order": (1, 0, 0, 7), "trend": "c"},
    {"order": (1, 0, 1), "seasonal_order": (1, 0, 0, 7), "trend": "c"},
    {"order": (1, 0, 1), "seasonal_order": (1, 0, 1, 7), "trend": "c"},
    {"order": (0, 1, 1), "seasonal_order": (0, 0, 0, 7), "trend": "n"},
    {"order": (1, 1, 1), "seasonal_order": (0, 0, 0, 7), "trend": "n"},
    {"order": (2, 1, 1), "seasonal_order": (0, 0, 0, 7), "trend": "n"},
    {"order": (1, 1, 1), "seasonal_order": (1, 0, 0, 7), "trend": "n"},
    {"order": (0, 1, 1), "seasonal_order": (0, 0, 1, 7), "trend": "n"},
    {"order": (1, 1, 1), "seasonal_order": (0, 0, 1, 7), "trend": "n"},
)


@dataclass
class SARIMAXTuningResult:
    best_trial_idx: int
    best_spec: dict[str, Any]
    val_mae_by_trial: dict[int, float]
    n_trials: int
    tuning_time_sec: float


@dataclass
class _HourDailyGrid:
    cal_dates: list[str]
    date_to_d_idx: dict[str, int]
    row_idx_grid: np.ndarray     # (D_cal, 24), -1 if missing (spring DST hour 02)
    y_raw_grid: np.ndarray       # (D_cal, 24), NaN if missing
    exog_grids: list[np.ndarray] # length 24, each (D_cal, P_exog)
    valid_exog_mask: np.ndarray  # (D_cal, 24) bool: True iff genuine (non-forward-filled) exog available


def _build_uninterrupted_hour_daily_grid(
    df: pd.DataFrame,
    base_pipe: FoldFeaturePipeline,
    local_dispatch_hour: int = 10,
    load_pub_buffer_hours: int = 2,
) -> _HourDailyGrid:
    """Map hourly dataframe onto an uninterrupted daily calendar grid for each hour `h = 0..23`."""
    dates_col = df["local_date"].astype(str).to_numpy()
    hours_col = df["local_hour"].to_numpy(dtype=int)
    load_raw = df["load_mw"].to_numpy(dtype=float)

    cal_dates = pd.date_range(dates_col[0], dates_col[-1], freq="D").strftime("%Y-%m-%d").tolist()
    date_to_d = {d: i for i, d in enumerate(cal_dates)}
    D_cal = len(cal_dates)

    row_idx_grid = np.full((D_cal, 24), -1, dtype=int)
    y_raw_grid = np.full((D_cal, 24), np.nan, dtype=float)
    disp_lookup: dict[tuple[str, int], int] = {}

    for r_idx, (d_str, hr) in enumerate(zip(dates_col, hours_col)):
        d_i = date_to_d.get(d_str)
        if d_i is not None and 0 <= hr < 24 and row_idx_grid[d_i, hr] == -1:
            row_idx_grid[d_i, hr] = r_idx
            y_raw_grid[d_i, hr] = load_raw[r_idx]
        disp_lookup.setdefault((d_str, int(hr)), r_idx)

    # Build exogenous features (calendar + weather ONLY, zero load lags) for every valid (d, h)
    # Note: early burn-in rows (< 168h) that cannot have a D-1 dispatch get train-mean/zero exog after scaling.
    pub_offset = int(load_pub_buffer_hours) + 1
    clean_df = base_pipe.impute_causal_inputs(df)
    has_gfs = "fcst_temp_d1_c" in df.columns and "fcst_temp_d2_c" in df.columns
    if has_gfs:
        gfs_d1_arr = df["fcst_temp_d1_c"].to_numpy(dtype=float)
        gfs_d2_arr = df["fcst_temp_d2_c"].to_numpy(dtype=float)

    exog_grids: list[np.ndarray] = []
    valid_exog_mask = np.zeros((D_cal, 24), dtype=bool)
    for h in range(24):
        valid_days: list[int] = []
        avail_list: list[int] = []
        disp_list: list[int] = []
        targ_list: list[int] = []

        for d_i in range(1, D_cal):
            t_row = int(row_idx_grid[d_i, h])
            if t_row < 0:
                continue
            prev_d_str = cal_dates[d_i - 1]
            disp_row = disp_lookup.get((prev_d_str, int(local_dispatch_hour)))
            if disp_row is None:
                continue
            avail_row = disp_row - pub_offset
            if avail_row < 360 or disp_row >= t_row:
                continue
            if base_pipe.weather_info_mode == WeatherInfoMode.ARCHIVED_FORECAST_GFS and has_gfs:
                if not (np.isfinite(gfs_d1_arr[t_row]) and np.isfinite(gfs_d2_arr[t_row])):
                    continue
            valid_days.append(d_i)
            avail_list.append(avail_row)
            disp_list.append(disp_row)
            targ_list.append(t_row)

        valid_exog_mask[np.asarray(valid_days, dtype=int), h] = True

        mat_h = base_pipe.build_dispatch_step_xy(
            clean_df,
            np.asarray(avail_list, dtype=int),
            np.asarray(disp_list, dtype=int),
            np.asarray(targ_list, dtype=int),
            horizon_step=h + 1,
        )
        # Drop load_* lags AND hour-of-day Fourier columns (since each model is already conditional on fixed hour h!)
        keep_cols = [
            j
            for j, nm in enumerate(mat_h.feature_names)
            if not nm.startswith("load_") and not nm.startswith("hr_") and not nm.startswith("wk_")
        ]
        P_ex = len(keep_cols)
        grid_ex = np.zeros((D_cal, P_ex), dtype=float)
        if P_ex > 0:
            grid_ex[np.asarray(valid_days, dtype=int)] = mat_h.X[:, keep_cols]
            # Forward/back-fill placeholder exog ONLY for array finiteness; rows with valid_exog_mask==False
            # are masked to y=NaN under strict_schedule_mask=True so stale exog NEVER pairs with real y!
            first_v = valid_days[0]
            grid_ex[:first_v] = grid_ex[first_v]
            valid_day_set = set(valid_days)
            for d_i in range(first_v + 1, D_cal):
                if d_i not in valid_day_set:
                    grid_ex[d_i] = grid_ex[d_i - 1]
        exog_grids.append(grid_ex)

    return _HourDailyGrid(
        cal_dates=cal_dates,
        date_to_d_idx=date_to_d,
        row_idx_grid=row_idx_grid,
        y_raw_grid=y_raw_grid,
        exog_grids=exog_grids,
        valid_exog_mask=valid_exog_mask,
    )


def _kalman_causal_predictions_for_hour(
    fit_res: Any,
    y_series: np.ndarray,
    exog_scaled: np.ndarray | None,
    target_d_indices: np.ndarray,
    is_1step_avail: np.ndarray,
) -> np.ndarray:
    """Emit exact 1-step (`y_{D-1}` available) or 2-step (`y_{D-2}` available) Kalman predictions."""
    max_d = int(target_d_indices.max())
    y_sub = y_series[: max_d + 1]
    ex_sub = exog_scaled[: max_d + 1] if exog_scaled is not None else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        applied = fit_res.apply(y_sub, exog=ex_sub)

    fr = applied.filter_results
    fitted_1step = np.asarray(applied.fittedvalues, dtype=float)

    T_arr = fr.transition
    Z_arr = fr.design
    state_int_arr = fr.state_intercept
    obs_int_arr = fr.obs_intercept
    pred_states = fr.predicted_state  # pred_states[:, t] = E[alpha_t | y_{0..t-1}]

    out = np.empty(len(target_d_indices), dtype=float)
    for k, (d_i, ok_1s) in enumerate(zip(target_d_indices, is_1step_avail)):
        d_int = int(d_i)
        if ok_1s:
            # y_{D-1} <= load_avail_idx -> exact 1-step prediction E[y_D | y_{<= D-1}]
            out[k] = float(fitted_1step[d_int])
        else:
            # y_{D-1} > load_avail_idx -> advance E[alpha_{D-1} | y_{<= D-2}] one more step without y_{D-1}!
            a_dm1 = pred_states[:, d_int - 1]
            T_mat = T_arr[:, :, d_int - 1] if T_arr.shape[2] > 1 else T_arr[:, :, 0]
            c_st = state_int_arr[:, d_int - 1] if state_int_arr.shape[1] > 1 else state_int_arr[:, 0]
            a_d_given_dm2 = T_mat @ a_dm1 + c_st

            Z_mat = Z_arr[:, :, d_int] if Z_arr.shape[2] > 1 else Z_arr[:, :, 0]
            d_obs = obs_int_arr[0, d_int] if obs_int_arr.shape[1] > 1 else obs_int_arr[0, 0]
            out[k] = float((Z_mat @ a_d_given_dm2)[0] + d_obs)
    return out


class HourwiseSARIMAXForecaster:
    """24-Hour Dynamic Regression with SARIMA/ARIMA Errors respecting 10:00 AM dispatch delays."""

    def __init__(
        self,
        sarimax_spec: dict[str, Any] | None = None,
        include_calendar: bool = True,
        weather_info_mode: WeatherInfoMode | str = WeatherInfoMode.NONE,
        aux_weather_mode: AuxWeatherMode | str = AuxWeatherMode.AUTO,
        weather_feature_spec: WeatherFeatureSpec | str = WeatherFeatureSpec.NONE,
        hdd_base_temp_c: float = 18.0,
        cdd_base_temp_c: float = 22.0,
        nwp_delivery_lag_hours: int = 5,
        maxiter: int = 50,
        gls_max_iter: int = 15,
        estimator_mode: str = "fgls",
        mle_method: str = "lbfgs",
        strict_schedule_mask: bool = False,
        seed: int = 42,
    ) -> None:
        self.sarimax_spec = dict(sarimax_spec or SARIMAX_CANDIDATES_12[5])
        self.include_calendar = bool(include_calendar)
        self.weather_info_mode = WeatherInfoMode(weather_info_mode)
        self.aux_weather_mode = AuxWeatherMode(aux_weather_mode)
        self.weather_feature_spec = WeatherFeatureSpec(weather_feature_spec)
        self.hdd_base_temp_c = float(hdd_base_temp_c)
        self.cdd_base_temp_c = float(cdd_base_temp_c)
        self.nwp_delivery_lag_hours = int(nwp_delivery_lag_hours)
        self.maxiter = int(maxiter)
        self.gls_max_iter = int(gls_max_iter)
        if estimator_mode not in ("fgls", "mle"):
            raise ValueError(f"Unsupported estimator_mode: {estimator_mode}")
        self.estimator_mode = str(estimator_mode)
        self.mle_method = str(mle_method)
        self.strict_schedule_mask = bool(strict_schedule_mask)
        self.seed = int(seed)

        self.base_pipe_: FoldFeaturePipeline | None = None
        self.active_exog_cols_: list[np.ndarray] = []
        self.x_scalers_: list[StandardScaler | None] = []
        self.y_means_: np.ndarray = np.zeros(24)
        self.y_stds_: np.ndarray = np.ones(24)
        self.fitted_results_: list[Any] = []
        self.fit_time_sec_: float = 0.0
        self.n_calendar_slots_: int = 0
        self.n_observed_train_days_: int = 0
        self.n_masked_out_of_schedule_days_: int = 0
        self.convergence_audit_: list[dict[str, Any]] = []
        self.convergence_summary_: dict[str, Any] = {}

    def _make_base_pipeline(self) -> FoldFeaturePipeline:
        return FoldFeaturePipeline(
            freq="h",
            include_calendar=self.include_calendar,
            weather_info_mode=self.weather_info_mode,
            aux_weather_mode=self.aux_weather_mode,
            weather_feature_spec=self.weather_feature_spec,
            hdd_base_temp_c=self.hdd_base_temp_c,
            cdd_base_temp_c=self.cdd_base_temp_c,
            nwp_delivery_lag_hours=self.nwp_delivery_lag_hours,
            seed=self.seed,
        )

    def fit(
        self,
        df: pd.DataFrame,
        train_schedule: DayAheadDispatchSchedule,
        _precomputed_grid: _HourDailyGrid | None = None,
    ) -> "HourwiseSARIMAXForecaster":
        t0 = time.perf_counter()
        max_train_row = int(train_schedule.target_indices_2d.max()) + 1
        self.base_pipe_ = self._make_base_pipeline().fit(df.iloc[:max_train_row])

        grid = _precomputed_grid or _build_uninterrupted_hour_daily_grid(
            df,
            self.base_pipe_,
            local_dispatch_hour=train_schedule.local_dispatch_hour,
            load_pub_buffer_hours=train_schedule.load_pub_buffer_hours,
        )

        min_tr_d = grid.date_to_d_idx[train_schedule.target_dates[0]]
        max_tr_d = grid.date_to_d_idx[train_schedule.target_dates[-1]]
        tr_slice = slice(min_tr_d, max_tr_d + 1)
        sched_date_set = set(train_schedule.target_dates)
        in_sched_mask = np.array(
            [d in sched_date_set for d in grid.cal_dates[tr_slice]], dtype=bool
        )
        self.n_calendar_slots_ = int(len(in_sched_mask))
        self.n_observed_train_days_ = (
            int(np.sum(in_sched_mask)) if self.strict_schedule_mask else int(len(in_sched_mask))
        )
        self.n_masked_out_of_schedule_days_ = (
            int(np.sum(~in_sched_mask)) if self.strict_schedule_mask else 0
        )

        self.active_exog_cols_ = []
        self.x_scalers_ = []
        self.fitted_results_ = []
        self.convergence_audit_ = []
        self.y_means_ = np.zeros(24, dtype=float)
        self.y_stds_ = np.ones(24, dtype=float)

        order = tuple(self.sarimax_spec["order"])
        raw_s_order = tuple(self.sarimax_spec["seasonal_order"])
        s_order = (0, 0, 0, 0) if raw_s_order[:3] == (0, 0, 0) else raw_s_order
        trend = str(self.sarimax_spec["trend"])
        use_mle = (self.estimator_mode == "mle") or self.strict_schedule_mask

        for h in range(24):
            y_tr_raw = grid.y_raw_grid[tr_slice, h].copy()
            if self.strict_schedule_mask:
                # Mask ALL out-of-schedule days (both missing-GFS blocks and DST days) AND any day
                # lacking genuine exogenous covariates to NaN so state-space MLE assigns exact 0 weight!
                valid_ex_tr = grid.valid_exog_mask[tr_slice, h]
                y_tr_raw[(~in_sched_mask) | (~valid_ex_tr)] = np.nan
            v_y = np.isfinite(y_tr_raw)
            ym = float(np.mean(y_tr_raw[v_y]))
            ys = max(float(np.std(y_tr_raw[v_y])), 1.0)
            self.y_means_[h] = ym
            self.y_stds_[h] = ys
            y_tr_sc = (y_tr_raw - ym) / ys
            # Causally fill isolated missing spring-DST slot during FGLS parameter fit ONLY
            y_tr_fit = pd.Series(y_tr_sc).ffill().bfill().to_numpy(dtype=float)

            ex_tr = grid.exog_grids[h][tr_slice]
            if ex_tr.shape[1] > 0:
                col_stds = np.std(ex_tr[v_y], axis=0)
                act_cols = np.where(col_stds > 1e-8)[0]
            else:
                act_cols = np.empty(0, dtype=int)
            self.active_exog_cols_.append(act_cols)

            if len(act_cols) > 0:
                ex_tr_act = ex_tr[:, act_cols]
                sc = StandardScaler().fit(ex_tr_act[v_y])
                ex_tr_sc = sc.transform(ex_tr_act)
                self.x_scalers_.append(sc)
            else:
                ex_tr_sc = None
                self.x_scalers_.append(None)

            used_fallback = False
            fallback_reason: str | None = None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    if use_mle:
                        # Direct state-space MLE natively skips NaN observations with zero likelihood weight,
                        # preserving exact daily calendar lag continuity while excluding missing-GFS/DST days.
                        mod = SARIMAX(
                            y_tr_sc,
                            exog=ex_tr_sc,
                            order=order,
                            seasonal_order=s_order,
                            trend=trend,
                            enforce_stationarity=False,
                            enforce_invertibility=False,
                        )
                        res = mod.fit(method=self.mle_method, disp=False, maxiter=self.maxiter)
                    else:
                        mod = ARIMA(
                            y_tr_fit,
                            exog=ex_tr_sc,
                            order=order,
                            seasonal_order=s_order,
                            trend=trend,
                            enforce_stationarity=False,
                            enforce_invertibility=False,
                        )
                        res = mod.fit(
                            method="statespace",
                            gls=True,
                            gls_kwargs={"max_iter": self.gls_max_iter},
                            method_kwargs={"fit_kwargs": {"maxiter": self.maxiter}},
                        )
                except Exception as exc:
                    used_fallback = True
                    fallback_reason = f"{type(exc).__name__}: {exc}"
                    mod = SARIMAX(
                        y_tr_sc,
                        exog=ex_tr_sc,
                        order=(1, 0, 0),
                        seasonal_order=(0, 0, 0, 0),
                        trend="c",
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    res = mod.fit(disp=False, maxiter=25)

            # Separate (1) outer FGLS convergence, (2) inner final optimization convergence,
            # (3) historical intermediate/final warnings, and (4) exception fallbacks.
            hist_warn_cats = sorted({w.category.__name__ for w in caught})
            hist_warn_msgs = [f"{w.category.__name__}: {str(w.message)[:120]}" for w in caught]

            if used_fallback:
                mle_rv = getattr(res, "mle_retvals", {}) or {}
                outer_converged = False
                outer_iters = 0
                inner_final_converged = bool(mle_rv.get("converged", False))
                inner_final_iters = int(mle_rv.get("iterations", 0))
            elif use_mle:
                mle_rv = getattr(res, "mle_retvals", {}) or {}
                inner_final_converged = bool(mle_rv.get("converged", False))
                inner_final_iters = int(mle_rv.get("iterations", 0))
                outer_converged = inner_final_converged
                outer_iters = 1
            else:
                fd = getattr(res, "fit_details", None)
                outer_converged = bool(getattr(fd, "converged", False)) if fd is not None else False
                outer_iters = int(getattr(fd, "iterations", 0)) if fd is not None else 0
                inner_final_converged = False
                inner_final_iters = 0
                if fd is not None and hasattr(fd, "arma_results") and fd.arma_results:
                    last_ar = fd.arma_results[-1] if isinstance(fd.arma_results, (list, tuple)) else fd.arma_results
                    sr = getattr(last_ar, "statespace_results", None)
                    sr_rv = getattr(sr, "mle_retvals", {}) if sr is not None else {}
                    if isinstance(sr_rv, dict):
                        inner_final_converged = bool(sr_rv.get("converged", False))
                        inner_final_iters = int(sr_rv.get("iterations", 0))

            joint_converged = bool(outer_converged and inner_final_converged and (not used_fallback))

            self.convergence_audit_.append(
                {
                    "hour": h,
                    "estimator_used": "mle" if use_mle else "fgls",
                    "strict_schedule_mask": self.strict_schedule_mask,
                    "n_obs_finite": int(np.sum(v_y)),
                    "outer_converged": outer_converged,
                    "outer_iterations": outer_iters,
                    "inner_final_converged": inner_final_converged,
                    "inner_final_iterations": inner_final_iters,
                    "joint_converged": joint_converged,
                    "n_historical_warnings": int(len(caught)),
                    "historical_warning_categories": hist_warn_cats,
                    "historical_warning_samples": hist_warn_msgs[:3],
                    "used_fallback": used_fallback,
                    "fallback_reason": fallback_reason,
                    "llf": round(float(getattr(res, "llf", float("nan"))), 2),
                }
            )
            self.fitted_results_.append(res)

        self.convergence_summary_ = {
            "estimator_used": "mle" if use_mle else "fgls",
            "mle_method": self.mle_method if use_mle else None,
            "strict_schedule_mask": self.strict_schedule_mask,
            "n_calendar_slots": self.n_calendar_slots_,
            "n_observed_train_days": self.n_observed_train_days_,
            "n_masked_out_of_schedule_days": self.n_masked_out_of_schedule_days_,
            "order": list(order),
            "seasonal_order": list(s_order),
            "trend": trend,
            "gls_max_iter": None if use_mle else self.gls_max_iter,
            "maxiter": self.maxiter,
            "n_hours_total": 24,
            "n_outer_converged": int(sum(1 for a in self.convergence_audit_ if a["outer_converged"])),
            "n_inner_final_converged": int(sum(1 for a in self.convergence_audit_ if a["inner_final_converged"])),
            "n_joint_converged": int(sum(1 for a in self.convergence_audit_ if a["joint_converged"])),
            "n_with_historical_warnings": int(sum(1 for a in self.convergence_audit_ if a["n_historical_warnings"] > 0)),
            "n_fallbacks": int(sum(1 for a in self.convergence_audit_ if a["used_fallback"])),
            "outer_non_converged_hours": [a["hour"] for a in self.convergence_audit_ if not a["outer_converged"]],
            "inner_non_converged_hours": [a["hour"] for a in self.convergence_audit_ if not a["inner_final_converged"]],
            "fallback_hours": [a["hour"] for a in self.convergence_audit_ if a["used_fallback"]],
            "historical_warning_types": sorted({c for a in self.convergence_audit_ for c in a["historical_warning_categories"]}),
        }
        self.fit_time_sec_ = time.perf_counter() - t0
        return self

    def predict_schedule(
        self,
        df: pd.DataFrame,
        schedule: DayAheadDispatchSchedule,
        _precomputed_grid: _HourDailyGrid | None = None,
    ) -> tuple[np.ndarray, float]:
        if not self.fitted_results_ or self.base_pipe_ is None:
            raise RuntimeError("SARIMAX forecaster must be fitted before predict_schedule.")
        t0 = time.perf_counter()

        grid = _precomputed_grid or _build_uninterrupted_hour_daily_grid(
            df,
            self.base_pipe_,
            local_dispatch_hour=schedule.local_dispatch_hour,
            load_pub_buffer_hours=schedule.load_pub_buffer_hours,
        )

        target_d_indices = np.array([grid.date_to_d_idx[d] for d in schedule.target_dates], dtype=int)
        # Strict causal mask: only feed observations up to the maximum available load index of `schedule`
        # into the state-space array, AND per target day `D` enforce 1-step vs 2-step based on `D-1` availability!
        max_avail_global = int(schedule.load_avail_indices.max())

        n_days = len(schedule)
        preds = np.empty((n_days, 24), dtype=float)

        for h in range(24):
            y_all = grid.y_raw_grid[:, h].copy()
            # Mask out any row in y_all occurring strictly after max_avail_global.
            # Under strict_schedule_mask=True, also mask any day with missing/forward-filled exogenous
            # covariates so Kalman filtering NEVER updates states on stale-exog / real-load mismatches!
            r_all = grid.row_idx_grid[:, h]
            invalid_y = (r_all < 0) | (r_all > max_avail_global)
            if self.strict_schedule_mask:
                invalid_y = invalid_y | (~grid.valid_exog_mask[:, h])
            y_all[invalid_y] = np.nan
            y_all_sc = (y_all - self.y_means_[h]) / self.y_stds_[h]

            sc = self.x_scalers_[h]
            act_cols = self.active_exog_cols_[h]
            ex_all_sc = sc.transform(grid.exog_grids[h][:, act_cols]) if sc is not None else None

            # Check per target day D whether row(D-1, h) existed AND was <= load_avail_indices[k]
            prev_rows = grid.row_idx_grid[target_d_indices - 1, h]
            is_1step = (prev_rows >= 0) & (prev_rows <= schedule.load_avail_indices)

            pred_sc = _kalman_causal_predictions_for_hour(
                self.fitted_results_[h],
                y_all_sc,
                ex_all_sc,
                target_d_indices,
                is_1step,
            )
            preds[:, h] = pred_sc * self.y_stds_[h] + self.y_means_[h]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return preds, elapsed_ms / max(n_days, 1)


def _eval_sarimax_candidate(
    t_idx: int,
    spec: dict[str, Any],
    df: pd.DataFrame,
    train_schedule: DayAheadDispatchSchedule,
    tune_schedule: DayAheadDispatchSchedule,
    shared_grid: _HourDailyGrid,
    y_va_raw: np.ndarray,
    valid_va: np.ndarray,
    model_kwargs: dict[str, Any],
) -> tuple[int, float, float]:
    t_start = time.perf_counter()
    mod = HourwiseSARIMAXForecaster(sarimax_spec=spec, **model_kwargs).fit(
        df, train_schedule, _precomputed_grid=shared_grid
    )
    preds_va, _ = mod.predict_schedule(df, tune_schedule, _precomputed_grid=shared_grid)
    score = round(mae(y_va_raw[valid_va], preds_va[valid_va]), 4)
    return t_idx, score, time.perf_counter() - t_start


def tune_sarimax_forecaster(
    df: pd.DataFrame,
    train_schedule: DayAheadDispatchSchedule,
    tune_schedule: DayAheadDispatchSchedule,
    n_trials: int = 12,
    n_jobs: int = 6,
    **model_kwargs: Any,
) -> SARIMAXTuningResult:
    """Symmetrically evaluate `n_trials` SARIMAX error structures on `train_schedule -> tune_schedule`."""
    t_prep = time.perf_counter()
    candidates = SARIMAX_CANDIDATES_12[:n_trials]

    max_train_row = int(train_schedule.target_indices_2d.max()) + 1
    proto = HourwiseSARIMAXForecaster(**model_kwargs)
    base_pipe = proto._make_base_pipeline().fit(df.iloc[:max_train_row])
    shared_grid = _build_uninterrupted_hour_daily_grid(
        df,
        base_pipe,
        local_dispatch_hour=train_schedule.local_dispatch_hour,
        load_pub_buffer_hours=train_schedule.load_pub_buffer_hours,
    )
    prep_sec = time.perf_counter() - t_prep

    y_va_raw = df["load_mw"].to_numpy(dtype=float)[tune_schedule.target_indices_2d]
    valid_va = np.isfinite(y_va_raw)

    results = Parallel(n_jobs=n_jobs)(
        delayed(_eval_sarimax_candidate)(
            t_idx, spec, df, train_schedule, tune_schedule, shared_grid, y_va_raw, valid_va, model_kwargs
        )
        for t_idx, spec in enumerate(candidates)
    )
    val_mae_by_trial = {t_idx: sc for t_idx, sc, _ in results}
    total_cpu_sec = prep_sec + sum(dt for _, _, dt in results)

    best_idx = min(val_mae_by_trial, key=val_mae_by_trial.get)
    return SARIMAXTuningResult(
        best_trial_idx=int(best_idx),
        best_spec=dict(candidates[best_idx]),
        val_mae_by_trial=val_mae_by_trial,
        n_trials=len(candidates),
        tuning_time_sec=total_cpu_sec,
    )
