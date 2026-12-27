"""Fold-internal feature engineering & forecast-origin covariate pipeline (Station 2 Revised).

Key Methodological Properties:
1. Decouples temperature source (`WeatherInfoMode`) from auxiliary humidity/radiation source
   (`AuxWeatherMode`), eliminating hidden short-lag ERA5 dependencies when evaluating
   forecast-origin temperature and enabling exact variable-by-variable attribution:
   - `AuxWeatherMode.NONE`: pure temperature-only weather specification (zero ERA5 RH/rad dependency).
   - `AuxWeatherMode.ERA5_5D_LAG`: ERA5 RH & radiation lagged by >= 120 hours (~5-day preliminary
     ECMWF release delay).
   - `AuxWeatherMode.OBS_SAMEHOUR_BACKTEST`: same-hour lagged ERA5 RH & radiation (`<= load_avail`),
     explicitly designated as a reanalysis-approximated station backtest (not real-time ERA5).
   - `AuxWeatherMode.ARCHIVED_GFS_FORECAST`: archived GFS `previous_day1/2` RH & radiation
     (available from Feb 2024 onward).
   - `AuxWeatherMode.EXPOST_ERA5`: target-hour ERA5 RH & radiation (ex-post upper-bound audit only).
2. Raw ground-truth targets (`y_raw`) remain strictly unimputed (`y_valid_mask`), while input
   history `X` uses causal past-only imputation.
3. Three transparent load-history representations (`LoadHistoryMode`):
   - `COMPACT_ALIGNED` (14 target-aligned + recency lags & causal rolling stats)
   - `PURE_168H` (strictly the 168 raw hourly lags `avail - 0..167`, zero extra features)
   - `NESTED_168H_PLUS_ALIGNED` (strict superset containing all 168 raw lags + compact features)
4. Uniform-knot cubic B-splines (`SplineTransformer` with uniform knot placement across training
   min–max), generic quadratic `T + T^2`, and configurable / train-tunable degree-day thresholds
   (`hdd_base_temp_c`, `cdd_base_temp_c`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer, StandardScaler


class WeatherInfoMode(str, Enum):
    NONE = "none"
    HIST_OBS_LAG = "hist_obs_lag"
    HIST_ERA5_5D = "hist_era5_5d"
    ARCHIVED_FORECAST_GFS = "archived_forecast_gfs"
    ORACLE_REALIZED_ERA5 = "oracle_realized_era5"
    SCENARIO_PERTURBED = "scenario_perturbed"


class AuxWeatherMode(str, Enum):
    """Explicit source control for relative humidity & shortwave radiation."""

    AUTO = "auto"                          # Matches WeatherInfoMode; uses ERA5_5D_LAG for ARCHIVED_FORECAST_GFS
    NONE = "none"                          # Temperature-only weather features (zero RH/radiation columns)
    ERA5_5D_LAG = "era5_5d_lag"            # >= 120h lagged ERA5 (respects ~5-day ERA5T release delay)
    OBS_SAMEHOUR_BACKTEST = "obs_backtest" # <= load_avail same-hour ERA5 (simulated station-obs backtest)
    ARCHIVED_GFS_FORECAST = "gfs_forecast" # Archived GFS d1/d2 RH & radiation (2024-02+ coverage)
    EXPOST_ERA5 = "expost_era5"            # Target-hour ERA5 RH & radiation (ex-post reference only)


class WeatherFeatureSpec(str, Enum):
    NONE = "none"
    RAW_LINEAR = "raw_linear"
    QUADRATIC = "quadratic"
    SPLINE = "spline"
    PHYSICAL_HDD_CDD = "physical_hdd_cdd"
    PHYSICAL_HDD_CDD_INTERACT = "physical_hdd_cdd_interact"


class LoadHistoryMode(str, Enum):
    COMPACT_ALIGNED = "compact_aligned"
    PURE_168H = "pure_168h"
    FULL_168H = "full_168h"  # Alias for NESTED_168H_PLUS_ALIGNED backward compatibility
    NESTED_168H_PLUS_ALIGNED = "nested_168h_plus_aligned"


@dataclass
class SupervisedMatrices:
    """Aligned tabular design matrix X, RAW unimputed target y_raw, valid mask, and index audit."""

    X: np.ndarray
    y_raw: np.ndarray
    y_valid_mask: np.ndarray
    feature_names: list[str]
    load_avail_indices: np.ndarray
    dispatch_indices: np.ndarray
    target_indices: np.ndarray
    horizon_step: int

    @property
    def missing_target_rate(self) -> float:
        return float(1.0 - np.mean(self.y_valid_mask)) if len(self.y_valid_mask) > 0 else 0.0


def latest_causal_same_hour_indices(
    target_indices: np.ndarray,
    avail_indices: np.ndarray,
    period: int = 24,
) -> np.ndarray:
    """Return latest index `t_lag = target - k * period` strictly satisfying `t_lag <= avail`."""
    t = np.asarray(target_indices, dtype=int)
    a = np.asarray(avail_indices, dtype=int)
    diff = t - a
    if np.any(diff <= 0):
        raise ValueError("All target_indices must be strictly greater than avail_indices.")
    k = np.ceil(diff / float(period)).astype(int)
    lag_idx = t - k * int(period)
    assert np.all(lag_idx <= a), "Causal same-hour lag invariant violated!"
    assert np.all((t - lag_idx) % period == 0), "Diurnal phase alignment invariant violated!"
    return lag_idx


class FoldFeaturePipeline:
    """Fold-isolated preprocessor & feature builder with decoupled temperature and RH/radiation provenance."""

    NUMERIC_CORE_COLS = (
        "load_mw",
        "temperature_c",
        "relative_humidity_pct",
        "radiation_total",
    )

    def __init__(
        self,
        freq: Literal["D", "h"] = "h",
        include_calendar: bool = True,
        weather_info_mode: WeatherInfoMode | str = WeatherInfoMode.NONE,
        aux_weather_mode: AuxWeatherMode | str = AuxWeatherMode.AUTO,
        weather_feature_spec: WeatherFeatureSpec | str = WeatherFeatureSpec.NONE,
        load_history_mode: LoadHistoryMode | str = LoadHistoryMode.COMPACT_ALIGNED,
        hdd_base_temp_c: float = 18.0,
        cdd_base_temp_c: float = 22.0,
        spline_n_knots: int = 5,
        spline_degree: int = 3,
        era5_pub_lag_hours: int = 120,
        nwp_delivery_lag_hours: int = 5,
        scenario_temp_sigma_base_c: float = 0.8,
        scenario_temp_sigma_per_day_c: float = 0.25,
        scenario_rh_sigma_pct: float = 5.0,
        scenario_rad_rel_sigma: float = 0.12,
        seed: int = 42,
    ) -> None:
        self.freq = freq
        self.include_calendar = bool(include_calendar)
        self.weather_info_mode = WeatherInfoMode(weather_info_mode)
        self.aux_weather_mode = AuxWeatherMode(aux_weather_mode)
        self.weather_feature_spec = WeatherFeatureSpec(weather_feature_spec)
        self.load_history_mode = LoadHistoryMode(load_history_mode)
        self.hdd_base_temp_c = float(hdd_base_temp_c)
        self.cdd_base_temp_c = float(cdd_base_temp_c)
        self.spline_n_knots = int(spline_n_knots)
        self.spline_degree = int(spline_degree)
        self.era5_pub_lag_hours = int(era5_pub_lag_hours)
        self.nwp_delivery_lag_hours = int(nwp_delivery_lag_hours)
        self.scenario_temp_sigma_base_c = float(scenario_temp_sigma_base_c)
        self.scenario_temp_sigma_per_day_c = float(scenario_temp_sigma_per_day_c)
        self.scenario_rh_sigma_pct = float(scenario_rh_sigma_pct)
        self.scenario_rad_rel_sigma = float(scenario_rad_rel_sigma)
        self.seed = int(seed)

        self.is_fitted_: bool = False
        self.train_medians_: dict[str, float] = {}
        self.target_scaler_: StandardScaler = StandardScaler()
        self.feature_scaler_: StandardScaler = StandardScaler()
        self.temp_spline_: SplineTransformer | None = None

    def _resolve_aux_mode(self) -> AuxWeatherMode:
        if self.aux_weather_mode != AuxWeatherMode.AUTO:
            return self.aux_weather_mode
        m = self.weather_info_mode
        if m == WeatherInfoMode.NONE:
            return AuxWeatherMode.NONE
        if m == WeatherInfoMode.HIST_ERA5_5D:
            return AuxWeatherMode.ERA5_5D_LAG
        if m == WeatherInfoMode.HIST_OBS_LAG:
            return AuxWeatherMode.OBS_SAMEHOUR_BACKTEST
        if m == WeatherInfoMode.ARCHIVED_FORECAST_GFS:
            # Default to ERA5 5-day lag (>= 120h) rather than 3–26h ERA5 so ERA5T release lag is respected!
            return AuxWeatherMode.ERA5_5D_LAG
        if m == WeatherInfoMode.ORACLE_REALIZED_ERA5:
            return AuxWeatherMode.EXPOST_ERA5
        if m == WeatherInfoMode.SCENARIO_PERTURBED:
            return AuxWeatherMode.EXPOST_ERA5  # Perturbed inside _extract_weather_at_targets
        return AuxWeatherMode.NONE

    def fit(self, train_df: pd.DataFrame) -> "FoldFeaturePipeline":
        """Learn imputation medians, target scale, and uniform-knot spline bounds STRICTLY from train_df."""
        if len(train_df) == 0:
            raise ValueError("Cannot fit FoldFeaturePipeline on an empty DataFrame.")

        self.train_medians_ = {}
        for col in self.NUMERIC_CORE_COLS:
            if col in train_df.columns:
                med = float(train_df[col].median(skipna=True))
                if np.isnan(med):
                    med = 0.0
                self.train_medians_[col] = med

        valid_load = train_df["load_mw"].dropna().to_numpy(dtype=float)
        if len(valid_load) == 0:
            raise ValueError("train_df contains no finite load_mw values.")
        self.target_scaler_.fit(valid_load.reshape(-1, 1))

        if self.weather_feature_spec == WeatherFeatureSpec.SPLINE and "temperature_c" in train_df.columns:
            valid_temp = train_df["temperature_c"].dropna().to_numpy(dtype=float).reshape(-1, 1)
            # Note: knots="uniform" places spline knots evenly across training [min, max];
            # regression optimizes basis weights rather than free-knot locations.
            self.temp_spline_ = SplineTransformer(
                n_knots=self.spline_n_knots,
                degree=self.spline_degree,
                knots="uniform",
                include_bias=False,
                extrapolation="linear",
            )
            self.temp_spline_.fit(valid_temp)

        self.is_fitted_ = True
        return self

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError("FoldFeaturePipeline must be fitted on train_df before transform.")

    def impute_causal_inputs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strictly causal seasonal-diurnal + forward-fill + train-median fallback for INPUTS ONLY."""
        out = df.copy()
        for col, fallback_med in self.train_medians_.items():
            if col in out.columns:
                s = out[col]
                if self.freq == "h":
                    s = s.fillna(s.shift(24)).fillna(s.shift(168))
                else:
                    s = s.fillna(s.shift(7))
                out[col] = s.ffill().fillna(fallback_med)
        return out

    def scale_target(self, y: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(y, dtype=float)
        return self.target_scaler_.transform(arr.reshape(-1, 1)).reshape(arr.shape)

    def inverse_scale_target(self, y_scaled: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(y_scaled, dtype=float)
        return self.target_scaler_.inverse_transform(arr.reshape(-1, 1)).reshape(arr.shape)

    def _resolve_gfs_d1_mask_strict(
        self,
        clean_df: pd.DataFrame,
        dispatch_indices: np.ndarray,
        target_indices: np.ndarray,
    ) -> np.ndarray:
        """Strictly verify archived GFS d1/d2 availability against unified dispatch time and target hours.

        Open-Meteo Previous Runs API stores only `previous_day1` (max causal lead `24 - delivery_lag` h)
        and `previous_day2` (max causal lead `48 - delivery_lag` h).
        - Hourly (`freq == 'h'`): compute exact lead hours from `utc_timestamp` (or index step) and
          reject ANY target hour with lead > `48 - delivery_lag` h.
        - Daily (`freq == 'D'`): target day `D` spans local `00:00..23:00` relative to `10:00` local
          dispatch on day `D_disp`, so its latest target hour has lead
          `max_hour_lead = 14 + 24 * (day_lead - 1) + 23 = 24 * day_lead + 13` hours.
          * For `day_lead == 1` (tomorrow): `max_hour_lead = 37h <= 43h` -> `previous_day2` is strictly causal.
          * For `day_lead >= 2` (days 2..7 of a 7-day daily forecast): `max_hour_lead >= 61h > 43h` ->
            `previous_day2` leaks future GFS runs issued AFTER dispatch! Raise ValueError so multi-day
            daily tasks MUST use a no-future-weather control (`NONE` or lagged `HIST_ERA5_5D`).
        """
        max_d1_lead_h = float(24 - self.nwp_delivery_lag_hours)
        max_d2_lead_h = float(48 - self.nwp_delivery_lag_hours)

        if self.freq == "h":
            if "utc_timestamp" in clean_df.columns:
                t_utc = pd.to_datetime(clean_df["utc_timestamp"], utc=True).to_numpy(dtype="datetime64[ns]")
                lead_h = (t_utc[target_indices] - t_utc[dispatch_indices]).astype("timedelta64[m]").astype(float) / 60.0
            else:
                lead_h = (target_indices - dispatch_indices).astype(float)
            if np.any(lead_h <= 0):
                raise ValueError("ARCHIVED_FORECAST_GFS requires strictly positive forecast lead time (> 0h).")
            if np.any(lead_h > max_d2_lead_h):
                worst = float(np.max(lead_h))
                raise ValueError(
                    f"ARCHIVED_FORECAST_GFS future-forecast leakage guard: target lead {worst:.1f}h exceeds "
                    f"previous_day2 causal horizon ({max_d2_lead_h:.1f}h at {self.nwp_delivery_lag_hours}h lag). "
                    f"Use a no-future-weather control (WeatherInfoMode.NONE or HIST_ERA5_5D) for multi-day horizons."
                )
            return lead_h <= max_d1_lead_h

        # Daily frequency (`freq == "D"`): verify latest hour (23:00 local) of every target calendar day
        if "local_date" in clean_df.columns:
            d_arr = pd.to_datetime(clean_df["local_date"]).to_numpy(dtype="datetime64[D]")
            day_lead = (d_arr[target_indices] - d_arr[dispatch_indices]).astype(int)
        else:
            day_lead = (target_indices - dispatch_indices).astype(int)
        if np.any(day_lead <= 0):
            raise ValueError("Daily ARCHIVED_FORECAST_GFS requires target day strictly after dispatch day.")
        # Assuming unified 10:00 AM local dispatch on dispatch day, latest hour (23:00) of target day is at 24*day_lead + 13h
        max_hour_lead = 24.0 * day_lead.astype(float) + 13.0
        if np.any(max_hour_lead > max_d2_lead_h):
            worst_days = int(np.max(day_lead))
            worst_h = float(np.max(max_hour_lead))
            raise ValueError(
                f"Daily multi-day GFS leakage guard: day_lead={worst_days}d (latest target hour lead {worst_h:.1f}h) "
                f"exceeds previous_day2 causal horizon ({max_d2_lead_h:.1f}h). Uniformly using previous_day2 on "
                f"horizon>1d leaks future NWP runs; use WeatherInfoMode.NONE or HIST_ERA5_5D instead."
            )
        # For day_lead == 1, hours 06:00..23:00 exceed 19h lead -> entire daily average must use previous_day2
        return np.zeros(len(target_indices), dtype=bool)

    def _extract_temperature(
        self,
        clean_df: pd.DataFrame,
        avail_indices: np.ndarray,
        dispatch_indices: np.ndarray,
        target_indices: np.ndarray,
        horizon_step: int,
    ) -> np.ndarray:
        mode = self.weather_info_mode
        temp_col = clean_df["temperature_c"].to_numpy(dtype=float)

        if mode == WeatherInfoMode.ARCHIVED_FORECAST_GFS:
            req_cols = ("fcst_temp_d1_c", "fcst_temp_d2_c")
            if not all(c in clean_df.columns for c in req_cols):
                raise ValueError(f"Missing archived GFS d1/d2 temperature columns; expected {req_cols}.")
            use_d1 = self._resolve_gfs_d1_mask_strict(clean_df, dispatch_indices, target_indices)
            t_d1 = clean_df["fcst_temp_d1_c"].to_numpy(dtype=float)[target_indices]
            t_d2 = clean_df["fcst_temp_d2_c"].to_numpy(dtype=float)[target_indices]
            t_arr = np.where(use_d1, t_d1, t_d2)
            if not np.all(np.isfinite(t_arr)):
                n_miss = int(np.sum(~np.isfinite(t_arr)))
                raise ValueError(f"ARCHIVED_FORECAST_GFS encountered {n_miss} missing forecast temperature rows!")
            return t_arr

        if mode == WeatherInfoMode.HIST_OBS_LAG:
            w_idx = (
                latest_causal_same_hour_indices(target_indices, avail_indices, period=24)
                if self.freq == "h"
                else avail_indices
            )
            assert np.all(w_idx <= avail_indices)
            return temp_col[w_idx]

        if mode == WeatherInfoMode.HIST_ERA5_5D:
            if self.freq == "h":
                era5_avail = dispatch_indices - self.era5_pub_lag_hours
                w_idx = latest_causal_same_hour_indices(target_indices, era5_avail, period=24)
            else:
                era5_avail = dispatch_indices - max(1, int(round(self.era5_pub_lag_hours / 24.0)))
                w_idx = era5_avail
            if np.any(w_idx < 0):
                raise ValueError("Insufficient history for ERA5 5-day publication lag.")
            assert np.all(w_idx <= era5_avail)
            return temp_col[w_idx]

        if mode == WeatherInfoMode.ORACLE_REALIZED_ERA5:
            return temp_col[target_indices]

        if mode == WeatherInfoMode.SCENARIO_PERTURBED:
            lead_days = horizon_step / 24.0 if self.freq == "h" else float(horizon_step)
            t_sig = self.scenario_temp_sigma_base_c + self.scenario_temp_sigma_per_day_c * lead_days
            t_raw = temp_col[target_indices]
            t_hat = np.empty_like(t_raw)
            for i, tidx in enumerate(target_indices):
                rng = np.random.default_rng(self.seed * 1_000_003 + horizon_step * 10_007 + int(tidx))
                t_hat[i] = t_raw[i] + rng.normal(0.0, t_sig)
            return t_hat

        raise ValueError(f"Unhandled weather_info_mode: {mode}")

    def _extract_aux_rh_rad(
        self,
        clean_df: pd.DataFrame,
        avail_indices: np.ndarray,
        dispatch_indices: np.ndarray,
        target_indices: np.ndarray,
        horizon_step: int,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        aux = self._resolve_aux_mode()
        if aux == AuxWeatherMode.NONE:
            return None, None

        n = len(clean_df)
        rh_col = (
            clean_df["relative_humidity_pct"].to_numpy(dtype=float)
            if "relative_humidity_pct" in clean_df.columns
            else np.full(n, 50.0, dtype=float)
        )
        rad_col = (
            clean_df["radiation_total"].to_numpy(dtype=float)
            if "radiation_total" in clean_df.columns
            else np.zeros(n, dtype=float)
        )

        if aux == AuxWeatherMode.ERA5_5D_LAG:
            if self.freq == "h":
                era5_avail = dispatch_indices - self.era5_pub_lag_hours
                w_idx = latest_causal_same_hour_indices(target_indices, era5_avail, period=24)
            else:
                era5_avail = dispatch_indices - max(1, int(round(self.era5_pub_lag_hours / 24.0)))
                w_idx = era5_avail
            if np.any(w_idx < 0):
                raise ValueError("Insufficient history for ERA5 5-day lag on RH/radiation.")
            assert np.all(w_idx <= era5_avail)
            return rh_col[w_idx], rad_col[w_idx]

        if aux == AuxWeatherMode.OBS_SAMEHOUR_BACKTEST:
            w_idx = (
                latest_causal_same_hour_indices(target_indices, avail_indices, period=24)
                if self.freq == "h"
                else avail_indices
            )
            assert np.all(w_idx <= avail_indices)
            return rh_col[w_idx], rad_col[w_idx]

        if aux == AuxWeatherMode.ARCHIVED_GFS_FORECAST:
            req = ("fcst_rh_d1_pct", "fcst_rad_d1", "fcst_rh_d2_pct", "fcst_rad_d2")
            if not all(c in clean_df.columns for c in req):
                raise ValueError(f"Missing archived GFS RH/radiation columns; expected {req}.")
            use_d1 = self._resolve_gfs_d1_mask_strict(clean_df, dispatch_indices, target_indices)
            rh_arr = np.where(
                use_d1,
                clean_df["fcst_rh_d1_pct"].to_numpy(dtype=float)[target_indices],
                clean_df["fcst_rh_d2_pct"].to_numpy(dtype=float)[target_indices],
            )
            rad_arr = np.where(
                use_d1,
                clean_df["fcst_rad_d1"].to_numpy(dtype=float)[target_indices],
                clean_df["fcst_rad_d2"].to_numpy(dtype=float)[target_indices],
            )
            if not (np.all(np.isfinite(rh_arr)) and np.all(np.isfinite(rad_arr))):
                raise ValueError("ARCHIVED_GFS_FORECAST encountered missing RH/radiation forecast rows!")
            return rh_arr, rad_arr

        if aux == AuxWeatherMode.EXPOST_ERA5:
            rh_raw = rh_col[target_indices]
            rad_raw = rad_col[target_indices]
            if self.weather_info_mode == WeatherInfoMode.SCENARIO_PERTURBED:
                rh_hat = np.empty_like(rh_raw)
                rad_hat = np.empty_like(rad_raw)
                for i, tidx in enumerate(target_indices):
                    rng = np.random.default_rng(self.seed * 2_000_003 + horizon_step * 10_007 + int(tidx))
                    rh_hat[i] = float(np.clip(rh_raw[i] + rng.normal(0.0, self.scenario_rh_sigma_pct), 0.0, 100.0))
                    rad_scale = max(1.0, abs(rad_raw[i]) * self.scenario_rad_rel_sigma)
                    rad_hat[i] = max(0.0, rad_raw[i] + rng.normal(0.0, rad_scale))
                return rh_hat, rad_hat
            return rh_raw, rad_raw

        raise ValueError(f"Unhandled aux_weather_mode: {aux}")

    def _encode_weather_features(
        self,
        temp_c: np.ndarray,
        rh_pct: np.ndarray | None,
        rad: np.ndarray | None,
        is_weekend: np.ndarray,
    ) -> tuple[list[np.ndarray], list[str]]:
        """One-at-a-time independent weather feature representations."""
        spec = self.weather_feature_spec
        if spec == WeatherFeatureSpec.NONE or self.weather_info_mode == WeatherInfoMode.NONE:
            return [], []

        cols: list[np.ndarray] = []
        names: list[str] = []

        if spec == WeatherFeatureSpec.RAW_LINEAR:
            cols.append(temp_c)
            names.append("temperature_c")
        elif spec == WeatherFeatureSpec.QUADRATIC:
            cols.extend([temp_c, temp_c ** 2])
            names.extend(["temperature_c", "temperature_c_sq"])
        elif spec == WeatherFeatureSpec.SPLINE:
            if self.temp_spline_ is None:
                raise RuntimeError("temp_spline_ was not fitted; call fit(train_df) with WeatherFeatureSpec.SPLINE.")
            sp = self.temp_spline_.transform(temp_c.reshape(-1, 1))
            for j in range(sp.shape[1]):
                cols.append(sp[:, j])
                names.append(f"temp_spline_{j}")
        elif spec == WeatherFeatureSpec.PHYSICAL_HDD_CDD:
            hdd = np.maximum(0.0, self.hdd_base_temp_c - temp_c)
            cdd = np.maximum(0.0, temp_c - self.cdd_base_temp_c)
            cols.extend([hdd, cdd])
            names.extend(["hdd", "cdd"])
        elif spec == WeatherFeatureSpec.PHYSICAL_HDD_CDD_INTERACT:
            hdd = np.maximum(0.0, self.hdd_base_temp_c - temp_c)
            cdd = np.maximum(0.0, temp_c - self.cdd_base_temp_c)
            cols.extend([hdd, cdd, hdd ** 2, cdd ** 2, is_weekend * hdd, is_weekend * cdd])
            names.extend(["hdd", "cdd", "hdd_sq", "cdd_sq", "weekend_x_hdd", "weekend_x_cdd"])
            if rh_pct is not None:
                cols.append(cdd * (rh_pct / 100.0))
                names.append("cdd_x_humidity")
        else:
            raise ValueError(f"Unhandled weather_feature_spec: {spec}")

        if rh_pct is not None and rad is not None:
            cols.extend([rh_pct, rad])
            names.extend(["relative_humidity_pct", "radiation_total"])

        return cols, names

    def _build_calendar_features(
        self, clean_df: pd.DataFrame, target_indices: np.ndarray
    ) -> tuple[list[np.ndarray], list[str]]:
        if not self.include_calendar:
            return [], []

        dow = clean_df["local_dayofweek"].to_numpy(dtype=float)[target_indices]
        doy = clean_df["local_dayofyear"].to_numpy(dtype=float)[target_indices]
        is_wknd = clean_df["is_weekend"].to_numpy(dtype=float)[target_indices]
        is_hol = clean_df["is_holiday"].to_numpy(dtype=float)[target_indices]

        cols = [
            is_wknd,
            is_hol,
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
        ]
        names = ["is_weekend", "is_holiday", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]

        if self.freq == "h":
            hr = clean_df["local_hour"].to_numpy(dtype=float)[target_indices]
            for k in (1, 2, 3):
                cols.append(np.sin(2.0 * np.pi * k * hr / 24.0))
                names.append(f"hr_sin_{k}")
                cols.append(np.cos(2.0 * np.pi * k * hr / 24.0))
                names.append(f"hr_cos_{k}")
            wk_hr = dow * 24.0 + hr
            for k in (1, 2):
                cols.append(np.sin(2.0 * np.pi * k * wk_hr / 168.0))
                names.append(f"wk_sin_{k}")
                cols.append(np.cos(2.0 * np.pi * k * wk_hr / 168.0))
                names.append(f"wk_cos_{k}")

        return cols, names

    def _append_compact_aligned_load(
        self,
        load_clean: np.ndarray,
        avail: np.ndarray,
        targets: np.ndarray,
        feature_cols: list[np.ndarray],
        feature_names: list[str],
        skip_raw_lags_under_168: bool = False,
    ) -> None:
        same_hr_1 = latest_causal_same_hour_indices(targets, avail, period=24)
        same_hr_2 = same_hr_1 - 24
        same_hr_w1 = latest_causal_same_hour_indices(targets, avail, period=168)
        same_hr_w2 = same_hr_w1 - 168
        for name, idx in [
            ("load_target_same_hr_latest", same_hr_1),
            ("load_target_same_hr_prev2d", same_hr_2),
            ("load_target_same_hr_prev1w", same_hr_w1),
            ("load_target_same_hr_prev2w", same_hr_w2),
        ]:
            assert np.all(idx >= 0) and np.all(idx <= avail), f"Lag invariant failed for {name}"
            feature_cols.append(load_clean[idx])
            feature_names.append(name)

        if not skip_raw_lags_under_168:
            for lag in (0, 1, 2, 3, 24, 48, 168):
                idx = avail - lag
                assert np.all(idx >= 0) and np.all(idx <= avail)
                feature_cols.append(load_clean[idx])
                feature_names.append(f"load_avail_lag_{lag}")
        else:
            idx168 = avail - 168
            assert np.all(idx168 >= 0)
            feature_cols.append(load_clean[idx168])
            feature_names.append("load_avail_lag_168")

        roll_24_mean = pd.Series(load_clean).rolling(24, min_periods=1).mean().to_numpy()
        roll_24_std = pd.Series(load_clean).rolling(24, min_periods=1).std().fillna(0.0).to_numpy()
        roll_168_mean = pd.Series(load_clean).rolling(168, min_periods=1).mean().to_numpy()
        feature_cols.extend([roll_24_mean[avail], roll_24_std[avail], roll_168_mean[avail]])
        feature_names.extend(["load_avail_rollmean_24", "load_avail_rollstd_24", "load_avail_rollmean_168"])

    def build_dispatch_step_xy(
        self,
        df: pd.DataFrame,
        load_avail_indices: np.ndarray,
        dispatch_indices: np.ndarray,
        target_indices: np.ndarray,
        horizon_step: int,
    ) -> SupervisedMatrices:
        """Build strictly causal X and RAW unimputed y_raw for fixed dispatch origins & targets."""
        self._check_fitted()
        avail = np.asarray(load_avail_indices, dtype=int)
        disp = np.asarray(dispatch_indices, dtype=int)
        targets = np.asarray(target_indices, dtype=int)

        if not (len(avail) == len(disp) == len(targets)):
            raise ValueError("load_avail_indices, dispatch_indices, and target_indices must match in length.")
        if np.any(avail > disp) or np.any(disp >= targets):
            raise ValueError("Temporal violation: must satisfy load_avail <= dispatch < target.")

        clean = self.impute_causal_inputs(df)
        load_clean = clean["load_mw"].to_numpy(dtype=float)
        y_raw = df["load_mw"].to_numpy(dtype=float)[targets]
        y_valid_mask = np.isfinite(y_raw)

        feature_cols: list[np.ndarray] = []
        feature_names: list[str] = []

        if self.freq == "h":
            if self.load_history_mode == LoadHistoryMode.PURE_168H:
                # Purely the 168 raw hourly observations [avail - 167 .. avail] (no extra summaries)
                if np.any(avail < 167):
                    raise ValueError("Insufficient history for PURE_168H load window.")
                for lag in range(168):
                    idx = avail - lag
                    assert np.all(idx <= avail)
                    feature_cols.append(load_clean[idx])
                    feature_names.append(f"load_avail_lag_{lag}")
            elif self.load_history_mode in (LoadHistoryMode.FULL_168H, LoadHistoryMode.NESTED_168H_PLUS_ALIGNED):
                # Strict superset nesting COMPACT_ALIGNED inside all 168 raw hourly lags
                if np.any(avail < 168):
                    raise ValueError("Insufficient history for NESTED_168H_PLUS_ALIGNED load window.")
                for lag in range(168):
                    idx = avail - lag
                    assert np.all(idx <= avail)
                    feature_cols.append(load_clean[idx])
                    feature_names.append(f"load_avail_lag_{lag}")
                self._append_compact_aligned_load(
                    load_clean, avail, targets, feature_cols, feature_names, skip_raw_lags_under_168=True
                )
            else:
                self._append_compact_aligned_load(
                    load_clean, avail, targets, feature_cols, feature_names, skip_raw_lags_under_168=False
                )
        else:
            for lag in (0, 1, 2, 3, 6, 7, 13, 14, 21, 27):
                idx = avail - lag
                assert np.all(idx >= 0) and np.all(idx <= avail)
                feature_cols.append(load_clean[idx])
                feature_names.append(f"load_avail_lag_{lag}")
            same_dow = latest_causal_same_hour_indices(targets, avail, period=7)
            feature_cols.append(load_clean[same_dow])
            feature_names.append("load_target_same_dow_latest")
            roll_7_mean = pd.Series(load_clean).rolling(7, min_periods=1).mean().to_numpy()
            roll_28_mean = pd.Series(load_clean).rolling(28, min_periods=1).mean().to_numpy()
            feature_cols.extend([roll_7_mean[avail], roll_28_mean[avail]])
            feature_names.extend(["load_avail_rollmean_7", "load_avail_rollmean_28"])

        cal_cols, cal_names = self._build_calendar_features(clean, targets)
        feature_cols.extend(cal_cols)
        feature_names.extend(cal_names)

        if self.weather_info_mode != WeatherInfoMode.NONE and self.weather_feature_spec != WeatherFeatureSpec.NONE:
            t_w = self._extract_temperature(
                clean, avail, disp, targets, horizon_step=horizon_step
            )
            rh_w, rad_w = self._extract_aux_rh_rad(
                clean, avail, disp, targets, horizon_step=horizon_step
            )
            is_wknd = clean["is_weekend"].to_numpy(dtype=float)[targets]
            w_cols, w_names = self._encode_weather_features(t_w, rh_w, rad_w, is_wknd)
            feature_cols.extend(w_cols)
            feature_names.extend(w_names)

        X = np.column_stack(feature_cols).astype(float)
        return SupervisedMatrices(
            X=X,
            y_raw=y_raw.astype(float),
            y_valid_mask=y_valid_mask,
            feature_names=feature_names,
            load_avail_indices=avail,
            dispatch_indices=disp,
            target_indices=targets,
            horizon_step=horizon_step,
        )

    def fit_transform_features(self, X_train: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.feature_scaler_.fit_transform(np.asarray(X_train, dtype=float))

    def transform_features(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.feature_scaler_.transform(np.asarray(X, dtype=float))
