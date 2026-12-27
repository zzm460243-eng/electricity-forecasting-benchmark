"""Automated Anti-Leakage, Publication-Delay, Raw-Target & Feature-Ablation Unit Tests (Station 1.5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.pipeline import (
    FoldFeaturePipeline,
    LoadHistoryMode,
    WeatherFeatureSpec,
    WeatherInfoMode,
    latest_causal_same_hour_indices,
)
from src.splits.leaky_baselines import leaky_global_scale
from src.splits.rolling_origin import (
    assert_disjoint_schedules,
    assert_fold_integrity,
    build_day_ahead_dispatch_schedule,
    generate_rolling_origin_folds,
    get_strict_partition_origins,
    slice_schedule_by_date,
)


def _make_synthetic_hourly(n_days: int = 35, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_days * 24
    utc_dt = pd.date_range("2024-01-01T05:00:00Z", periods=n, freq="h", tz="UTC")
    local_dt = utc_dt.tz_convert("America/New_York")
    hr = local_dt.hour.to_numpy()
    t = np.arange(n, dtype=float)

    temp = 10.0 + 6.0 * np.sin(2 * np.pi * (hr - 8) / 24.0) + rng.normal(0, 1.0, n)
    rh = np.clip(60.0 + 15.0 * np.cos(2 * np.pi * hr / 24.0) + rng.normal(0, 3.0, n), 10.0, 99.0)
    rad = np.maximum(0.0, 450.0 * np.sin(2 * np.pi * (hr - 6) / 24.0))
    load = 12000.0 + 2000.0 * np.sin(2 * np.pi * (hr - 7) / 24.0) + 120.0 * np.maximum(0.0, 18.0 - temp) + rng.normal(0, 150.0, n)

    df = pd.DataFrame(
        {
            "utc_timestamp": utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "load_mw": load,
            "temperature_c": temp,
            "relative_humidity_pct": rh,
            "radiation_total": rad,
            "fcst_temp_d1_c": temp + 10.0,
            "fcst_rh_d1_pct": np.clip(rh + 1.0, 0.0, 100.0),
            "fcst_rad_d1": np.maximum(0.0, rad + 1.0),
            "fcst_temp_d2_c": temp + 20.0,
            "fcst_rh_d2_pct": np.clip(rh + 2.0, 0.0, 100.0),
            "fcst_rad_d2": np.maximum(0.0, rad + 2.0),
            "local_date": local_dt.strftime("%Y-%m-%d"),
            "local_year": local_dt.year.to_numpy(),
            "local_month": local_dt.month.to_numpy(),
            "local_day": local_dt.day.to_numpy(),
            "local_hour": hr,
            "local_dayofweek": local_dt.dayofweek.to_numpy(),
            "local_dayofyear": local_dt.dayofyear.to_numpy(),
            "is_weekend": (local_dt.dayofweek >= 5).astype(int),
            "is_holiday": np.zeros(n, dtype=int),
        }
    )
    # Inject a realistic multi-hour load outage to test raw-target protection
    df.loc[df.index[-48:-24], "load_mw"] = np.nan
    return df


def test_day_ahead_dispatch_schedule_respects_eia_pub_buffer() -> None:
    df = _make_synthetic_hourly(n_days=35)
    sched = build_day_ahead_dispatch_schedule(
        df, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )
    assert len(sched) >= 15
    # Verify every dispatch row is local_hour == 10 and load_avail row is local_hour == 7
    assert np.all(df.loc[sched.dispatch_indices, "local_hour"].to_numpy() == 10)
    assert np.all(df.loc[sched.load_avail_indices, "local_hour"].to_numpy() == 7)
    # Verify strict temporal order: load_avail < dispatch < target_hour_00
    assert np.all(sched.load_avail_indices < sched.dispatch_indices)
    assert np.all(sched.dispatch_indices < sched.target_indices_2d[:, 0])

    s1 = slice_schedule_by_date(sched, "2024-01-17", "2024-01-23")
    s2 = slice_schedule_by_date(sched, "2024-01-25", "2024-02-02")
    assert_disjoint_schedules(s1, s2)

    # Confirm 0-day seam (`s1_tight` ending 2024-01-24 before 2024-01-25 dispatch at 2024-01-24 10:00) is rejected!
    s1_tight = slice_schedule_by_date(sched, "2024-01-17", "2024-01-24")
    with pytest.raises(AssertionError, match="Dispatch seam overlap"):
        assert_disjoint_schedules(s1_tight, s2)


@pytest.mark.parametrize(
    "w_mode",
    [WeatherInfoMode.NONE, WeatherInfoMode.HIST_OBS_LAG, WeatherInfoMode.HIST_ERA5_5D],
)
def test_publication_delay_canary_perturbing_unavailable_current_and_future_rows(
    w_mode: WeatherInfoMode,
) -> None:
    """Perturbing ALL values unavailable at dispatch (including dispatch hour itself!) leaves X bit-identical."""
    df_a = _make_synthetic_hourly(n_days=35)
    sched = build_day_ahead_dispatch_schedule(
        df_a, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )
    k = len(sched) - 3
    avail_idx = int(sched.load_avail_indices[k])
    disp_idx = int(sched.dispatch_indices[k])
    target_idx = int(sched.target_indices_2d[k, 15])  # Tomorrow 15:00 local time

    df_b = df_a.copy()
    # Corrupt ALL load strictly after load_avail_idx (INCLUDING the dispatch hour itself!)
    df_b.loc[avail_idx + 1 :, "load_mw"] = 9.99e8
    if w_mode == WeatherInfoMode.HIST_ERA5_5D:
        # Corrupt ALL ERA5 weather within the 5-day (120h) ECMWF publication delay window AND future
        df_b.loc[disp_idx - 119 :, ["temperature_c", "relative_humidity_pct", "radiation_total"]] = -999.0
    else:
        # Corrupt ALL weather strictly after load_avail_idx
        df_b.loc[avail_idx + 1 :, ["temperature_c", "relative_humidity_pct", "radiation_total"]] = -999.0

    spec = WeatherFeatureSpec.NONE if w_mode == WeatherInfoMode.NONE else WeatherFeatureSpec.QUADRATIC
    train_cut = int(sched.load_avail_indices[0]) - 24

    pipe_a = FoldFeaturePipeline(
        freq="h", weather_info_mode=w_mode, weather_feature_spec=spec
    ).fit(df_a.iloc[:train_cut])
    pipe_b = FoldFeaturePipeline(
        freq="h", weather_info_mode=w_mode, weather_feature_spec=spec
    ).fit(df_b.iloc[:train_cut])

    mat_a = pipe_a.build_dispatch_step_xy(
        df_a, np.array([avail_idx]), np.array([disp_idx]), np.array([target_idx]), horizon_step=16
    )
    mat_b = pipe_b.build_dispatch_step_xy(
        df_b, np.array([avail_idx]), np.array([disp_idx]), np.array([target_idx]), horizon_step=16
    )
    np.testing.assert_array_equal(mat_a.X, mat_b.X)
    assert mat_a.y_raw[0] != mat_b.y_raw[0]

    # Contrast: leaky global scaling DOES get contaminated by future mutation
    s_a, _ = leaky_global_scale(df_a["load_mw"].ffill().fillna(0).to_numpy())
    s_b, _ = leaky_global_scale(df_b["load_mw"].ffill().fillna(0).to_numpy())
    assert not np.allclose(s_a[:train_cut], s_b[:train_cut])


def test_missing_targets_never_polluted_by_input_imputation() -> None:
    """Missing raw load targets MUST stay NaN with y_valid_mask=False (never forward-filled!)."""
    df = _make_synthetic_hourly(n_days=35)
    sched = build_day_ahead_dispatch_schedule(
        df, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )
    pipe = FoldFeaturePipeline(freq="h", weather_info_mode=WeatherInfoMode.NONE).fit(df.iloc[:400])
    # Second-to-last day has injected 24h NaN outage
    mat = pipe.build_dispatch_step_xy(
        df,
        sched.load_avail_indices,
        sched.dispatch_indices,
        sched.target_indices_2d[:, 12],
        horizon_step=13,
    )
    assert np.all(np.isfinite(mat.X))  # Inputs causally imputed
    assert not np.all(mat.y_valid_mask)  # Missing target explicitly masked!
    assert np.all(np.isnan(mat.y_raw[~mat.y_valid_mask]))
    assert mat.missing_target_rate > 0.0


def test_target_aligned_lags_and_full_168h_matched_history() -> None:
    df = _make_synthetic_hourly(n_days=35)
    sched = build_day_ahead_dispatch_schedule(
        df, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )
    pipe_compact = FoldFeaturePipeline(
        freq="h", load_history_mode=LoadHistoryMode.COMPACT_ALIGNED
    ).fit(df.iloc[:400])
    pipe_pure = FoldFeaturePipeline(
        freq="h", load_history_mode=LoadHistoryMode.PURE_168H
    ).fit(df.iloc[:400])
    pipe_nested = FoldFeaturePipeline(
        freq="h", load_history_mode=LoadHistoryMode.NESTED_168H_PLUS_ALIGNED
    ).fit(df.iloc[:400])

    t_idx = sched.target_indices_2d[:5, 15]
    mat_c = pipe_compact.build_dispatch_step_xy(
        df, sched.load_avail_indices[:5], sched.dispatch_indices[:5], t_idx, horizon_step=16
    )
    mat_p = pipe_pure.build_dispatch_step_xy(
        df, sched.load_avail_indices[:5], sched.dispatch_indices[:5], t_idx, horizon_step=16
    )
    mat_n = pipe_nested.build_dispatch_step_xy(
        df, sched.load_avail_indices[:5], sched.dispatch_indices[:5], t_idx, horizon_step=16
    )
    assert "load_target_same_hr_latest" in mat_c.feature_names
    assert "load_target_same_hr_prev1w" in mat_c.feature_names
    assert sum(n.startswith("load_avail_lag_") for n in mat_p.feature_names) == 168
    assert set(mat_c.feature_names).issubset(set(mat_n.feature_names))
    assert set(mat_p.feature_names).issubset(set(mat_n.feature_names))

    # Verify exact diurnal alignment: at 07:00 avail predicting tomorrow 15:00, latest same-hr is yesterday 15:00 (-48h)
    same_hr = latest_causal_same_hour_indices(t_idx, sched.load_avail_indices[:5], period=24)
    assert np.all(df.loc[same_hr, "local_hour"].to_numpy() == 15)
    assert np.all(same_hr <= sched.load_avail_indices[:5])


def test_one_at_a_time_weather_feature_specs_and_scenario_humidity_noise() -> None:
    df = _make_synthetic_hourly(n_days=35)
    sched = build_day_ahead_dispatch_schedule(
        df, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )
    a, d, t = sched.load_avail_indices[:5], sched.dispatch_indices[:5], sched.target_indices_2d[:5, 14]

    expected_cols = {
        WeatherFeatureSpec.RAW_LINEAR: {"temperature_c", "relative_humidity_pct", "radiation_total"},
        WeatherFeatureSpec.QUADRATIC: {"temperature_c", "temperature_c_sq", "relative_humidity_pct"},
        WeatherFeatureSpec.PHYSICAL_HDD_CDD: {"hdd", "cdd", "relative_humidity_pct"},
        WeatherFeatureSpec.PHYSICAL_HDD_CDD_INTERACT: {"hdd", "cdd", "hdd_sq", "cdd_sq", "cdd_x_humidity"},
    }
    for spec, req in expected_cols.items():
        pipe = FoldFeaturePipeline(
            freq="h", weather_info_mode=WeatherInfoMode.HIST_OBS_LAG, weather_feature_spec=spec
        ).fit(df.iloc[:400])
        mat = pipe.build_dispatch_step_xy(df, a, d, t, horizon_step=15)
        assert req.issubset(set(mat.feature_names))
        if spec == WeatherFeatureSpec.PHYSICAL_HDD_CDD:
            # Must NOT bundle hdd_sq or weekend interactions in pure 2-param HDD/CDD!
            assert "hdd_sq" not in mat.feature_names
            assert "cdd_x_humidity" not in mat.feature_names

    # Spline spec fitted strictly on train fold
    pipe_sp = FoldFeaturePipeline(
        freq="h", weather_info_mode=WeatherInfoMode.HIST_OBS_LAG, weather_feature_spec=WeatherFeatureSpec.SPLINE
    ).fit(df.iloc[:400])
    mat_sp = pipe_sp.build_dispatch_step_xy(df, a, d, t, horizon_step=15)
    assert any(n.startswith("temp_spline_") for n in mat_sp.feature_names)

    # Scenario perturbation MUST perturb humidity as well as temperature!
    pipe_scen = FoldFeaturePipeline(
        freq="h",
        weather_info_mode=WeatherInfoMode.SCENARIO_PERTURBED,
        weather_feature_spec=WeatherFeatureSpec.RAW_LINEAR,
    ).fit(df.iloc[:400])
    pipe_orac = FoldFeaturePipeline(
        freq="h",
        weather_info_mode=WeatherInfoMode.ORACLE_REALIZED_ERA5,
        weather_feature_spec=WeatherFeatureSpec.RAW_LINEAR,
    ).fit(df.iloc[:400])
    m_sc = pipe_scen.build_dispatch_step_xy(df, a, d, t, horizon_step=15)
    m_or = pipe_orac.build_dispatch_step_xy(df, a, d, t, horizon_step=15)
    rh_idx = m_sc.feature_names.index("relative_humidity_pct")
    assert not np.allclose(m_sc.X[:, rh_idx], m_or.X[:, rh_idx])


def test_rolling_origin_strict_chronology_and_partition_origins() -> None:
    dates = pd.date_range("2021-01-01", periods=400, freq="D").strftime("%Y-%m-%d")
    df = pd.DataFrame({"local_date": dates, "load_mw": np.arange(400, dtype=float)})
    folds = generate_rolling_origin_folds(
        df, "local_date", train_len=180, val_len=56, test_len=28, n_folds=3, embargo=2
    )
    for f in folds:
        assert_fold_integrity(df, f, "local_date")
    origins = get_strict_partition_origins(0, 200, max_lag=27, horizon_step=7)
    assert (origins + 7).max() == 199 < 200


def test_archived_gfs_switches_d1_vs_d2_by_nwp_delivery_lag_and_rejects_gaps() -> None:
    """At 10:00 dispatch (+5h NWP lag), lead<=19h uses d1 (+10C sentinel), lead>19h uses d2 (+20C sentinel)."""
    df = _make_synthetic_hourly(n_days=35)
    sched = build_day_ahead_dispatch_schedule(
        df, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )
    pipe = FoldFeaturePipeline(
        freq="h",
        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
        weather_feature_spec=WeatherFeatureSpec.RAW_LINEAR,
        nwp_delivery_lag_hours=5,
    ).fit(df.iloc[:400])

    # Target hour 00:00 (lead = 14h <= 19h) -> must pick d1 (temp + 10.0)
    m_early = pipe.build_dispatch_step_xy(
        df, sched.load_avail_indices[:3], sched.dispatch_indices[:3], sched.target_indices_2d[:3, 0], horizon_step=1
    )
    t_idx_early = m_early.feature_names.index("temperature_c")
    np.testing.assert_allclose(
        m_early.X[:, t_idx_early], df.loc[sched.target_indices_2d[:3, 0], "temperature_c"].to_numpy() + 10.0
    )

    # Target hour 15:00 (lead = 29h > 19h) -> must pick d2 (temp + 20.0), NEVER post-dispatch d1!
    m_late = pipe.build_dispatch_step_xy(
        df, sched.load_avail_indices[:3], sched.dispatch_indices[:3], sched.target_indices_2d[:3, 15], horizon_step=16
    )
    np.testing.assert_allclose(
        m_late.X[:, t_idx_early], df.loc[sched.target_indices_2d[:3, 15], "temperature_c"].to_numpy() + 20.0
    )

    # Missing archived forecast must raise ValueError rather than silently forward-filling!
    df_gap = df.copy()
    df_gap.loc[sched.target_indices_2d[0, 15], "fcst_temp_d2_c"] = np.nan
    with pytest.raises(ValueError, match="missing forecast"):
        pipe.build_dispatch_step_xy(
            df_gap, sched.load_avail_indices[:3], sched.dispatch_indices[:3], sched.target_indices_2d[:3, 15], horizon_step=16
        )

    # Hourly lead > 43h (e.g., 44h ahead from dispatch) MUST raise ValueError (exceeds previous_day2!)
    with pytest.raises(ValueError, match="future-forecast leakage guard"):
        pipe.build_dispatch_step_xy(
            df, sched.load_avail_indices[:3], sched.dispatch_indices[:3], sched.dispatch_indices[:3] + 44, horizon_step=44
        )


def test_daily_multiday_gfs_leakage_guard_and_no_future_weather_fallback() -> None:
    """Daily 7-day forecast MUST reject GFS for horizon>=2d (previous_day2 leaks future runs), while allowing day-1 & NONE/HIST_ERA5_5D."""
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    n = len(dates)
    rng = np.random.default_rng(7)
    temp = 15.0 + 5.0 * np.sin(np.arange(n) / 7.0)
    df_d = pd.DataFrame(
        {
            "local_date": dates.strftime("%Y-%m-%d"),
            "load_mw": 45000.0 + 1000.0 * rng.normal(size=n),
            "temperature_c": temp,
            "relative_humidity_pct": np.full(n, 60.0),
            "radiation_total": np.full(n, 200.0),
            "fcst_temp_d1_c": temp + 1.0,
            "fcst_temp_d2_c": temp + 2.0,
            "local_year": dates.year,
            "local_month": dates.month,
            "local_day": dates.day,
            "local_dayofweek": dates.dayofweek,
            "local_dayofyear": dates.dayofyear,
            "is_weekend": (dates.dayofweek >= 5).astype(int),
            "is_holiday": np.zeros(n, dtype=int),
        }
    )
    disp = np.array([35, 36, 37])
    avail = disp - 1

    # 1. GFS is valid ONLY for day_lead == 1 (latest hour 37h <= 43h), using previous_day2 (+2C sentinel)
    pipe_gfs = FoldFeaturePipeline(
        freq="D",
        weather_info_mode=WeatherInfoMode.ARCHIVED_FORECAST_GFS,
        weather_feature_spec=WeatherFeatureSpec.RAW_LINEAR,
        nwp_delivery_lag_hours=5,
    ).fit(df_d.iloc[:30])
    m_h1 = pipe_gfs.build_dispatch_step_xy(df_d, avail, disp, disp + 1, horizon_step=1)
    t_col = m_h1.feature_names.index("temperature_c")
    np.testing.assert_allclose(m_h1.X[:, t_col], temp[disp + 1] + 2.0)

    # 2. For day_lead == 2..7 (e.g., h=2 and h=7), GFS MUST raise ValueError (previous_day2 leaks future NWP runs!)
    for h_bad in (2, 7):
        with pytest.raises(ValueError, match="Daily multi-day GFS leakage guard"):
            pipe_gfs.build_dispatch_step_xy(df_d, avail, disp, disp + h_bad, horizon_step=h_bad)

    # 3. No-future-weather controls (`NONE` and `HIST_ERA5_5D`) succeed cleanly for h=7 without future leakage
    for safe_mode in (WeatherInfoMode.NONE, WeatherInfoMode.HIST_ERA5_5D):
        spec = WeatherFeatureSpec.NONE if safe_mode == WeatherInfoMode.NONE else WeatherFeatureSpec.QUADRATIC
        pipe_safe = FoldFeaturePipeline(
            freq="D", weather_info_mode=safe_mode, weather_feature_spec=spec
        ).fit(df_d.iloc[:30])
        m_h7 = pipe_safe.build_dispatch_step_xy(df_d, avail, disp, disp + 7, horizon_step=7)
        assert m_h7.X.shape[0] == 3 and np.all(np.isfinite(m_h7.X))
