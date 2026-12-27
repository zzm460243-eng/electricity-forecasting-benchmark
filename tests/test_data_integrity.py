"""Data integrity tests validating pure ERA5, archived GFS forecasts, and 2024/2025 schedules."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import resolve_project_path
from src.splits.rolling_origin import (
    assert_disjoint_schedules,
    build_day_ahead_dispatch_schedule,
    slice_schedule_by_date,
)


def _skip_if_missing(path) -> None:
    if not path.exists():
        pytest.skip(f"Processed dataset not found yet: {path}")


@pytest.mark.parametrize(
    "grid,pmin,pmax",
    [
        ("isne", 5_000.0, 35_000.0),
        ("erco", 15_000.0, 105_000.0),
    ],
)
def test_us_eia930_pure_era5_and_gfs_forecast_integrity(grid: str, pmin: float, pmax: float) -> None:
    hourly_main_path = resolve_project_path(f"data/processed/{grid}_hourly_2021_2025.csv")
    daily_main_path = resolve_project_path(f"data/processed/{grid}_daily_2021_2025.csv")
    hourly_full_path = resolve_project_path(f"data/processed/{grid}_hourly_2019_2025.csv")
    _skip_if_missing(hourly_main_path)
    _skip_if_missing(daily_main_path)
    _skip_if_missing(hourly_full_path)

    hourly = pd.read_csv(hourly_main_path)
    daily = pd.read_csv(daily_main_path)
    full_hourly = pd.read_csv(hourly_full_path)

    # Complete local 2021–2025 calendar years: 1826 local days (2024 is leap year)
    assert len(daily) == 1826
    assert daily["local_date"].iloc[0] == "2021-01-01"
    assert daily["local_date"].iloc[-1] == "2025-12-31"
    assert len(hourly) == 43824
    assert len(full_hourly) == 61368

    # Strictly monotonic uniform 1-hour UTC grid
    h_ts = pd.to_datetime(hourly["utc_timestamp"], utc=True)
    assert h_ts.is_monotonic_increasing
    assert not h_ts.duplicated().any()
    assert (h_ts.diff().dropna() == pd.Timedelta(hours=1)).all()

    # Physical bounds & pure ERA5 completeness
    assert hourly["load_mw"].dropna().min() >= pmin
    assert hourly["load_mw"].dropna().max() <= pmax
    assert hourly["temperature_c"].isna().sum() == 0
    assert hourly["relative_humidity_pct"].isna().sum() == 0

    # Archived GFS previous_day1 & previous_day2 forecasts must be 100% complete across all of 2025!
    h25 = hourly[hourly["local_year"] == 2025]
    assert h25["fcst_temp_d1_c"].isna().sum() == 0
    assert h25["fcst_temp_d2_c"].isna().sum() == 0
    assert h25["fcst_rh_d1_pct"].isna().sum() == 0
    assert h25["fcst_rh_d2_pct"].isna().sum() == 0

    # Explicit raw missingness flag preserved
    assert (hourly["load_is_missing"] == hourly["load_mw"].isna().astype(int)).all()


@pytest.mark.parametrize("grid", ["isne", "erco"])
def test_real_2024_dev_and_2025_full_year_dispatch_schedules(grid: str) -> None:
    hourly_path = resolve_project_path(f"data/processed/{grid}_hourly_2021_2025.csv")
    _skip_if_missing(hourly_path)

    hourly = pd.read_csv(hourly_path)
    sched = build_day_ahead_dispatch_schedule(
        hourly, local_dispatch_hour=10, load_pub_buffer_hours=2, min_history_hours=360
    )

    # Enforce >= 1-day seam gap so preceding target_max <= next load_avail_min (zero dispatch seam overlap)
    train_s = slice_schedule_by_date(sched, "2021-01-01", "2023-12-30")
    tune_s = slice_schedule_by_date(sched, "2024-01-01", "2024-08-30")
    cal_s = slice_schedule_by_date(sched, "2024-09-01", "2024-12-30")
    test_s = slice_schedule_by_date(sched, "2025-01-01", "2025-12-31")

    assert_disjoint_schedules(train_s, tune_s, cal_s, test_s)
    # 2025 has 365 days minus 2 DST transition days (23h spring, 25h fall) = 363 complete 24h days
    assert len(test_s) == 363
    assert len(tune_s) >= 240
    assert len(cal_s) >= 119
