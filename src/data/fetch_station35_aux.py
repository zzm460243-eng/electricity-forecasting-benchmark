"""Supplemental <=2024 data fetcher for Station 3.5 (2025 remains 100% sealed).

Fetches three public <=2024 sources:
1. Official ERCOT 2024 Hourly Load by Weather Zone (`Native_Load_2024.zip`: COAST, NCENT, FWEST, etc.).
2. Official EIA-930 January 2024 BA Day-Ahead Demand Forecast (`2024-01-01..2024-01-31` strictly,
   covering Winter Storm Heather on 2024-01-16).
3. Unaggregated per-station hourly ERA5 (`models=era5`) and archived GFS (`models=gfs_seamless`)
   for our four configured stations (Dallas, Houston, Boston, Hartford) strictly across 2022–2024.
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

from src.config import load_config, resolve_project_path

ERCOT_2024_ZIP_URL = "https://www.ercot.com/files/docs/2024/02/06/Native_Load_2024.zip"
EIA_2024_H1_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2024_Jan_Jun.csv"


def fetch_ercot_2024_weather_zones(raw_dir: Path) -> Path:
    out_path = raw_dir / "ercot_native_load_2024_zones.csv"
    if out_path.exists():
        print(f"[station35_aux] Reusing {out_path.name}")
        return out_path
    print(f"[station35_aux] Downloading {ERCOT_2024_ZIP_URL} ...")
    resp = requests.get(ERCOT_2024_ZIP_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        print(f"[station35_aux] ZIP contents: {names}")
        xlsx_name = [n for n in names if n.lower().endswith((".xlsx", ".xls", ".csv"))][0]
        with zf.open(xlsx_name) as f:
            if xlsx_name.lower().endswith(".csv"):
                df = pd.read_csv(f)
            else:
                df = pd.read_excel(f)
    df.columns = [str(c).strip() for c in df.columns]
    df.to_csv(out_path, index=False)
    print(f"[station35_aux] Saved {len(df)} rows, cols={df.columns.tolist()} -> {out_path.name}")
    return out_path


def fetch_eia930_jan2024_ba_forecast(raw_dir: Path) -> Path:
    out_path = raw_dir / "eia930_ba_forecast_2024_jan.csv"
    if out_path.exists():
        print(f"[station35_aux] Reusing {out_path.name}")
        return out_path
    print(f"[station35_aux] Streaming January 2024 BA forecasts from {EIA_2024_H1_URL} ...")
    rows = []
    target_bas = {"ERCO", "ISNE"}
    with requests.get(EIA_2024_H1_URL, stream=True, timeout=90) as resp:
        resp.raise_for_status()
        resp.encoding = "utf-8-sig"
        lines = (ln for ln in resp.iter_lines(decode_unicode=True) if ln)
        reader = csv.reader(lines)
        header = next(reader)
        ba_i = header.index("Balancing Authority")
        utc_i = header.index("UTC Time at End of Hour")
        loc_i = header.index("Local Time at End of Hour")
        dem_i = header.index("Demand (MW)")
        fcst_i = header.index("Demand Forecast (MW)")
        for r in reader:
            if len(r) <= max(ba_i, utc_i, dem_i, fcst_i):
                continue
            ba = r[ba_i].strip()
            if ba not in target_bas:
                continue
            utc_s = r[utc_i].strip()
            # Keep strictly Jan 2024 + Feb 1 00-06Z boundary so local Jan 31 is complete
            if not (utc_s.startswith("01/") or utc_s.startswith("02/01/2024")):
                continue
            rows.append(
                {
                    "grid": ba,
                    "utc_end": utc_s,
                    "local_end": r[loc_i].strip(),
                    "eia_demand_mw": r[dem_i].strip().replace(",", ""),
                    "eia_ba_forecast_mw": r[fcst_i].strip().replace(",", ""),
                }
            )
    df = pd.DataFrame(rows)
    df["eia_demand_mw"] = pd.to_numeric(df["eia_demand_mw"], errors="coerce")
    df["eia_ba_forecast_mw"] = pd.to_numeric(df["eia_ba_forecast_mw"], errors="coerce")
    utc_end = pd.to_datetime(df["utc_end"], format="%m/%d/%Y %I:%M:%S %p", utc=True)
    df["utc_timestamp"] = (utc_end - pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df.to_csv(out_path, index=False)
    print(f"[station35_aux] Saved {len(df)} rows -> {out_path.name}")
    return out_path


def fetch_per_station_weather_2022_2024(raw_dir: Path) -> Path:
    out_path = raw_dir / "station35_per_station_weather_2022_2024.csv"
    if out_path.exists():
        print(f"[station35_aux] Reusing {out_path.name}")
        return out_path
    cfg = load_config()
    era5_url = cfg["data"]["era5_archive_url"]
    gfs_url = cfg["data"]["forecast_archive_url"]
    start_d = "2022-01-01"
    end_d = "2025-01-01"  # +6h UTC boundary ONLY so local 2024-12-31 19:00..23:00 EST/CST is complete (filtered <= 06:00Z)

    frames = []
    for ba, gcfg in cfg["data"]["grids"].items():
        for hub in gcfg["weather_hubs"]:
            name = hub["name"]
            print(f"[station35_aux] Fetching per-station ERA5 + GFS for {ba}/{name} ({start_d}..{end_d})...")
            r_e = requests.get(
                era5_url,
                params={
                    "latitude": hub["lat"],
                    "longitude": hub["lon"],
                    "start_date": start_d,
                    "end_date": end_d,
                    "hourly": "temperature_2m,relative_humidity_2m,shortwave_radiation",
                    "models": "era5",
                    "timezone": "UTC",
                },
                timeout=90,
            )
            r_e.raise_for_status()
            pe = r_e.json()["hourly"]
            df_e = pd.DataFrame(
                {
                    "utc_timestamp": pd.to_datetime(pe["time"], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "grid": ba,
                    "station": name,
                    "weight": float(hub["weight"]),
                    "era5_temp_c": pd.to_numeric(pe["temperature_2m"], errors="coerce"),
                    "era5_rh_pct": pd.to_numeric(pe["relative_humidity_2m"], errors="coerce"),
                    "era5_rad": pd.to_numeric(pe["shortwave_radiation"], errors="coerce"),
                }
            )
            # Align preceding-hour radiation -1h to match [t, t+1h)
            df_e["era5_rad"] = df_e["era5_rad"].shift(-1)

            r_g = requests.get(
                gfs_url,
                params={
                    "latitude": hub["lat"],
                    "longitude": hub["lon"],
                    "start_date": start_d,
                    "end_date": end_d,
                    "hourly": "temperature_2m_previous_day1,temperature_2m_previous_day2,shortwave_radiation_previous_day2",
                    "models": "gfs_seamless",
                    "timezone": "UTC",
                },
                timeout=90,
            )
            r_g.raise_for_status()
            pg = r_g.json()["hourly"]
            df_g = pd.DataFrame(
                {
                    "utc_timestamp": pd.to_datetime(pg["time"], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "gfs_temp_d1_c": pd.to_numeric(pg["temperature_2m_previous_day1"], errors="coerce"),
                    "gfs_temp_d2_c": pd.to_numeric(pg["temperature_2m_previous_day2"], errors="coerce"),
                    "gfs_rad_d2": pd.to_numeric(pg["shortwave_radiation_previous_day2"], errors="coerce"),
                }
            )
            df_g["gfs_rad_d2"] = df_g["gfs_rad_d2"].shift(-1)
            merged = df_e.merge(df_g, on="utc_timestamp", how="left")
            merged = merged[merged["utc_timestamp"] <= "2025-01-01T06:00:00Z"]
            frames.append(merged)

    full = pd.concat(frames, ignore_index=True)
    full.to_csv(out_path, index=False)
    print(f"[station35_aux] Saved {len(full)} per-station weather rows -> {out_path.name}")
    return out_path


def main() -> None:
    cfg = load_config()
    raw_dir = resolve_project_path(cfg["data"]["raw_dir"])
    fetch_ercot_2024_weather_zones(raw_dir)
    fetch_eia930_jan2024_ba_forecast(raw_dir)
    fetch_per_station_weather_2022_2024(raw_dir)


if __name__ == "__main__":
    main()
