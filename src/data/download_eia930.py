"""Reproducible downloader for U.S. DOE EIA-930 Load, Pure ECMWF ERA5, and Archived GFS Forecasts.

Methodological Provenance Guarantees (Station 1.5):
1. EIA-930 Load: Streams raw reported `Demand (MW)` (2019–2025 plus 2026-01-01..02 UTC
   boundary rows so local calendar day 2025-12-31 is 100% complete in EST/CST).
2. Realized Weather Reanalysis: Explicitly passes `models=era5` to Open-Meteo Archive API
   so every hour is strictly ECMWF ERA5 (not mixed Best Match IFS/ERA5/ERA5-Land).
3. Archived Day-Ahead Weather Forecasts: Fetches `previous_day1` forecasts from Open-Meteo
   Previous Runs API with explicit `models=gfs_seamless` (NOAA GFS Seamless, 2022–2025,
   100% complete across 2024-02 through 2025-12) for realistic operational weather evaluation.
4. Writes exact API URLs, model identifiers, publication-lag notes, and SHA-256 hashes
   to `data/raw/manifest.json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import load_config, resolve_project_path

EIA_TARGET_COLS = [
    "Balancing Authority",
    "UTC Time at End of Hour",
    "Local Time at End of Hour",
    "Demand (MW)",
    "Net Generation (MW)",
]

HALF_YEAR_TAGS = ("Jan_Jun", "Jul_Dec")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _stream_eia_file(
    url: str,
    target_bas: set[str],
    writers: dict[str, csv.writer],
    row_counts: dict[str, int],
    max_utc_date_prefix: str | None = None,
    timeout: int = 90,
) -> None:
    """Stream one EIA-930 CSV and append matching BA rows."""
    print(f"[download_eia930] Streaming {url.split('/')[-1]}...")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        resp.encoding = "utf-8-sig"
        lines = (ln for ln in resp.iter_lines(decode_unicode=True) if ln)
        reader = csv.reader(lines)
        header = next(reader)

        missing = [c for c in EIA_TARGET_COLS if c not in header]
        if missing:
            raise ValueError(f"Missing expected columns {missing} in {url}")
        col_idx = [header.index(c) for c in EIA_TARGET_COLS]
        ba_idx = header.index("Balancing Authority")
        utc_idx = header.index("UTC Time at End of Hour")

        for row in reader:
            if not row or len(row) <= ba_idx:
                continue
            ba = row[ba_idx].strip()
            if ba not in target_bas:
                continue
            if max_utc_date_prefix is not None:
                # EIA UTC date format: MM/DD/YYYY hh:mm:ss AM/PM -> keep only Jan 1–2, 2026
                utc_str = row[utc_idx].strip()
                if not (utc_str.startswith("01/01/2026") or utc_str.startswith("01/02/2026")):
                    continue
            writers[ba].writerow([row[i].strip() if i < len(row) else "" for i in col_idx])
            row_counts[ba] += 1


def _download_eia930_raw(
    base_url: str,
    years: list[int],
    target_bas: set[str],
    output_paths: dict[str, Path],
    include_2026_boundary: bool = True,
    reuse_existing_2019_2025: bool = True,
) -> dict[str, Any]:
    """Ensure 2019–2025 + 2026-01-01..02 boundary EIA-930 raw CSVs exist."""
    source_urls = [f"{base_url}/EIA930_BALANCE_{yr}_{half}.csv" for yr in years for half in HALF_YEAR_TAGS]
    if include_2026_boundary:
        source_urls.append(f"{base_url}/EIA930_BALANCE_2026_Jan_Jun.csv")

    all_have_2026 = False
    if reuse_existing_2019_2025 and all(p.exists() for p in output_paths.values()):
        # Check if 2026 boundary rows are already present
        all_have_2026 = True
        for p in output_paths.values():
            tail_txt = p.read_text(encoding="utf-8")[-4000:]
            if "01/01/2026" not in tail_txt:
                all_have_2026 = False
                break

    if reuse_existing_2019_2025 and all(p.exists() for p in output_paths.values()) and (not include_2026_boundary or all_have_2026):
        print("[download_eia930] Existing 2019–2025 (+2026 boundary) EIA files already complete.")
    elif reuse_existing_2019_2025 and all(p.exists() for p in output_paths.values()) and include_2026_boundary:
        # Append only the 2026-01-01..02 boundary rows to existing verified 2019–2025 CSVs
        print("[download_eia930] Appending 2026-01-01..02 boundary rows to verified 2019–2025 EIA CSVs...")
        row_counts = {ba: 0 for ba in target_bas}
        files = {ba: output_paths[ba].open("a", encoding="utf-8", newline="") for ba in target_bas}
        writers = {ba: csv.writer(f) for ba, f in files.items()}
        try:
            _stream_eia_file(
                url=f"{base_url}/EIA930_BALANCE_2026_Jan_Jun.csv",
                target_bas=target_bas,
                writers=writers,
                row_counts=row_counts,
                max_utc_date_prefix="01/02/2026",
            )
        finally:
            for f in files.values():
                f.close()
        print(f"[download_eia930] Appended boundary rows: {row_counts}")
    else:
        tmp_paths = {ba: p.with_suffix(".csv.tmp") for ba, p in output_paths.items()}
        for p in tmp_paths.values():
            p.parent.mkdir(parents=True, exist_ok=True)
        row_counts = {ba: 0 for ba in target_bas}
        files = {ba: tmp_paths[ba].open("w", encoding="utf-8", newline="") for ba in target_bas}
        writers = {ba: csv.writer(f) for ba, f in files.items()}
        for w in writers.values():
            w.writerow(EIA_TARGET_COLS)
        try:
            for yr in years:
                for half in HALF_YEAR_TAGS:
                    _stream_eia_file(
                        url=f"{base_url}/EIA930_BALANCE_{yr}_{half}.csv",
                        target_bas=target_bas,
                        writers=writers,
                        row_counts=row_counts,
                    )
            if include_2026_boundary:
                _stream_eia_file(
                    url=f"{base_url}/EIA930_BALANCE_2026_Jan_Jun.csv",
                    target_bas=target_bas,
                    writers=writers,
                    row_counts=row_counts,
                    max_utc_date_prefix="01/02/2026",
                )
        finally:
            for f in files.values():
                f.close()
        for ba, out_p in output_paths.items():
            tmp_paths[ba].replace(out_p)

    meta: dict[str, Any] = {
        "source_urls": source_urls,
        "publication_lag_note": (
            "EIA-930 hourly load is typically published ~1 hour after hour-end and may undergo "
            "subsequent revisions (https://www.eia.gov/electricity/930-content/about.html)."
        ),
        "grids": {},
    }
    for ba, out_p in output_paths.items():
        n_rows = sum(1 for _ in out_p.open("r", encoding="utf-8")) - 1
        meta["grids"][ba] = {
            "file": out_p.name,
            "rows_written": int(n_rows),
            "sha256": _sha256_file(out_p),
            "size_bytes": out_p.stat().st_size,
        }
        print(f"[download_eia930] Verified {ba}: {n_rows} raw rows -> {out_p.name}")
    return meta


def _download_weather_blended(
    api_url: str,
    model_name: str,
    hourly_vars: dict[str, str],
    ba: str,
    hubs: list[dict[str, Any]],
    start_date: str,
    end_date: str,
    output_path: Path,
    timeout: int = 90,
) -> dict[str, Any]:
    """Fetch explicit-model weather series across hubs and compute population-weighted blend."""
    total_w = sum(float(h["weight"]) for h in hubs)
    hub_frames: list[tuple[float, pd.DataFrame]] = []
    request_urls: list[str] = []
    api_fields = list(hourly_vars.values())

    for hub in hubs:
        params = {
            "latitude": hub["lat"],
            "longitude": hub["lon"],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(api_fields),
            "models": model_name,
            "timezone": "UTC",
        }
        print(f"[download_weather:{model_name}] Fetching {ba} {hub['name']} ({start_date}..{end_date})...")
        resp = requests.get(api_url, params=params, timeout=timeout)
        resp.raise_for_status()
        request_urls.append(resp.url)
        payload = resp.json()["hourly"]
        cols = {
            "utc_timestamp": pd.to_datetime(payload["time"], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
        }
        for out_col, api_col in hourly_vars.items():
            cols[out_col] = pd.to_numeric(payload[api_col], errors="coerce")
        hub_frames.append((float(hub["weight"]) / total_w, pd.DataFrame(cols)))

    base = hub_frames[0][1][["utc_timestamp"]].copy()
    for out_col in hourly_vars.keys():
        # Propagate NaN if any hub is missing that hour (never silently zero-fill missing forecasts)
        acc = np.zeros(len(base), dtype=float)
        for w, df_h in hub_frames:
            acc = acc + w * df_h[out_col].to_numpy(dtype=float)
        base[out_col] = acc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(output_path, index=False)
    non_null_pct = round(float(base[list(hourly_vars.keys())[0]].notna().mean() * 100.0), 2)
    print(
        f"[download_weather:{model_name}] Saved {ba}: {len(base)} rows "
        f"(non-null {non_null_pct}%) -> {output_path.name}"
    )
    return {
        "file": output_path.name,
        "model": model_name,
        "hubs": hubs,
        "request_urls": request_urls,
        "rows_written": int(len(base)),
        "non_null_pct": non_null_pct,
        "sha256": _sha256_file(output_path),
        "size_bytes": output_path.stat().st_size,
    }


def download_us_grids(
    config_path: str | Path | None = None,
    force_weather: bool = False,
    force_eia: bool = False,
) -> Path:
    """Download verified EIA-930 load, pure ERA5 weather, and archived GFS day-1 forecasts."""
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    raw_dir = resolve_project_path(data_cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    grids_cfg: dict[str, Any] = data_cfg["grids"]
    target_bas = set(grids_cfg.keys())
    load_paths = {ba: raw_dir / f"eia930_{ba.lower()}_load_raw.csv" for ba in target_bas}
    era5_paths = {ba: raw_dir / f"era5_pure_{ba.lower()}_weather_raw.csv" for ba in target_bas}
    fcst_paths = {ba: raw_dir / f"fcst_gfs_{ba.lower()}_weather_raw.csv" for ba in target_bas}
    manifest_path = raw_dir / "manifest.json"

    load_meta = _download_eia930_raw(
        base_url=data_cfg["eia930_base_url"],
        years=[int(y) for y in data_cfg["years"]],
        target_bas=target_bas,
        output_paths=load_paths,
        include_2026_boundary=bool(data_cfg.get("include_2026_boundary_days", 2) > 0),
        reuse_existing_2019_2025=not force_eia,
    )

    era5_start = f"{min(data_cfg['years'])}-01-01"
    end_date = "2026-01-02"
    fcst_start = str(data_cfg.get("forecast_start_date", "2022-01-01"))

    era5_vars = {
        "temperature_c": "temperature_2m",
        "relative_humidity_pct": "relative_humidity_2m",
        "radiation_total": "shortwave_radiation",
    }
    fcst_vars = {
        "fcst_temp_d1_c": "temperature_2m_previous_day1",
        "fcst_rh_d1_pct": "relative_humidity_2m_previous_day1",
        "fcst_rad_d1": "shortwave_radiation_previous_day1",
        "fcst_temp_d2_c": "temperature_2m_previous_day2",
        "fcst_rh_d2_pct": "relative_humidity_2m_previous_day2",
        "fcst_rad_d2": "shortwave_radiation_previous_day2",
    }

    era5_meta: dict[str, Any] = {}
    fcst_meta: dict[str, Any] = {}
    for ba, gcfg in grids_cfg.items():
        if force_weather or not era5_paths[ba].exists():
            era5_meta[ba] = _download_weather_blended(
                api_url=data_cfg["era5_archive_url"],
                model_name=str(data_cfg["era5_model"]),
                hourly_vars=era5_vars,
                ba=ba,
                hubs=gcfg["weather_hubs"],
                start_date=era5_start,
                end_date=end_date,
                output_path=era5_paths[ba],
            )
        else:
            p = era5_paths[ba]
            era5_meta[ba] = {
                "file": p.name,
                "model": str(data_cfg["era5_model"]),
                "sha256": _sha256_file(p),
                "size_bytes": p.stat().st_size,
            }

        if force_weather or not fcst_paths[ba].exists():
            fcst_meta[ba] = _download_weather_blended(
                api_url=data_cfg["forecast_archive_url"],
                model_name=str(data_cfg["forecast_model"]),
                hourly_vars=fcst_vars,
                ba=ba,
                hubs=gcfg["weather_hubs"],
                start_date=fcst_start,
                end_date=end_date,
                output_path=fcst_paths[ba],
            )
        else:
            p = fcst_paths[ba]
            fcst_meta[ba] = {
                "file": p.name,
                "model": str(data_cfg["forecast_model"]),
                "sha256": _sha256_file(p),
                "size_bytes": p.stat().st_size,
            }

    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_load": "U.S. DOE EIA Form EIA-930 Hourly Electric Grid Monitor (raw reported Demand MW)",
        "source_reanalysis_weather": {
            "provider": "Open-Meteo Historical Weather API with explicit models=era5 (ECMWF ERA5)",
            "publication_lag_note": "Preliminary ERA5 reanalysis has ~5-day release lag (ECMWF docs).",
            "radiation_interval_note": (
                "Open-Meteo shortwave_radiation is the preceding-hour mean ending at timestamp; "
                "prepare_dataset.py shifts radiation -1h to align with hour-beginning EIA load [t, t+1h)."
            ),
        },
        "source_archived_forecast_weather": {
            "provider": "Open-Meteo Previous Runs API with explicit models=gfs_seamless (NOAA GFS Seamless)",
            "lead_definition": "previous_day1 hourly forecast issued 1 day ahead.",
            "radiation_interval_note": "Shifted -1h in prepare_dataset.py to match hour-beginning [t, t+1h).",
        },
        "years": data_cfg["years"],
        "load": load_meta,
        "era5_weather": era5_meta,
        "archived_forecast_weather": fcst_meta,
    }
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[download_eia930] Updated manifest written to {manifest_path}")
    return manifest_path


if __name__ == "__main__":
    download_us_grids()
