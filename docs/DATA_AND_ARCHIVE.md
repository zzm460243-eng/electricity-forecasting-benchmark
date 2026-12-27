# Data Provenance, Licensing & Full Research Archive Manifest

This document describes the upstream public data sources, licensing terms, public-repository scope, and separate full-archive requirements for this repository.

---

## 1. Upstream Data Sources, Official Licenses & Processing Notes

| Data Stream | Upstream Source & Endpoint | Specification | Official License & Redistribution Terms |
| :--- | :--- | :--- | :--- |
| **Hourly Electricity Load & BA Day-Ahead Forecasts** | U.S. Energy Information Administration (EIA), [Form EIA-930 Hourly Electric Grid Monitor](https://www.eia.gov/electricity/gridmonitor/) (`ERCO`, `ISNE`, 2019–2025) | Six-month CSV archives (`EIA930_BALANCE_*.csv`); exact URLs & SHA-256 hashes recorded in [`data/raw/manifest.json`](../data/raw/manifest.json). | **U.S. Government Public Domain** ([EIA Copyrights & Reuse](https://www.eia.gov/about/copyrights_reuse.php)); attribution to U.S. EIA Form EIA-930 is requested. |
| **Archived Weather Forecasts (`NOAA GFS Seamless`)** | [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) serving [NOAA/NWS GFS](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast-system) (`models=gfs_seamless`, `previous_day1` & `previous_day2`, 2022–2025) | Two weighted hubs per grid: `ISNE` (Boston 0.65, Hartford 0.35); `ERCO` (Houston 0.50, Dallas 0.50). Exact request URLs in [`data/raw/manifest.json`](../data/raw/manifest.json). | **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)** via [Open-Meteo Terms](https://open-meteo.com/en/terms) (underlying NOAA/NWS data are U.S. public domain per [NOAA Disclaimer](https://www.weather.gov/disclaimer)); attribution and indication of modifications are required when redistributing derived outputs. |
| **Historical Reanalysis Weather (`ECMWF ERA5`)** | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) serving Copernicus Climate Change Service (C3S) `ERA5` (`models=era5`, 2019–2025) | Same weighted hub coordinates; auxiliary weather used strictly with a 5-day (`120h` row-index) release lag. | **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)** via [Open-Meteo Terms](https://open-meteo.com/en/terms) and [Copernicus C3S Product Licence](https://cds.climate.copernicus.eu/licences/licence-to-use-copernicus-products); derived datasets contain modified Copernicus C3S information (`ECMWF ERA5`) and require attribution. |
| **Public Holidays & Official Event Registry** | Python [`holidays`](https://github.com/vacanza/python-holidays) library (US/MA/TX) + public ISO-NE / ERCOT / NOAA event notices | Frozen event registry in [`configs/official_events_2022_2025.yaml`](../configs/official_events_2022_2025.yaml). | `holidays` is MIT-licensed; event dates summarize public operational notices. |

### Processing & Attribution Notes
- **Timestamp alignment (`src/data/prepare_dataset.py`):** EIA-930 `UTC Time at End of Hour` is shifted `-1h` so each row timestamp `t` represents the hour-beginning energy interval `[t, t+1h)`. Open-Meteo `shortwave_radiation` (originally the preceding-hour mean `[t−1h, t]`) is likewise shifted `-1h` to align with `[t, t+1h)`; instantaneous `temperature_2m` and `relative_humidity_2m` remain stamped at `t`.
- **Unimputed targets & spatial weighting:** Missing raw EIA-930 `Demand (MW)` entries are preserved as `NaN` (flagged via `load_is_missing`) and excluded from forecast accuracy scoring—never evaluated against imputed values. Multi-hub weather inputs combine two fixed coordinate hubs per grid (`ISNE`: Boston 0.65 / Hartford 0.35; `ERCO`: Houston 0.50 / Dallas 0.50).
- **Causal availability & historical revisions:** `ERA5` reanalysis is never used as same-day forecast input and is restricted to a simulated `5`-day (`120h` row-index) release lag; archived `GFS` uses `previous_day1` / `previous_day2` runs subject to a simulated `5h` delivery buffer. Live re-downloads via `src/data/download_eia930.py` or `src/data/fetch_station35_aux.py` may differ slightly from the original 2026-12 snapshot due to subsequent EIA-930 balancing-authority revisions or Open-Meteo archive updates; exact raw-file SHA-256 digests are preserved in [`data/raw/manifest.json`](../data/raw/manifest.json).
- **Required weather attribution:** Derived weather features and prediction files incorporating `GFS` or `ERA5` inputs are built from data provided by [Open-Meteo](https://open-meteo.com/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and contain modified Copernicus Climate Change Service (`ECMWF ERA5`) information and NOAA/NWS `GFS` outputs. Neither the European Commission, ECMWF, nor Open-Meteo is responsible for any use made of these derived results.

---

## 2. What Is Included Here vs. Separate Full Research Archive

To keep this public repository lightweight (`~31 MiB`) while preserving **100% V4 cryptographic verifiability, direct `P1–P8` confirmatory replay, and figure regeneration without PyTorch**, files are partitioned as follows:

| Asset Group | Included in Public Repo? | Approximate Size | Purpose / Requirement |
| :--- | :---: | :---: | :--- |
| Source code (`src/`), configs (`configs/`), tests (`tests/`), verification script (`scripts/`) | **Yes** | `~0.8 MiB` | Full methodology code, leakage guards, and PyTorch-free verification. |
| V4 pre-frozen manifest & all 8 referenced assets (incl. 2024 `SARIMAX` MLE calibration CSVs & `rq2_model_comparison_2024.csv`) | **Yes (byte-exact)** | `~2.6 MiB` | Enables 8/8 SHA-256 digest & 10/10 hyperparameter verification. |
| Official 2025 summary CSVs (`results/station4/final_2025/*.csv`) + path-sanitized `station4_summary.json` | **Yes** | `~0.2 MiB` | All primary (`P1–P8`), exploratory, conformal, and external-reference summaries. |
| Core 2025 hourly prediction CSVs (`17` of `54` files in `final_2025/hourly_predictions/`) | **Yes** | `~24.5 MiB` | Covers all `9` files required for `P1–P8` replay + Hero figure + Core Figs 1–3 + matched `SARIMAX` corrections + `EIA-930` official BA reference. |
| Post-unlock exploratory & stylized cost summary tables (`25` files in `post_unlock_decision_value/`) | **Yes** | `~0.6 MiB` | Supports Figure 2, Figure 3, and full traceability of `TECHNICAL_NOTES.md`. |
| Official figures (`hero_rolling_correction_examples.*`, `fig1..3*.png`, `research_figures.pdf`) | **Yes** | `~2.5 MiB` | Ready-to-view 450 dpi PNGs and vector PDFs. |
| Remaining `37` of `54` 2025 hourly prediction CSVs (individual LSTM seeds, `mean_28d`, `HistGB`, `SimilarDay` variants, ensembles) | **Separate Archive** | `~54.6 MiB` | Needed only to recompute all `25` post-unlock exploratory outputs (24 CSV files and one JSON file) from scratch via `station4_post_unlock_decision_analysis.py`. |
| Remaining 2024 dev predictions (`78` Station 3 CSVs incl. 8 non-SARIMAX calibration CSVs + `2` Station 3.5 `SimilarDay` 2024 CSVs) | **Separate Archive** | `~93.2 MiB` | Needed only to re-run 2024-to-2025 decision calibration or Station 3/3.5 development scripts. |
| Bulk raw & processed datasets (`data/raw/*.csv`, `data/processed/*.csv` for both `ISNE` and `ERCO`, 2019–2025 & 2021–2025) | **Separate Archive** | `~44 MiB` | Needed for `test_data_integrity.py`, `test_unified_config_splits_match_station2_and_seal_2025`, weather-splice recomputation, or full retraining. Both `ISNE` and `ERCO` processed files have active script/test dependencies. |
| Synthetic dry-run rehearsal outputs (`results/station4/rehearsal_synthetic/` & `dry_run_rehearsal_status.json`) | **Original Research Archive Only** | `~80.1 MiB` | Pre-unlock engineering rehearsal only; omitted from public distribution. |

---

## 3. Sanitization, Line-Ending Protection & Historical Reports

- **Local path sanitization:** In `results/station4/final_2025/station4_summary.json` (which is **not** a V4-frozen file), the local Windows absolute `output_dir` path was replaced with the repository-relative path `"results/station4/final_2025"`. All metrics, convergence audits, and `P1–P8` statistics are unchanged.
- **Byte-exact preservation of V4 frozen files:** All 8 V4-frozen assets (including `src/experiments/station4_final_2025.py` and `src/models/dhr_arima.py`) were copied byte-for-byte without modification. `.gitattributes` marks V4-frozen files and `results/**/*.csv` with `-text` so Git `core.autocrlf` cannot corrupt SHA-256 digests across operating systems.
- **Historical development reports (`docs/STATION1..3*.md`):** Preserved with top-of-file historical status notices. They reflect pre-unlock 2022–2024 development milestones and do not supersede `README.md` or `docs/TECHNICAL_NOTES.md`.
