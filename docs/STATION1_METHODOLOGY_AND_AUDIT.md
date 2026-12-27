> **Historical Development Document (Archived Record):** Written during the 2022–2024 development phase prior to the 2025 holdout evaluation. Retained for methodological provenance. For final 2025 specifications, verified results, and current boundaries, see [README.md](../README.md) and [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md).

# Station 1 Methodology, Prior Literature Context & Data Preparation Specification

*Methodology documentation for the U.S. Day-Ahead Electricity Load Forecasting Empirical Study.*
*Empirical extension to: Zhaoming Zhang (XJTLU), "ARIMA-Based and LSTM-Based Methods for Electricity Consumption Forecasting".*

---

## 1. Research Positioning & Prior Literature Context

Existing load-forecasting research has separately examined major methodological factors that affect empirical comparisons:
- **Forecast-origin weather vs. ex-post weather**: Fay and Ringwood (2010, *IEEE Transactions on Power Systems*) and Fan and Hyndman (2010) analyzed how training or evaluating day-ahead load models on ex-post realized weather differs from operational use of weather forecasts.
- **Temporal splitting & data availability delays**: Haben, Voss, and Holderbaum (2023, *Core Concepts and Methods in Load Forecasting*, Section 13.6.4: *"Unrealistic Modelling and Data Leakage"*) systematically cataloged non-chronological splitting, ex-post weather substitution, load telemetry delays, and numerical weather prediction (NWP) update schedules.
- **Thermal nonlinearity, lagged temperature & regional adaptation**: Fan and Hyndman (2010) modeled nonlinear temperature effects via cubic regression splines; Wang, Liu, and Hong (2016, *International Journal of Forecasting*) investigated recency and lagged temperature effects; and Wang and Bielicki (2018, *Energy*) demonstrated across U.S. regions that heating/cooling reference temperatures vary substantially by climate and time of day rather than obeying fixed textbook constants.

### Scope and Contribution of This Study
Rather than claiming priority over these established principles, this empirical study addresses a concrete integrative question motivated directly by our literature review of ARIMA-based and LSTM-based studies:

> **Central Research Question**: *How do forecast-origin information availability and feature representation jointly influence the incremental predictive value of model complexity in day-ahead electricity load forecasting?*

We organize the investigation into three progressive Research Questions (RQs) under a unified historical-backtest protocol across two contrasting U.S. grids (`ISNE` and `ERCO`):
- **RQ1 (Information & Feature Representation within a Transparent Model)**: How do weather provenance (none, lagged historical weather, archived day-ahead NWP temperature forecasts, ex-post reanalysis reference) and temperature functional form (linear, quadratic, uniform-knot cubic B-splines, fixed vs. train-tuned degree-day thresholds) interact to shape out-of-sample Ridge regression error?
- **RQ2 (Incremental Value of Model Complexity)**: Under matched input histories and symmetric tuning budgets, how does the error gap between simple models (`Seasonal Naive`, `Ridge/LASSO`, `DHR-ARIMA`) and higher-capacity models (`HistGradientBoosting`, multi-seed `LSTM`) change as forecast-origin information and nonlinear representations are added?
- **RQ3 (Operating Boundaries & Scenario Extensions)**: How stable are these rankings across training sample sizes, grids (`ISNE` vs. `ERCO`), extreme temperature quantiles, and historical structural disruptions (2020 COVID-19 demand shift; Feb 2021 Texas Winter Storm Uri load shedding as an independent qualitative/diagnostic case citing FERC 2021), alongside clearly parameterized Conformal interval and asymmetric-cost scenario analyses?

---

## 2. Dataset Provenance, Temporal Alignment & Historical-Backtest Limitations

We evaluate two U.S. Balancing Authorities from 2019 through 2025: **ISO New England (`ISNE`, `America/New_York`)** and **ERCOT Texas (`ERCO`, `America/Chicago`)**.

| Variable Group | Data Source & Explicit Parameters | Temporal Alignment & Availability Assumptions |
| :--- | :--- | :--- |
| **Hourly Load (`load_mw`)** | U.S. DOE Form EIA-930 raw reported `Demand (MW)` (`2019–2025` + `2026-01-01` UTC boundary; EIA's post-hoc imputed column is excluded) | `UTC Time at End of Hour` is shifted `-1h` to hour-beginning `[t, t+1h)`. At the **10:00 AM local dispatch** on day `D-1` (predicting day `D` hours `00:00–23:00` local), a simulated **2-hour publication buffer** restricts load inputs to `<= 07:00` local (`[07:00, 08:00)`). *Limitation*: EIA-930 archives reflect historical records that may include post-publication revisions; results represent a historical backtest rather than live telemetry capture. |
| **Reanalysis Weather (`ERA5`)** | Open-Meteo Historical Weather API with explicit `models=era5` (`temperature_2m`, `relative_humidity_2m`, `shortwave_radiation`) | Preceding-hour mean `shortwave_radiation` is shifted `-1h` to `[t, t+1h)`. Because preliminary `ERA5T` has an ~5-day release delay (ECMWF documentation), primary reanalysis lags enforce a **120-hour (5-day) delay** (`HIST_ERA5_5D` / `AuxWeatherMode.ERA5_5D_LAG`). Short-lag ERA5 (`<= 07:00` local) is evaluated separately only as a reanalysis-approximated station-observation sensitivity check. Note also that ERA5 is a gridded reanalysis estimate rather than error-free ground truth. |
| **Archived NWP Forecasts (`GFS`)** | Open-Meteo Previous Runs API with explicit `models=gfs_seamless` (`previous_day1` and `previous_day2`) | Open-Meteo archives fixed lead-time offsets relative to target valid time (`24h` for `previous_day1`, `48h` for `previous_day2`), while global NWP dissemination typically requires ~4–6 hours. Under a simulated **5-hour delivery buffer**, target hours `00:00–05:00` local (`lead <= 19h` from 10:00 D-1) use `previous_day1` and hours `06:00–23:00` (`lead > 19h`) use `previous_day2`. Archived GFS temperature covers `2022–2025` (`100%` in `2024-02..2025-12`); archived GFS humidity/radiation begins in `2024-02`. |

---

## 3. Data Integrity & Pre-Modeling Verification Summary

1. **Raw Target Preservation**: Causal past-only imputation (`shift(24) -> shift(168) -> ffill -> train_median`) is applied strictly to input matrix `X`. Missing ground-truth targets (`2` hours in `ISNE` 2021–2025; `48` consecutive hours on `2025-12-04..05` in `ERCO`) remain `NaN` via `y_valid_mask` and are excluded from model loss, calibration, and scoring.
2. **Strict Dispatch Seam Guard**: `assert_disjoint_schedules(..., require_targets_before_next_avail=True)` enforces `prev.target_max <= next.load_avail_min` across consecutive splits, preventing late-day training targets from overlapping the next split's first 10:00 AM dispatch.
3. **Descriptive Exploration Disclosure**: During Station 1 data-quality checks, aggregate 2021–2025 load summaries, in-sample daily load–temperature $R^2$ values (`ISNE`: linear `0.0059`, fixed `18/22°C` `0.5924`, quadratic `0.6734`; `ERCO`: linear `0.3139`, fixed `18/22°C` `0.7485`, quadratic `0.7655`), and 2025 GFS-vs-ERA5 temperature differences were inspected. No 2025 load forecast errors have been used to train, select hyperparameters, or evaluate forecasting models in Station 1 or Station 2; this study is an observational historical backtest without formal external pre-registration.
4. **Scope of Unit Tests**: Automated `pytest` checks verify internal code invariants (index bounds, perturbation invariance of coded pipelines, finite-sample conformal order statistics, and HAC DM formulas) under our stated delay rules; they do not independently certify external data-provider publication timestamps.
