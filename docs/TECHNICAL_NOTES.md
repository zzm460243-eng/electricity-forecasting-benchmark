# Technical Notes, Full Evidence Tables & Methodological Disclosures

This companion document provides the full technical specifications, methodological disclosures, post-hoc exploratory evidence tables, literature positioning, and long-term roadmap supporting [README.md](../README.md).

All analyses below distinguish strictly between:
- **Internally pre-frozen confirmatory tests (`P1–P8`, Holm-adjusted):** Locked in the frozen experimental protocol (`V4`) prior to the 2025 independent holdout evaluation (no external preregistration).
- **Post-hoc exploratory & diagnostic analyses:** Conducted after observing the 2025 holdout predictions, carrying unadjusted p-values and 7/14/28-day moving-block bootstrap intervals.
- **Stylized decision simulations:** Single-period linear Newsvendor cost scenarios (`45 USD/MWh` base over-forecast cost), not realized grid dispatch costs.

---

## 1. Data Alignment, Model Specifications & Methodological Disclosures

### 1.1 Simulated `10:00 AM D−1` Dispatch Boundary & Weather Timestamp Alignment
All primary models predict the 24 hourly intervals (`00:00–23:00` local) of target day `D` using only information available by `10:00 AM` local time on `D−1`:
- **Electricity load (`EIA-930` raw `Demand (MW)`):** Shifted `-1h` from EIA `UTC Time at End of Hour` to align with `[t, t+1h)`. Missing actuals remain `NaN` (never imputed in evaluation). Simulated `07:00` local cutoff (`load_publication_buffer_hours = 2`).
- **Archived forecast weather (`NOAA GFS` via Open-Meteo Previous Runs API):** `previous_day1` / `previous_day2` temperature with simulated `5h` delivery lag. Archived `2022–2023` GFS does not include humidity or solar radiation.
- **Historical reanalysis auxiliary weather (`ECMWF ERA5`):** Simulated `5-day` (`120h`) row-index offset (`w_idx <= dispatch_idx - 120`, matched to target diurnal phase).
  - *Unified interval-end lag disclosure:* Instantaneous `ERA5` temperature and relative humidity are stamped at interval start `t`, lagging `10:00 AM D−1` dispatch by **`120.0–143.0 h` UTC** across all 24 target hours. Open-Meteo `shortwave_radiation` (originally `[t−1h, t]`) is shifted `-1h` to `[t, t+1h)` so its physical interval ends at `t + 1h`; measured from interval end, `ERA5` shortwave radiation lags dispatch by **`119.0 h`** (`4d 23h`) on target hour `10:00` local (`h = 10`) and `120.0–142.0 h` on the other 23 hours.

### 1.2 Evaluation Windows (2025 Holdout)
| Window | Dates | Role | Texas (`ERCO`) Valid Days | New England (`ISNE`) Valid Days |
| :--- | :--- | :--- | ---: | ---: |
| **W1** | Jan 1 – Dec 31 | Full evaluation year (excl. 2 DST days) | `361` (`8,664 h`) | `363` (`8,710 h`) |
| **W2** | Jan 1 – Jan 29 | Early-year ramp-up (`0–27` complete days in pool; descriptive) | `29` (`696 h`) | `29` (`696 h`) |
| **W3** | Jan 30 – Dec 31 | Stable evaluation window (full 28-complete-day pool) | `332` (`7,968 h`) | `334` (`8,014 h`; `332` complete 24h days) |

Texas had two additional days without valid actual load; New England had two missing hours (`2025-02-28` and `2025-06-25`, each with 23 valid hours). Daily MAE averages absolute errors within each day first and weights valid days equally; hourly MAE weights valid hours equally.

### 1.3 Concrete Forecasting Specifications (Trained on `2022–2024`, `1,066` Valid Origins)
Models obey the identical `10:00 AM D−1` dispatch cutoff but differ in feature subsets and history representations:
- **`Ridge_Compact` (`38` features `ISNE`, `34` `ERCO`):** 24 horizon-specific direct Ridge models (`h = 1..24`) with fold-internal standardization over: (i) region-specific nonlinear GFS forecast temperature—uniform-knot cubic B-splines (`n_knots=5`, `degree=3`, `include_bias=False` $\Rightarrow$ **`6` basis columns**, `α = 0.01`) in `ISNE` vs. quadratic (`2` columns $T, T^2$, `α = 5.337`) in `ERCO`; (ii) `2` `ERA5_5D_LAG` columns (RH, radiation); (iii) `14` aligned `load_*` lags/rolling summaries; and (iv) `16` additive calendar/Fourier terms.
- **`SARIMAX_DynamicReg` (`14` candidate exogenous cols `ISNE`, `10` `ERCO`):** 24 hour-specific daily state-space models fitted via strict `1,066`-day schedule-masked MLE (`L-BFGS`, `maxiter=250`), handling temporal persistence via Kalman filtering (`(2,0,1)` with intercept in `ISNE`, differenced `(1,1,1)` without drift in `ERCO`; 1-step ahead for `h = 00..07`, 2-step ahead for `h = 08..23`). Explicitly excludes all `14` `load_*`, `6` `hr_*`, and `4` `wk_*` features prior to per-hour near-zero-variance screening (`std > 1e-8`). *Convergence disclosure:* `24/24` `ERCO` fits converged; **`2/24` `ISNE` fits (`h = 04` at 74 iters, `h = 06` at 64 iters)** emitted `ConvergenceWarning` without fallback and were retained unchanged under the pre-frozen rule.
- **`HistGB_Compact`:** 24 horizon-specific `absolute_error` gradient-boosted trees on the identical `Ridge_Compact` feature matrices (`ISNE`: `leaves=31, lr=0.03`; `ERCO`: `leaves=15, lr=0.08`).
- **`LSTM_FullRefit_3SeedEns`:** 3-seed sequence-to-multi-horizon network encoding `168 h × 12` causal history fused with target-hour covariates (`load_*` excluded). *Three-scope preprocessing disclosure:* (i) `base_pipe_` fitted on the continuous pre-2025 prefix `2021-01-01..2024-12-30` (`35,040 h`, including the 160-day internal early-stopping slice, retained unchanged in V4); (ii) supervised schedule spans `1,066` days (`2022–2024`); (iii) Phase 1 `85%/15%` internal split (`905` sub-train, 1d seam, `160` val) fitted scalers on the `905` days before Phase 2 refitted all scalers and weights on `1,066` days. Zero 2025 data entered preprocessing or training.
- **`SimilarDay_Expanding_K5`:** `K = 5` analogue matching day-type/holiday class, `±45d` seasonal window, and weighted GFS temperature distance (`0.70` hourly RMSE + `0.15` max + `0.15` min + `0.02/d` DOY penalty; no ERA5 RH/radiation).

### 1.4 Definition & Scope of Frozen Experimental Protocol (`V4`)
**Definition of `V4`:** `V4` (`manifest_version: "station4_frozen_v4_pre_unlock_final"`) designates the internal research protocol version frozen prior to the 2025 independent holdout evaluation, locking model specifications, hyperparameters, correction rules, evaluation windows (`W1–W3`), and the eight primary confirmatory comparisons (`P1–P8`).

**Verification scope:** `results/station4/frozen_manifest.json` verifies SHA-256 digests solely for **8 pre-evaluation protocol assets** (`configs/benchmark_config.yaml`, `configs/official_events_2022_2025.yaml`, `results/station3/rq2_model_comparison_2024.csv`, `FROZEN_STATION4_SPEC`, `src/experiments/station4_final_2025.py`, `src/models/dhr_arima.py`, and the two 2024 `SARIMAX` strict-masked-MLE calibration CSVs) plus `10` locked model hyperparameter checks. It does not directly hash 2025 prediction outputs, post-hoc exploratory scripts, figures, or documentation.

---

## 2. HAC Lag Sensitivity on `P1–P8` (Post-Hoc Exploratory Analysis)

Keeping `P6` (`peak_ratio_block_bootstrap`, `p_holm = 0.0030`) unchanged and varying `hac_max_lag` across `6` (prespecified), `7`, `13`, and `27` for the seven HLN-DM tests (`results/station4/post_unlock_decision_value/exp_post_p1_p8_hac_sensitivity.csv`):
- **Stable across all lags (`6, 7, 13, 27`):** `P3` (`p_holm ≤ 7.89e−8`), `P5` (`p_holm ≤ 8.26e−5`), `P6` (`0.0030`), `P7` (`0.0065–0.0070`), and non-rejections `P1, P2, P8` (`1.0000`).
- **Sensitive to HAC lag:** `P4` (`ERCO W1`, `LSTM` vs. `Ridge`, `+348.53 MW`) rejects at prespecified `lag = 6` (`p_raw = 0.0113`, `p_holm = 0.0452`), but fails to reject at `lag = 7` (`p_holm = 0.0583`), `lag = 13` (`0.1484`), and `lag = 27` (`0.3992`) due to multi-week autocorrelation in `LSTM − Ridge` daily error differences.

---

## 3. Matched-Rule `Ridge` vs. `SARIMAX` Gap Analysis (Exploratory)

Source: `results/station4/post_unlock_decision_value/exp_post_matched_ridge_sarimax_gaps.csv`.

| Grid (`Window`, Days) | Matched Rule | `Ridge` MAE | `SARIMAX` MAE | Signed Gap (`R − S`) | 7d Block 95% CI (`14d` / `28d`) | Paired Extra `Ridge` Gain (`DID`) [7d CI] | Mean `\|Daily Gap\|` | `Ridge` Win / Loss |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- |
| **ERCO** (`W3`, `332d`) | `none` | `2,483.69` | `1,872.23` | `+611.46` | `[+394.88, +847.93]` (`[+411.36, +853.60]` / `[+413.32, +785.82]`) | — | `1,199.97` | `116 / 216` |
| **ERCO** (`W3`, `332d`) | `median_28d` | `2,025.06` | `1,938.16` | `+86.90` | `[−37.98, +229.24]` (`[−54.49, +248.91]` / `[−80.06, +240.68]`) | **`−524.56`** (`[−712.16, −349.00]`) | `562.64` | `173 / 159` |
| **ERCO** (`W3`, `332d`) | `S2` | `1,908.22` | `1,867.76` | **`+40.46`** | `[−70.00, +184.86]` (`[−84.25, +204.84]` / `[−106.10, +196.35]`) | **`−571.00`** (`[−757.36, −395.62]`) | **`545.41`** | `184 / 148` |
| **ERCO** (`W2`, `29d`, desc.) | `S2` | `3,475.08` | `2,409.29` | `+1,065.79` | `7d` only: `[+953.60, +1,739.88]` | `−614.69` (`[−1,236.80, −72.52]`) | `1,536.98` | `9 / 20` |
| **ERCO** (`W1`, `361d`) | `S2` | `2,034.09` | `1,911.26` | `+122.83` | `[−15.02, +287.80]` (`[−34.22, +306.09]` / `[−71.13, +313.01]`) | **`−574.51`** (`[−744.65, −404.16]`) | `625.07` | `193 / 168` |
| **ISNE** (`W3`, `334d`) | `none` | `744.66` | `824.75` | `−80.09` | `[−130.49, −36.00]` (`[−132.59, −31.19]` / `[−151.08, −24.10]`) | — | `222.91` | `184 / 150` |
| **ISNE** (`W3`, `334d`) | `median_28d` | `733.07` | `840.26` | `−107.19` | `[−158.67, −62.41]` (`[−166.62, −58.12]` / `[−184.06, −50.07]`) | `−27.10` (`[−50.45, −6.07]`) | `219.94` | `208 / 126` |
| **ISNE** (`W3`, `334d`) | `S2` | `736.79` | `827.64` | `−90.86` | `[−133.36, −54.19]` (`[−134.83, −50.49]` / `[−149.33, −44.59]`) | `−10.77` (`[−31.85, +10.58]`) | `207.14` | `200 / 134` |

- `W2` (`29d`) is strictly descriptive (insufficient independent blocks for 14d/28d bootstrap).
- A non-significant signed mean gap (`+40.46 MW`, unadjusted HLN-DM `p = 0.5310`) neither proves statistical equivalence nor implies day-by-day substitutability (`mean |daily gap| = 545.41 MW`).

---

## 4. Failure-Risk Decomposition, Peak Trade-Offs & `EIA-930` Reference (Exploratory)

### 4.1 Day-Level & All-24-Hour Degradation Against Uncorrected `Ridge`
Source: `exp_post_correction_failure_risk.csv` and `exp_post_erco_w3_15day_avoided_all24h.csv`. All-24-hour metrics use strictly complete 24-hour days (`ERCO W3: 332`, `ISNE W3: 332`, excluding `2025-02-28` and `2025-06-25` which each have 23 valid hours).

| Grid (`Window`, Valid / Complete 24h) | Rule / Contrast | Worsened Days (`%`) | All-24h Worsened (`%`) | Cond. Excess MAE When Worsened (MW) | Uncond. Mean Excess MAE Across All Valid Days (MW) [7d CI] |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **ERCO** (`W3`, `332 / 332`) | `median_28d` vs. raw | `116` (`34.94%`) | `27` (`8.13%`) | `1,000.31` | `349.51` (`[244.30, 433.63]`) |
| **ERCO** (`W3`, `332 / 332`) | `S2` vs. raw | `110` (`33.13%`) | `12` (`3.61%`) | `827.53` | `274.18` (`[193.84, 355.71]`) |
| **ERCO** (`W3`, `332 / 332`) | `S2 − median_28d` | `−6d` (`−1.81 pp`, `[−6.33, +2.11]`) | `−15d` (`−4.52 pp`, `[−7.23, −1.81]`) | `−172.78` (`[−314.51, +24.46]`) | **`−75.32`** (`[−123.92, −16.72]`) |
| **ISNE** (`W3`, `334 / 332`) | `median_28d` vs. raw | `153` (`45.81%`) | `1` (`0.30%`) | `171.61` | `78.61` (`[63.06, 95.11]`) |
| **ISNE** (`W3`, `334 / 332`) | `S2` vs. raw | `159` (`47.60%`) | `2` (`0.60%`) | `193.26` | `92.00` (`[73.65, 111.79]`) |
| **ISNE** (`W3`, `334 / 332`) | `S2 − median_28d` | `+6d` (`+1.80 pp`, `[−2.40, +5.99]`) | `+1d` (`+0.30 pp`, `[+0.00, +0.90]`) | `+21.64` (`[+1.13, +42.55]`) | **`+13.39`** (`[+5.11, +22.72]`) |

- **15-day avoided all-24h audit (`ERCO W3`, ex-post selected):** On all `15/15` days where `med28d` degraded all 24 hours and `S2` did not, `S2` still degraded daily MAE vs. raw `Ridge` (`0/15` recovered; `267/360` hours degraded, mean excess `+701.41 MW` vs. `+1,614.47 MW` for `med28d`, reducing error vs. `med28d` on `14/15` days by `−913.06 MW` average).
- **Illustrative failure cases (`ERCO W3`):** `2025-02-02` (post-cold-spell warming: `med28d` degraded all 24h to `4,452 MW`; `S2` mitigated to `2,427 MW` vs. raw `1,831 MW`); `2025-06-11` (uniformly warm trailing pool offering no temperature separation: both rules degraded all 24h, raw `2,457 MW` → `med28d` `5,582 MW`, `S2` `5,320 MW`).

### 4.2 Peak-Hour Error Trade-Off & Common-Timestamp `EIA-930` Alignment
Sources: `exp_post_p6_peak_decomposition.csv` and `exp_post_w3_common_eia930_alignment.csv`.

| Scheme (`ERCO W3`, exact `1,594` `P6` Peak Hours) | Mean Under (MW) | Mean Over (MW) | Total MAE (MW) | Mean Bias (`Pred−Act`) |
| :--- | ---: | ---: | ---: | ---: |
| `Ridge_Compact` (raw) | `3,297.15` | `256.47` | `3,553.61` | `−3,040.68` |
| `Ridge_Compact` (`median_28d`) | `1,553.51` | `743.24` | `2,296.75` | `−810.27` |
| `Ridge_Compact` (`S2`) | `1,428.42` | `824.40` | `2,252.82` | `−604.02` |
| `SARIMAX_DynamicReg` (raw / `S2`) | `1,630.37` / `1,262.93` | `663.75` / `929.60` | `2,294.11` / `2,192.53` | `−966.62` / `−333.33` |

Common valid `W3` hours aligned against `EIA-930` Balancing Authority day-ahead forecasts (equal-hour-weighted MAE; external operational benchmark only):
- **`ERCO` (`7,944 h` / `331d`):** `Ridge raw 2,476.94`, `Ridge+S2 1,901.95`, `SARIMAX raw 1,873.93`, `SARIMAX+S2 1,869.43` vs. **`EIA-930 BA 1,331.34 MW`** (Bias `+636.21`).
- **`ISNE` (`8,014 h` / `334d`):** `Ridge raw 744.53`, `Ridge+S2 736.66`, `SARIMAX raw 824.52`, `SARIMAX+S2 827.43` vs. **`EIA-930 BA 307.60 MW`** (Bias `−217.47`).

---

## 5. Error-Source Decomposition, Shape Shrinkage & Weather Splice Audit (Exploratory)

Sources: `exp_post_5dim_capability_and_level_decomp.csv`, `exp_post_mse_orthogonal_decomposition.csv`, `exp_post_separated_shape_shrinkage_lambda.csv`, `exp_post_directional_peak_audit.csv`, `exp_post_all24h_worsening_transitions.csv`, `exp_post_ramp_0506_and_self_max_audit.csv`, `exp_post_gfs_weather_splice_input_diagnostic.csv`.

- **Daily-level vs. intraday-shape split (`W3` complete 24h days: `332d` each):**
  - `Ridge_S2_LevelOnly` (uniform daily mean of `S2`'s 24 hourly shifts) retains **`90.82%`** of Texas `S2` MAE gain (`7d` CI `[85.74%, 95.43%]`, `14d` `[86.58%, 95.70%]`, `28d` `[86.49%, 96.30%]`) and **`93.92%`** of exact orthogonal total MSE gain (`Raw → S2`: `Level +93.92% / Shape +6.08%`). Zero within-day 23-hour ramp change under `LevelOnly` (`483.49` / `250.68 MW`) is a mathematical identity; on UTC-continuous cross-day seams (`23:00 → 00:00`), `LevelOnly` slightly worsens `ERCO` seams (`+39.07 MW`) while full `S2` cuts seams (`−139.29 MW`) and worsens within-day ramps (`+29.92 MW`).
  - In `ERCO W3`, `124/332` days (`37.35%`) improved daily MAE while worsening within-day load changes (`ISNE`: `77/332`, `23.19%`).
- **Fixed linear shape-shrinkage diagnostic ($\hat y^{(\lambda)} = \hat y^{\text{raw}} + L_d + \lambda S_{d,h}$, $\lambda \in \{0, 0.5, 1\}$; diagnostic experiment only, not a validated algorithm):**
  - In `ERCO 2025 W3` (`332d`): `Overall MAE` is `1,961.02` (`λ=0`), `1,905.88` (`λ=0.5`), `1,908.22 MW` (`λ=1`); within-day 23h ramp MAE excluding `05→06` is `470.17` (`λ=0`), `468.03` (`λ=0.5`), `509.80 MW` (`λ=1`).
  - **No single $\lambda$ dominates:** Shrinking $\lambda$ from `1` to `0.5` masks a directional peak trade-off (`ERCO`: net peak MAE `+37.70 MW` = **`+195.75 MW` higher peak under-forecasting** `[+127.93, +265.07]` offset by `−158.05 MW` lower over-forecasting; `ISNE`: `+24.27 MW` = **`+55.59 MW` under** offset by `−31.31 MW` over). Across all `36` newly all-24h-worsened days under `λ=0.5` vs. `λ=1` across 2024–2025, `0` days increased daily MAE (error was redistributed across hours while $L_d$ pointed opposite to the required shift in all 36 observed cases). Relative to raw `Ridge`, `med28d` reduced exact max-ramp hour hit rate in `ERCO 2025` by `−4.82 pp` (`7d` CI `[−9.34, −1.51]`), whereas `λ=0.5` and `λ=1` CIs spanned zero.
- **GFS `previous_day1/2` `05→06` splice boundary:** Across 334 common calendar dates (`2022–2025`), `05→06` forecast-vs.-`ERA5` temperature-difference MAE was much larger in `2024–2025` (`ERCO`: `2.346 / 2.360 °C`; `ISNE`: `1.791 / 1.693 °C`) than in `2022–2023` (`ERCO`: `0.478 / 0.539 °C`; `ISNE`: `0.747 / 0.746 °C`)—a documented cross-year archive boundary.

---

## 6. Closest Literature Comparison & Positioning Boundaries

| Study (Access Boundary) | Task & Inputs | Correction / Adaptation | Comparators & Risk Audit |
| :--- | :--- | :--- | :--- |
| **Xie et al. (2025)**, *Energy* 336, 138411 (`10.1016/j.energy.2025.138411`) — *metadata & secondary summaries only (paywalled)* | Regional `PJM` load forecasting amid data-center surge | Systematic bias calibration & multi-step error-propagation adjustment | ML baselines; day-level risk audit not verifiable without full text |
| **Kong et al. (2020)**, *Applied Energy* 261, 114368 (`10.1016/j.apenergy.2019.114368`) — *metadata & abstract only (paywalled)* | Multi-region STLF with similar-day inputs | DMD error forecasting + extreme-value constraint (EVCM) | Uncorrected STLF baselines; granular worsening transitions not verifiable from abstract |
| **Obst, de Vilmarest & Goude (2021)**, *IEEE Trans. Power Systems* 36(5), 4754–4763 (**public full text verified via [arXiv:2009.06527](https://arxiv.org/pdf/2009.06527)**) | French half-hourly STLF during COVID-19 lockdown (`Mar–Jun 2020`), realized observed temperature | Online GAM adaptation: known-breakpoint Kalman (`DynamicBreak`, `2.73%` MAPE) vs. autonomous Kalman (`3.66%`) & `ML-Poly` | Static `GAM`/`ARIMA` + 11 adaptive experts; 2.5-month crisis with realized weather rather than routine-year NWP forecast risk audit |
| **This study** (`ISNE` & `ERCO`, 2025 holdout) | Day-ahead hourly load under strict `10:00 AM D−1` cutoff & archived `GFS` temp | Training-free causal 28d median & $\exp(-|\Delta T|/4)$ weighted median (`S2`) | Matched rules on `Ridge` & strict-masked-MLE `SARIMAX` (+ `HistGB`, `LSTM`, `SimilarDay`, `EIA-930` BA ref); daily worsening, 24h failure, level/shape/ramp, peak direction, & stylized decision overlap |

Prior literature already established systematic drift under demand growth/structural breaks and residual/Kalman adaptation benefits. This study provides an independent leakage-audited public-data verification alongside granular failure-risk, matched-rule divergence, and stylized decision-overlap evidence—bounded by two U.S. grids, one holdout year, and stylized single-period costs.

---

## 7. Long-Term Research Program Roadmap (Outside Current Branch Scope)

### Current Research Scope
- **Completed in this finalized branch:** The shared data and evaluation foundation, concrete model comparison and training-free rolling error correction, extreme-load risk and reliability diagnostics, and stylized asymmetric decision-value analysis.
- **Development-period results only (`2022–2024`):** Meteorological information-value and nonlinear temperature feature-engineering audits (documented in `docs/STATION2_RQ1_AND_LEAKAGE_REPORT.md` and `docs/STATION3_RQ2_MODEL_COMPLEXITY_REPORT.md`).
- **Outside current branch scope:** All future research directions listed below remain open plans and have not been executed.

### Current Limitations
Key structural limitations of this branch include two-grid and single-holdout-year scope, archived weather gaps (`2022–2023` GFS humidity and radiation) and two-hub spatial coverage, historical `EIA-930` data revisions and simulated release lags, divergence between observed load and underlying demand during outages or supply constraints, absence of complete demand-response / real operating / maintenance cost data, and feature/representation differences across concrete model specifications.

### Future Research Directions
- **Historical Error Correction vs. Periodic Retraining:** Compare training-free rolling correction directly against scheduled model retraining under realistic operational and maintenance constraints.
- **Demand Forecasting and Inventory Decision-Making:** Extend the stylized Newsvendor and calibration-overlap analysis to real supply chain datasets with actual inventory holding, stockout, and ordering costs.
- **Observed Sales vs. Unconstrained Demand:** Investigate the parallel between observed grid load under outages/supply constraints and censored sales under stockouts in retail and supply chain forecasting.
- **Demand-Side Behavior & Demand Response:** Combine hourly LMP prices and curtailment logs to separate price-induced curtailment from weather-driven demand.
- **Distributed PV & Net-Load Transformation:** Incorporate behind-the-meter PV capacity and clear-sky irradiance models to model net-load ramps.
- **Extreme Disasters & Grid Resilience:** Pair utility outage feeds with ex-ante storm triggers to study when rolling correction amplifies shock errors.
- **Cross-Regional & Multi-Year Generalization:** Test whether these findings replicate across additional grids (`PJM`, `CAISO`, `MISO`, `NYISO`, ENTSO-E) and fresh holdout years.
- **Carbon Emissions & Broader Operational Impacts:** Evaluate forecast errors using time-varying locational marginal emissions rates.

---

## 8. Research Reflections

Conducting this study helped me recognize the importance of defining the operational decision early in the research process. My initial comparisons focused primarily on forecasting accuracy, while subsequent analysis revealed the importance of error direction, operational context, and asymmetric costs.

I also learned to distinguish exploratory findings from independent validation. Repeated analysis of the same holdout data can improve understanding, but new data are needed to establish whether those findings generalize.

Working with AI-assisted research tools enabled me to explore a broad range of technical approaches. Managing the scope of these analyses, questioning their practical relevance, and defining clear stopping criteria became an important part of my research experience.
