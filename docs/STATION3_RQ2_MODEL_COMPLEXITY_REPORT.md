> **Historical Development Document (Archived Record):** Written during the 2022–2024 development phase when 2025 remained sealed; some implementation details (such as SARIMAX estimation, finalized as strict-schedule-masked MLE before 2025 unlock) were superseded in V4. For final 2025 specifications and results, see [README.md](../README.md) and [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md).

# Station 3 Empirical Report (RQ2): Model Complexity, Fairness Audits, Causal Error Correction & 2025 Lock Protocol

> **Scope & Status**: Independent empirical backtest on `2022–2024` (`ISNE` and `ERCO`). Full-year `2025` (`363` non-DST days) remains **100% sealed**—zero `2025` load forecast errors were computed or inspected. All results evaluate open-data methods under explicit dispatch and publication-delay assumptions, with official Form EIA-930 Balancing Authority forecasts included strictly as a non-comparable external operational reference.

---

## 1. Exact Sample Audit, Training-Window Parity & Repaired FGLS/MLE Convergence Verification

### 1.1 Effective Sample & File Inventory
- **Development Training Window (`dev_train`)**: `2022-01-01 .. 2023-12-28` = **`723`** complete 24h non-DST days with complete archived GFS temperature (`17,352` valid target hours; `0` missing targets). Dates `2023-12-29..31` are excluded due to missing archived GFS `previous_day2` temperature; the four DST transition dates (`2022-03-13`, `2022-11-06`, `2023-03-12`, `2023-11-05`) are excluded from the 24h schedule.
- **Development Evaluation Window (`dev_eval`)**: `2024-02-01 .. 2024-12-31` = **`333`** complete 24h non-DST days = **`7,992`** valid hourly targets per grid (`0` missing).
  - **Top-20% Actual Load (`>= q80`)**: `ISNE >= 14,785.0 MW` (**`1,600` hours**, `189` peak days); `ERCO >= 62,403.0 MW` (**`1,599` hours**, `165` peak days).
  - **Top-5% Actual Load (`>= q95`)**: `ISNE >= 17,462.6 MW` (**`400` hours**); `ERCO >= 74,555.1 MW` (**`400` hours**).
  - **Top-1% Actual Load (`>= q99`)**: `ISNE >= 21,220.9 MW` (**`80` hours**); `ERCO >= 81,044.3 MW` (**`80` hours**). *(Note: quantile thresholds are window-specific ex-post load quantiles; all paired comparisons are evaluated strictly within identical evaluation windows.)*
- **Causal Error-Correction Common Evaluation Windows**:
  - **Initial Fixed Calibration Window (`Feb_28d`)**: `2024-02-01 .. 2024-02-28` = **`28`** complete 24h non-DST days (`672` hours), used exclusively as the one-shot fixed offset reference (`static_feb_1_28`, complete and published `<= D-2` by `2024-03-01 10:00` dispatch).
  - **`MarDec_304d` (`2024-03-01 .. 2024-12-31`)**: **`304`** complete 24h non-DST days (`7,296` hours; `1,460` Top-20% hours); unified evaluation window where `static_feb_1_28`, `expanding_all_complete`, and `median_28d_complete` are all causally available with `>= 28` complete days from day 1.
  - **`AprDec_274d_Full56d` (`2024-04-01 .. 2024-12-31`)**: **`274`** complete 24h non-DST days (`6,576` hours; `1,316` Top-20% hours); strict common window where all rules including `median_56d_complete` have 100% full window depth.
- **Persisted Outputs**: [`rq2_model_comparison_2024.csv`](../results/station3/rq2_model_comparison_2024.csv) (`60` rows, included in public copy), plus archive-only development outputs (`results/station3/rq2_paired_significance_2024.csv` [`42` rows], `results/station3/rq2_error_correction_2024.csv` [`112` rows], `results/station3/rq2_error_correction_sig_2024.csv` [`136` rows], `results/station3/station3_summary_2024.json`, full `78` hourly prediction CSVs in [`results/station3/hourly_predictions/`](../results/station3/hourly_predictions/) [2 V4-pinned SARIMAX CSVs included here; remainder in full research archive], and Station 3.5 bridge outputs in `results/station35/`, available in full research archive only). Automated suite: **`26 / 26` unit tests passing** (including `0 / 1 / 27 / 28` cold-start transition boundaries, daily multi-day GFS leakage hard-guards, and `CausalSimilarDayForecaster` causality/fallback verification).

### 1.2 Training Date & Input Parity Audit + `LSTM` Full-Train Fairness Sensitivity

| Model Family / Variant | Effective Parameter Train Days | Summary of Fairness Sensitivity (`2024-02..12`, `7,992` hours) |
| :--- | :---: | :--- |
| `Ridge_Compact` / `LASSO` / `HistGB_Compact` | `723` (`2022-01-01..2023-12-28`) | Baseline full development schedule (`14` aligned lags + calendar + GFS temp + 5d-lag ERA5 RH/rad). |
| `LSTM` (Initial Early-Stop Run) | `614` (`2022-01-01..2023-09-09`) | Internal 85/15 chronological split held out last `108` days (+1 seam day) for early stopping. |
| `LSTM_723d_FullRefit` (Fairness Audit) | **`723`** (`2022-01-01..2023-12-28`) | Determines `best_epoch_` on `614/108` split, then refits scalers & weights on **all `723` days**. In `ISNE`, `seed=42` MAE drops `-20.38 MW` (`708.29 -> 687.91 MW`, $p = 0.0022$) and 3-seed mean tightens to `686.02 ± 2.21 MW` (`3-seed ens = 680.63 MW`), removing the apparent gap against `Ridge_Compact` (`690.39 MW`, $\Delta = -2.47\text{ MW}$, $p = 0.8670$). In `ERCO`, 3-seed ens improves `-122.08 MW` (`2,532.77 -> 2,410.69 MW`, $p = 0.0095$), though cross-seed std remains `±124.65 MW` and negative bias persists (`-1,576.7 MW`, `89.8%` peak under-forecast rate). |
| `SARIMAX_DynamicReg` (Repaired FGLS) | `727` calendar slots (`4` DST dates) | Hour-specific daily series `y_{d,h}` (`gls_max_iter=15, maxiter=50`); exact 1-step (`h=0..7`) / 2-step (`h=8..23`) causal Kalman filter. |
| `SARIMAX_MLE` (`727` cal vs. `723` DST-masked) | `727` vs. **`723`** (matched MLE) | Under identical `SARIMAX` MLE estimator, masking the 4 DST dates to `NaN` shifts MAE by `+0.37` to `+1.62 MW` (`< 0.22%`, see Section 1.3). |
| `Ridge_Differenced` (`DirectDifferencedRidgeForecaster`) | `721` (`2022-01-03..2023-12-28`) | Causal anchor-differenced `y_{D,h} - y_{anc}` (`2` initial boundary days without prior-day GFS excluded). |

### 1.3 Repaired 4-Component `SARIMAX` / `ARIMA` FGLS & MLE Convergence Audit
In [`src/models/dhr_arima.py`](../src/models/dhr_arima.py), convergence auditing was repaired to read `res.fit_details.converged` (outer FGLS loop) and `res.fit_details.arma_results[-1].statespace_results.mle_retvals["converged"]` (inner final BFGS state-space optimization) **separately**, alongside captured historical warnings (intermediate and final iterations) and exception fallbacks, while raising outer `gls_kwargs={"max_iter": ...}` from legacy `2` to `15` (`maxiter=50`, plus `25 / 60` verification):

| Grid | Config Label | Order | Outer Conv `/24` | Inner Final Conv `/24` | Joint Conv `/24` | Hrs w/ Hist Warnings `/24` (Types) | Fallbacks `/24` | Overall MAE (MW) | Bias (MW) | Peak-20% Under (MW) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ISNE` | `FGLS_legacy_gls2_maxiter25` | `(2,0,1)` | **0 / 24** | 18 / 24 | 0 / 24 | 24 / 24 (`UserWarning`, `ConvergenceWarning`) | 0 / 24 | 740.38 | +49.74 | 867.95 |
| `ISNE` | **`FGLS_converged_gls15_maxiter50`** *(primary)* | `(2,0,1)` | **19 / 24** | **23 / 24** | 18 / 24 | 8 / 24 (`UserWarning`, `ConvergenceWarning`) | 0 / 24 | **737.58** | +43.14 | **862.37** |
| `ISNE` | `FGLS_converged_gls25_maxiter60` *(check)* | `(2,0,1)` | **24 / 24** | 22 / 24 | 22 / 24 | 5 / 24 (`ConvergenceWarning`) | 0 / 24 | **737.58** | +43.14 | **862.37** |
| `ISNE` | `FGLS_ctrl_d_gls15_maxiter50` | `(2,1,1)` | 11 / 24 | 24 / 24 | 11 / 24 | 24 / 24 (`UserWarning`, `ConvergenceWarning`) | 0 / 24 | 737.33 | +15.51 | 813.41 |
| `ISNE` | `MLE_727cal` vs. `MLE_723mask` (`maxiter=60`) | `(2,0,1)` | 0 vs. 0 | 0 vs. 0 | 0 vs. 0 | 24 vs. 24 (`ConvergenceWarning`) | 0 vs. 0 | 737.07 vs. 737.79 (`+0.72`, $p=0.0165$) | +32.4 vs. +32.8 | 870.2 vs. 871.4 |
| `ERCO` | `FGLS_legacy_gls2_maxiter25` | `(1,1,1)` | **0 / 24** | 24 / 24 | 0 / 24 | 24 / 24 (`UserWarning`) | 0 / 24 | 1,881.32 | +3.56 | 1,783.86 |
| `ERCO` | **`FGLS_converged_gls15_maxiter50`** *(primary)* | `(1,1,1)` | **23 / 24** | **20 / 24** | 19 / 24 | 24 / 24 (`UserWarning`, `ConvergenceWarning`) | 0 / 24 | **1,881.06** | +0.99 | **1,794.81** |
| `ERCO` | `FGLS_converged_gls25_maxiter60` *(check)* | `(1,1,1)` | **24 / 24** | 20 / 24 | 20 / 24 | 24 / 24 (`UserWarning`, `ConvergenceWarning`) | 0 / 24 | **1,881.06** | +0.99 | **1,794.81** |
| `ERCO` | `FGLS_ctrl_d_gls15_maxiter50` | `(1,0,1)` | 22 / 24 | 17 / 24 | 15 / 24 | 9 / 24 (`UserWarning`, `ConvergenceWarning`) | 0 / 24 | 2,216.60 | -1,315.96 | 3,232.87 |
| `ERCO` | `MLE_727cal` vs. `MLE_723mask` (`maxiter=60`) | `(1,1,1)` | **24 vs. 23** | **24 vs. 23** | **24 vs. 23** | **0** vs. 1 (`ConvergenceWarning`, hr 15) | 0 vs. 0 | 1,879.21 vs. 1,880.34 (`+1.13`, $p=0.3236$) | -0.5 vs. -11.2 | 1,805.5 vs. 1,827.6 |

- **Key Diagnostic Findings**:
  1. **Why legacy FGLS audit undercounted outer non-convergence**: At `gls_max_iter=2`, `statsmodels` emitted `UserWarning: Feasible GLS failed to converge in 2 iterations` (`fit_details.converged == False` on `24/24` hours in both grids) rather than `ConvergenceWarning`. Directly inspecting `fit_details.converged` corrects this blind spot.
  2. **Order-selection & 2024 metric stability**: Re-running the 12-candidate validation search at `gls_max_iter=15, maxiter=35` selects the **exact same orders** (`ISNE: (2,0,1), trend='c'`; `ERCO: (1,1,1), trend='n'`). Raising `(gls_max_iter, maxiter)` from `(2, 25)` to `(15, 50)` (and `(25, 60)`, where outer FGLS converges **`24/24`** on both grids) shifts 2024 `dev_eval` MAE by only **`-2.79 MW` on `ISNE`** (`740.38 -> 737.58 MW`, $p = 0.4636$) and **`-0.26 MW` on `ERCO`** (`1,881.32 -> 1,881.06 MW`, $p = 0.8043$), with **`0.00 MW` difference** between `(15, 50)` and `(25, 60)`.
  3. **Remaining inner BFGS warnings & MLE cross-check**: Zero exception fallbacks (`0/24`) occurred in any run. Even when outer FGLS reaches `24/24` convergence (`gls_max_iter=25, maxiter=60`), `4/24` `ERCO` hours (`[5, 10, 13, 16]`) and `2/24` `ISNE` hours (`[0, 19]`) report `inner_final_converged == False` on collinear exogenous columns (`ISNE` direct `MLE` has `0/24` inner convergence due to 5-knot spline collinearity). However, on `ERCO`, direct `MLE` at `maxiter=60` converges **`24/24` with `0` warnings** and achieves `MAE = 1,879.21 MW`—within `1.85 MW` (`0.10%`) of repaired FGLS (`1,881.06 MW`).

---

## 2. Core Tier C Comparison, Controlled `d=1` vs. `d=0` Ablation & Tail Risk (`2024-02..12`)

### 2.1 Full 333-Day (`7,992`-Hour) Core Summary (with Repaired FGLS `gls_max_iter=15, maxiter=50`)

| Grid | Model (Tier C unless noted) | Train Days | Overall MAE / Bias (MW) | Over-Mean / Rate | Peak-20% MAE / Under / Over (MW) | Peak-5% MAE / Under (MW) | Peak-1% MAE / Under (MW) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ISNE` | `Seasonal_Naive_168h` (Tier 0) | 0 | 1,373.49 / +15.4 | 694.5 / 50.6% | 2,320.2 / 1,725.3 / 594.9 | 3,633.0 / 3,177.7 | 4,447.7 / 4,427.6 |
| `ISNE` | `Ridge_Compact` (5-knot Spline) | 723 | 690.39 / +95.1 | 392.8 / 53.5% | **872.4** / **633.2** / 239.3 | **1,160.2** / **994.2** | 1,309.0 / 1,261.5 |
| `ISNE` | `Ridge_Tuned_HDD_CDD_Interact` | 723 | 693.16 / +99.0 | 396.1 / 53.4% | 873.1 / 634.5 / 238.6 | 1,185.1 / 998.4 | **1,231.5** / **1,105.9** |
| `ISNE` | `Ridge_Differenced` (Spline diff) | 721 | 805.27 / -123.4 | 341.0 / 46.1% | 1,192.2 / 987.2 / 205.1 | 1,750.8 / 1,598.9 | 1,949.8 / 1,895.0 |
| `ISNE` | `SARIMAX_DynamicReg` `(2,0,1)` | 727 cal | 737.58 / +43.1 | 390.4 / 54.1% | 1,076.9 / 862.4 / 214.6 | 1,650.5 / 1,537.9 | 2,096.5 / 2,081.0 |
| `ISNE` | `HistGB_Compact` | 723 | 709.26 / +81.0 | 395.2 / 52.7% | 968.9 / 765.5 / 203.4 | 1,418.3 / 1,291.9 | 1,746.1 / 1,734.4 |
| `ISNE` | `LSTM_723d_FullRefit_Rep` (`seed=42`) | 723 | **687.91** / +61.6 | 374.7 / 52.4% | 912.4 / 669.1 / 243.3 | 1,365.0 / 1,161.6 | 1,627.1 / 1,528.4 |
| `ISNE` | `LSTM_723d_FullRefit_3SeedEns` | 723 | **680.63** / +64.4 | 372.5 / 53.0% | 885.9 / 639.2 / 246.8 | 1,254.9 / 1,063.0 | 1,431.3 / 1,357.3 |
| `ISNE` | *`EIA930_BA_DayAhead_Forecast`* *(Ext Ref)* | *ISO* | *338.74 / -232.2* | *53.3 / 31.7%* | *297.8 / 196.0 / 101.8* | *322.5 / 187.2* | *370.4 / 165.2* |
| `ERCO` | `Seasonal_Naive_168h` (Tier 0) | 0 | 4,108.04 / +3.2 | 2,055.6 / 49.0% | 5,908.7 / 4,075.6 / 1,833.2 | 5,619.4 / 5,225.4 | 2,557.3 / 2,477.3 |
| `ERCO` | `Ridge_Compact` (Quadratic) | 723 | 2,276.95 / -1,339.8 | 468.6 / 28.9% | 3,659.9 / 3,485.2 / 174.8 | 4,064.4 / 4,050.1 | 3,336.4 / 3,327.0 |
| `ERCO` | `Ridge_Differenced` (Quad diff) | 721 | 2,233.23 / +450.6 | **1,341.9 / 52.6%** | 2,710.3 / 900.8 / **1,809.4** | 2,423.5 / 722.7 (Over `1,701`) | 2,432.6 / 74.7 (Over **`2,358`**) |
| `ERCO` | `SARIMAX_d0_Control` `(1,0,1)` | 727 cal | 2,216.60 / -1,316.0 | 450.3 / 25.8% | 3,439.5 / 3,232.9 / 206.6 | 3,674.3 / 3,616.3 | 3,535.6 / 3,439.2 |
| `ERCO` | **`SARIMAX_DynamicReg` `(1,1,1)`** | 727 cal | **1,881.06** / **+1.0** | 941.0 / 47.2% | **2,421.7** / 1,794.8 / 626.9 | **2,251.8** / 1,917.5 | **2,173.6** / 1,790.0 |
| `ERCO` | `HistGB_Compact` | 723 | 2,490.34 / -1,675.6 | 407.4 / 21.5% | 3,536.7 / 3,180.3 / 356.5 | 4,289.7 / 4,279.6 | 4,124.1 / 4,124.1 |
| `ERCO` | `LSTM_723d_FullRefit_Rep` (`seed=42`) | 723 | 2,561.35 / -1,771.5 | 394.9 / 25.1% | 3,883.4 / 3,742.3 / 141.1 | 4,190.0 / 4,189.6 | 3,796.8 / 3,795.5 |
| `ERCO` | `LSTM_723d_FullRefit_3SeedEns` | 723 | 2,410.69 / -1,576.7 | 417.0 / 26.2% | 3,463.2 / 3,277.5 / 185.8 | 3,625.2 / 3,614.6 | 3,070.0 / 3,048.9 |
| `ERCO` | *`EIA930_BA_DayAhead_Forecast`* *(Ext Ref)* | *ISO* | *1,067.51 / +205.0* | *636.3 / 53.7%* | *1,336.2 / 609.4 / 726.8* | *1,099.4 / 587.4* | *1,005.0 / 604.7* |

### 2.2 Controlled `SARIMAX` (`d = 1` vs. `d = 0`) & Differenced Ridge Trade-Off
- Under repaired FGLS (`gls_max_iter=15, maxiter=50`), holding all inputs and ARMA orders identical in `ERCO`, switching only $d: 0 \to 1$ reduces MAE by **`-335.54 MW`** on `ARMA(1,1)` (`2,216.60 -> 1,881.06 MW`, $p < 0.0001$), **`-234.71 MW`** on `ARMA(2,1)` ($p = 0.0001$), and **`-324.29 MW`** on `SARMA(1,1)x(1,0)_7` ($p < 0.0001$), while cutting conditional Top-20% under-forecasting by **`1,173–1,438 MW`** ($p = 0.0005$). On stationary `ISNE`, $d = 1$ vs. $d = 0$ yields no statistically significant change in overall MAE (`-0.25` to `-18.96 MW`, all $p > 0.07$).
- Formal `DirectDifferencedRidgeForecaster` (`Ridge_Differenced`) eliminates negative bias in `ERCO` (`Peak-20% Under = 900.8 MW`, `Peak-1% Under = 74.7 MW`), **but at a steep over-forecasting penalty** (`Overall Bias = +450.6 MW`, `Peak-20% Over = 1,809.4 MW`, `Peak-1% Over = 2,357.8 MW`, overall MAE `2,233.23 MW`, `+352.18 MW` worse than `SARIMAX(1,1,1)`), and worsens stationary `ISNE` MAE by `+114.89 MW`.

---

## 3. Causal Ongoing Error Correction Under Load Drift: Adaptation Controls, Missing-Data Definition & Nuanced Findings

> **Research Question**: *When load patterns drift over time, to what extent does strictly causal ongoing self-correction using recent realized forecast errors outperform static one-shot calibration or infinite-memory error averaging, and how much does it narrow the gap between simple static models (`Ridge`), deep models (`LSTM_723d`), and state-space models (`SARIMAX`)?*

### 3.1 Strict Missing-Data Definition of "Known Complete Day" & Correction Rules
To avoid ambiguity when real-world EIA-930 telemetry contains partial-day gaps or multi-day outages (e.g., `ERCO 2025-12-04..05`), [`apply_causal_error_correction`](../src/evaluation/hourly_diagnostics.py) enforces a strict day-level **Known Complete Day** rule (verified by `test_complete_day_missing_data_and_cold_start_rules` in [`tests/test_station3_models.py`](../tests/test_station3_models.py)):
1. **Known Complete Day (`d` relative to target day `D` at `10:00` local `D-1` dispatch, `avail_utc_D = dispatch_utc_D - 3h <= D-1 07:00` local)**:
   - Past date satisfies `d <= D - 2`;
   - All `24` scheduled local hours `h in {0, ..., 23}` exist in the table with `target_utc_{d,h} <= avail_utc_D`;
   - **All `24 / 24` hours have finite realized `y_true_mw` AND finite `y_pred_mw` (`0` missing hours)**. If even 1 hour of day `d` is `NaN`, the entire date `d` is excluded from the complete-day pool so that all 24 hours of day `D` are calibrated on the **exact same set of complete reference dates**.
   - **Window selection (`median_Wd_complete`)**: Selects the most recent `W` dates from the Known Complete Day pool (ordered chronologically, regardless of calendar gaps from DST or missing-data exclusions). During post-refit cold-start (`cold_start_fill_zero=True`), if `0` Known Complete Days exist, offset is `0.0 MW` (`is_cold_start_uncorrected = 1`); during days `1 .. W-1`, it uses the median of all `k in [1, W-1]` available Known Complete Days before reaching steady-state `W` on complete day `W + 2`.
2. **Evaluated Causal Rules (Zero Extra Hyperparameter Tuning)**:
   - `none`: uncorrected forecast ($\hat{c}_{D,h} = 0$).
   - `static_feb_1_28`: **one-shot fixed offset** equal to the per-hour median error on `2024-02-01 .. 2024-02-28` (`28` complete days, causally published `<= D-2` by `2024-03-01`), held frozen across `2024-03-01 .. 2024-12-31`.
   - `expanding_all_complete`: **expanding all-history ongoing offset** equal to the per-hour median across **all** Known Complete Days from `2024-02-01` through `D - 2`.
   - `median_{14,28,56}d_complete`: **rolling local ongoing offset** equal to the per-hour median across the most recent `W in {14, 28, 56}` Known Complete Days `<= D - 2`.
   - `latest_avail_same_hour`: single most recent available finite same-hour residual (`<= avail_utc_D`: `D-1` for `h=0..7`, `D-2` for `h=8..23`, walking back to the latest finite observation if missing).

### 3.2 Three-Way Adaptation Control (`Static Feb 1–28` vs. `Expanding All` vs. `28d Rolling`) on `MarDec_304d` (`2024-03-01..2024-12-31`, `304` Complete Days = `7,296` Hours)

| Grid | Model | Correction Rule | Overall MAE (MW) | Bias (MW) | Over-Mean (MW) | Peak-20% MAE / Under / Over (MW) | Peak-5% MAE / Under / Over (MW) | Peak-1% MAE / Under / Over (MW) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ERCO`** | **`Ridge_Compact`** | `none` | 2,363.23 | -1,442.8 | 460.2 | 3,728.8 / 3,554.2 / 174.5 | 4,072.3 / 4,062.0 / 10.2 | 3,386.1 / 3,386.1 / 0.0 |
| `ERCO` | `Ridge_Compact` | **`static_feb_1_28`** *(1-shot)* | **2,448.91** | -1,585.6 | 431.7 | 3,588.9 / 3,391.4 / 197.6 | 3,826.8 / 3,812.0 / 14.8 | 3,124.6 / 3,124.6 / 0.0 |
| `ERCO` | `Ridge_Compact` | **`expanding_all_complete`** | **2,032.94** | -561.5 | 735.7 | 2,874.1 / **2,524.0** / 350.1 | 2,831.1 / **2,763.8** / 67.3 | 1,941.3 / 1,820.5 / 120.8 |
| **`ERCO`** | **`Ridge_Compact`** | **`median_28d_complete`** | **1,943.92** | +164.3 | 1,054.1 | **2,282.8 / 1,398.5 / 884.3** | **1,692.9 / 1,289.6 / 403.4** | **1,278.8 / 847.8 / 431.0** |
| `ERCO` | `SARIMAX (1,1,1)` | `none` | **1,910.27** | -63.6 | 923.4 | 2,433.6 / 1,823.7 / 609.9 | 2,248.8 / 1,926.3 / 322.5 | 2,207.8 / 1,884.3 / 323.5 |
| `ERCO` | `SARIMAX (1,1,1)` | `static_feb_1_28` | 2,141.29 | -958.2 | 591.6 | 2,915.8 / 2,523.1 / 392.7 | 2,741.9 / 2,570.7 / 171.2 | 2,660.4 / 2,453.6 / 206.8 |
| `ERCO` | `SARIMAX (1,1,1)` | `expanding_all_complete` | 1,937.51 | -166.4 | 885.6 | 2,487.3 / 1,869.8 / 617.5 | 2,238.8 / 1,898.6 / 340.1 | 2,121.2 / 1,764.9 / 356.3 |
| `ERCO` | `SARIMAX (1,1,1)` | `median_28d_complete` | 1,994.95 | +203.8 | 1,099.4 | 2,353.3 / 1,377.5 / 975.9 | 1,984.2 / 1,338.4 / 645.8 | 1,840.4 / 1,284.9 / 555.4 |
| `ERCO` | `LSTM_723d_Rep` | `none` | 2,591.67 | -1,871.8 | 359.9 | 3,943.8 / 3,803.3 / 140.5 | 4,172.4 / 4,171.9 / 0.5 | 3,859.0 / 3,859.0 / 0.0 |
| `ERCO` | `LSTM_723d_Rep` | `static_feb_1_28` | 2,665.05 | -1,971.1 | 347.0 | 3,679.7 / 3,508.6 / 171.2 | 3,745.9 / 3,745.5 / 0.4 | 3,341.7 / 3,341.7 / 0.0 |
| `ERCO` | `LSTM_723d_Rep` | `expanding_all_complete` | 2,047.09 | -482.0 | 782.6 | 2,608.4 / 2,189.4 / 419.0 | 2,386.2 / 2,270.3 / 115.9 | 1,934.9 / 1,782.9 / 151.9 |
| `ERCO` | `LSTM_723d_Rep` | `median_28d_complete` | **1,985.98** | +163.2 | 1,074.6 | **2,196.6 / 1,304.6 / 892.0** | **1,540.7 / 1,096.5 / 444.3** | **1,515.1 / 1,122.6 / 392.5** |
| `ERCO` | `LSTM_723d_3SeedEns` | `none` / `static_feb` | 2,422.04 / 2,486.74 | -1,661 / -1,729 | 380.8 / 378.8 | 3,511.9 (U `3,327`) / 3,199.7 (U `2,965`) | 3,599.8 (U `3,592`) / 3,109.5 (U `3,091`) | 3,083.5 / 2,601.1 |
| `ERCO` | `LSTM_723d_3SeedEns` | `expanding` / **`median_28d`** | 1,974.20 / **1,921.51** | -388.9 / +143.7 | 792.6 / 1,032.6 | 2,439.2 (U `1,952`) / **2,132.3 (U `1,244`)** | 2,156.0 (U `1,988`) / **1,481.8 (U `1,022`)** | 1,556.6 / **1,406.6** |
| `ISNE` | `Ridge_Compact` | `none` / `static_feb` | 702.05 / 702.52 | +81.8 / -244.1 | 391.9 / 229.2 | 922.4 (U `672`) / 1,117.3 (U `920`) | 1,192.1 (U `1,028`) / 1,419.8 (U `1,313`) | 1,345.6 / 1,482.3 |
| `ISNE` | `Ridge_Compact` | `expanding` / **`median_28d`** | 684.40 / **676.73** | -118.0 / -75.6 | 283.2 / 300.6 | 1,016.2 (U `801`) / **940.7 (U `653`)** | 1,298.0 (U `1,172`) / **1,160.1 (U `928`)** | 1,458.9 / **1,218.7** |
| `ISNE` | `SARIMAX (2,0,1)` | `none` / `static_feb` / `28d` | 756.95 / 760.45 / 754.29 | +31.7 / -133.7 / -67.1 | 394.3 / 313.4 / 343.6 | U: 920.3 / 1,047.7 / **807.7** | U: 1,604.7 / 1,753.1 / **1,362.4** | U: 2,103 / 2,138 / **1,745** |
| `ISNE` | `LSTM_723d_3SeedEns` | `none` / `static_feb` / `28d` | 689.32 / 709.00 / 688.44 | +44.8 / -279.8 / -76.1 | 367.1 / 214.6 / 306.2 | U: 674.2 / 909.9 / 707.8 | U: 1,096.8 / 1,370.8 / 1,049.1 | U: 1,405 / 1,599 / **1,306** |

- **Why Continuous Rolling Self-Correction (`median_28d_complete`) Matters Specifically**:
  1. **One-shot static calibration (`static_feb_1_28`) fails under seasonal regime change**: On `ERCO`, calibrating once on Feb 1–28 winter residuals **significantly worsens overall MAE across every model** (`Ridge`: `+85.68 MW`, $p < 0.0001$; `LSTM_723d_Rep`: `+73.38 MW`, $p < 0.0001$; `LSTM_3SeedEns`: `+64.70 MW`, $p < 0.0001$; `SARIMAX`: `+231.02 MW`, $p < 0.0001$), and on `ISNE` it significantly worsens Peak-20% under-forecasting across all models (`+127` to `+248 MW`, $p = 0.0005$). Rolling `median_28d_complete` outperforms `static_feb_1_28` on `ERCO Ridge` by **`-504.99 MW` overall MAE** ($p = 0.0001$) and **`-1,992.91 MW` Peak-20% under-forecasting** ($p = 0.0005$), and on `ISNE Ridge` by **`-25.79 MW` overall MAE** ($p = 0.0419$) and **`-267.03 MW` Peak-20% under-forecasting** ($p = 0.0005$).
  2. **Rolling 28-day memory (`median_28d_complete`) adapts to summer peak regimes far faster than infinite-memory `expanding_all_complete`**: While `expanding_all_complete` reduces `ERCO Ridge` overall MAE (`2,363.23 -> 2,032.94 MW`), accumulated winter/spring residuals dilute summer cooling adaptation, leaving `Peak-20% Under = 2,524.01 MW` (`82.3%` under-forecast rate). Switching from `expanding_all_complete` to rolling `median_28d_complete` changes overall MAE modestly (`-89.03 MW`, $p = 0.2563$), **but slashes Peak-20% under-forecasting by `-1,125.54 MW` ($p = 0.0005$) and Peak-5% under-forecasting by `-1,474.26 MW` ($p = 0.0010$)** (with an explicit Peak-20% over-forecasting trade-off of `+534.22 MW`, $p = 0.0005$; identical pattern on `ERCO LSTM_723d_Rep`: `-884.84 MW` Peak-20% under, $p = 0.0005$, and `ISNE Ridge`: `-148.88 MW` Peak-20% under, $p = 0.0005$).

### 3.3 Nuanced Single-Day Correction (`latest_avail_same_hour`) & Individual `ERCO LSTM` Seed Audit
- **Why single-day `latest_avail_same_hour` is NOT universally worse on overall MAE**: Subtracting a single day's same-hour residual removes persistent mean bias $\mu$, but roughly doubles day-to-day weather/calendar residual innovation variance ($\text{Var}(e_t - e_{t-\Delta}) \approx 2\sigma^2(1 - \rho_\Delta)$).
  - On **low-bias models**, variance amplification dominates and overall MAE degrades sharply across all models and seeds: `ISNE` (`+199.6` to `+276.2 MW`, all $p < 0.0001$, including all 6 individual `ISNE LSTM` seeds `+246.6` to `+271.2 MW`) and `ERCO SARIMAX(1,1,1)` (`+708.74 MW` on `MarDec_304d`, $p < 0.0001$).
  - On **heavily negatively biased `ERCO` static models** (`|\mu| \approx 1,400\text{--}2,200\text{ MW}`), removing ~`2 GW` of level bias substantially offsets the variance penalty (`ERCO Ridge`: `+91.36 MW`, $p = 0.5355$ on `MarDec_304d`; `+28.61 MW`, $p = 0.8582$ on `AprDec_274d`), and **several individual `ERCO LSTM` seeds achieve lower point overall MAE under `latest_avail_same_hour` than uncorrected `none`**:
    - `ERCO LSTM_723d_seed42` (`none` bias `-1,871.8 MW` on `MarDec_304d`, `-1,998.2 MW` on `AprDec_274d`): `+13.96 MW` ($p = 0.9307$) on `MarDec_304d`, and **`-42.72 MW` lower point MAE** (`2,711.31 -> 2,668.59 MW`, $p = 0.8077$) on `AprDec_274d`, while cutting Peak-20% under-forecasting by `-2,201.45 MW` ($p = 0.0005$).
    - `ERCO LSTM_723d_seed202` (`none` bias `-1,801.2` / `-1,906.6 MW`): **`-26.14 MW`** (`2,474.16 -> 2,448.02 MW`, $p = 0.8474$) on `MarDec_304d` and **`-74.39 MW`** (`2,576.01 -> 2,501.62 MW`, $p = 0.6165$) on `AprDec_274d`.
    - `ERCO LSTM_614d_seed202` (`none` bias `-2,076.7` / `-2,211.3 MW`): **`-200.49 MW`** (`2,699.08 -> 2,498.59 MW`, $p = 0.2097$) on `MarDec_304d` and **`-268.85 MW`** (`2,820.76 -> 2,551.91 MW`, $p = 0.1224$) on `AprDec_274d` (whereas less biased `seed=102` worsens by `+84.25` to `+232.58 MW`).
  - However, across **every** `ERCO` model and seed, `median_28d_complete` outperforms `latest_avail_same_hour` by **`510` to `633 MW`** in overall MAE because a 28-day median removes the persistent level bias *without* injecting single-day residual noise.

### 3.4 Exact Cross-Model Gap Framing (vs. Uncorrected `SARIMAX` AND Both-Corrected `SARIMAX`)
To prevent misinterpreting baseline choice or $p$-values, we report both reference comparisons side by side:

| Grid | Window | Paired Cross-Model Comparison | $\Delta$ Overall MAE (MW) & 95% Block-Boot CI | HLN-DM $p$ | $\Delta$ Peak-20% Under (MW) & $p$ | $\Delta$ Peak-20% Over (MW) & $p$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `ERCO` | `MarDec_304d` | **Before Correction**: `Ridge(none) - SARIMAX(none)` | **`+452.96`** (`[+254.06, +686.80]`) | `0.0001` | `+1,730.54` (`0.0005`) | `-435.38` (`0.0005`) |
| `ERCO` | `MarDec_304d` | **vs. Uncorrected `SARIMAX`**: `Ridge(28d) - SARIMAX(none)` | **`+33.65`** (`[-70.07, +146.80]`) | `0.5537` | `-425.23` (`0.0140`) | `+274.38` (`0.0055`) |
| `ERCO` | `MarDec_304d` | **Both `28d` Corrected**: `Ridge(28d) - SARIMAX(28d)` | **`-51.03`** (`[-128.15, +32.49]`) | `0.2144` | `+21.00` (`0.8311`) | `-91.59` (`0.1909`) |
| `ERCO` | `MarDec_304d` | **vs. Uncorrected `SARIMAX`**: `LSTM723d_3SeedEns(28d) - SARIMAX(none)` | **`+11.24`** (`[-99.84, +132.84]`) | `0.8499` | `-579.71` (`0.0005`) | `+278.36` (`0.0025`) |
| `ERCO` | `MarDec_304d` | **Both `28d` Corrected**: `LSTM723d_3SeedEns(28d) - SARIMAX(28d)` | **`-73.44`** (`[-171.58, +23.12]`) | `0.1445` | `-133.48` (`0.1484`) | `-87.61` (`0.2839`) |
| `ERCO` | `MarDec_304d` | **Both `28d` Corrected**: `LSTM723d_3SeedEns(28d) - Ridge(28d)` | **`-22.41`** (`[-112.00, +64.83]`) | `0.6359` | `-154.48` (`0.1079`) | `+3.98` (`0.9305`) |
| `ERCO` | `AprDec_274d` | **Both `56d` Corrected**: `Ridge(56d) - SARIMAX(56d)` *(vs. `SARIMAX(none)`)* | **`-11.88`** ($p=0.8054$) *(vs. `+18.08`, $p=0.7316$)* | `0.8054` | `+113.92` (`0.4368`) | `-105.65` (`0.1089`) |
| `ISNE` | `MarDec_304d` | **Both `28d` Corrected**: `Ridge(28d) - SARIMAX(28d)` *(vs. `SARIMAX(none)`)* | **`-77.55`** (`[-113.78, -36.84]`) *(vs. `-80.21`)* | `0.0001` | `-155.18` (`0.0240`) | `-18.86` (`0.6002`) |
| `ISNE` | `MarDec_304d` | **Both `28d` Corrected**: `LSTM723d_3SeedEns(28d) - Ridge(28d)` | **`+11.71`** (`[-13.51, +41.01]`) | `0.4047` | `+55.22` (`0.1754`) | `-13.35` (`0.5562`) |

- **Rigorous Statistical Interpretation**:
  1. The **`92.6%` point-MAE gap reduction** (`+452.96 MW -> +33.65 MW`) on `ERCO MarDec_304d` specifically compares `Ridge(28d)` (`1,943.92 MW`) against **uncorrected `SARIMAX(none)`** (`1,910.27 MW`), because `SARIMAX(1,1,1)` already embeds 1-/2-step causal differencing and applying a second `28d` median shift degrades `SARIMAX` by `+84.68 MW` (`1,910.27 -> 1,994.95 MW`, $p = 0.0216$). When **both** models receive identical `28d` correction, `Ridge(28d)` has a `-51.03 MW` lower point MAE than `SARIMAX(28d)` (`1,943.92` vs. `1,994.95 MW`, $p = 0.2144$).
  2. **Non-significance $\neq$ model equivalence**: Because 95% block-bootstrap confidence intervals span roughly `[-70, +147] MW` (`ERCO`) and `[-14, +41] MW` (`ISNE`) without pre-registered equivalence margins (TOST), $p > 0.05$ means **no statistically significant difference was detected at the 5% level in this sample—not that the models are statistically equivalent**.

---

## 4. Single-Factor Counterfactual Audits on Concrete 2024 Error Cases

Single-factor perturbations on frozen `dev_train` `Ridge_Compact` separate verified contributors from unverified post-hoc explanations:
1. **`ISNE 2024-06-19 17:00`** (Juneteenth + heatwave onset, `y_true = 22,751 MW`, `Ridge` err `-2,490.0 MW`, official `EIA-930` `22,560 MW [-191 MW]`): Flipping **only** `is_holiday: 1 -> 0` raises `Ridge` by **`+652.9 MW` (explaining only `26.2%`)**; swapping GFS→ERA5 temp changes prediction by `-826.2 MW`; aux RH/rad `+11.8 MW`. The remaining `~1,837 MW` coincides with depressed pre-heatwave lag loads (`06-17 = 16,581 MW`, `06-12 = 14,439 MW`) and unmodeled multi-day thermal buildup.
2. **`ISNE 2024-07-06 18:00`** (`y_true = 19,179 MW`, `Ridge` err `-3,098.4 MW`, official `19,240 MW [+61 MW]`): Swapping **only** GFS (`22.85°C`) → ERA5 (`27.09°C`) raises `Ridge` by **`+2,353.0 MW` (`75.9%` of error)**; aux RH/rad adds `+79.8 MW`.
3. **`ERCO 2024-07-29 16:00`** (`y_true = 79,784 MW`, `Ridge` err `-9,447.1 MW`, `SARIMAX` `-4,384.5 MW`, official `77,611 MW [-2,173 MW]`): Neither temperature (`-760.6 MW`) nor aux RH/rad (`-530.7 MW`) explains the gap; it compounds static 2022–2023 level anchoring with low weekend/prior-week load lags (`07-27 = 64,778 MW`, `07-22 = 68,578 MW`).
4. **`ERCO 2024-08-20 17:00`** (2024 peak `85,544 MW`, `Ridge` err `-1,072.5 MW`, official `85,921 MW [+377 MW]`): Swapping GFS (`41.55°C`) → ERA5 (`37.40°C`) drops `Ridge` by **`-5,598.4 MW`**, showing a `+4.15°C` GFS warm bias masked `~5.6 GW` of static-level under-forecasting.
5. **`ERCO 2024-07-08 16:00`** (Hurricane Beryl, `y_true = 54,714 MW`): Official ERCOT day-ahead forecast (`65,246 MW`, **`+10,532 MW`**) closely matched `SARIMAX` (`65,021 MW`, `+10,307 MW`), confirming unscheduled storm distribution outages cannot be separated from weather-adjusted demand a day ahead.

---

## 5. External Operational Reference (`EIA-930`) & Epistemic Framing of the `ISNE` `01:00–04:00` Overnight Gap

### 5.1 Verified Empirical Phenomenon (2024 `EIA-930` Data)
Official `Demand Forecast (MW)` vs. `Demand (MW)` matched `7,992 / 7,992` hours (`0` missing) in both grids (`ISNE` 24h MAE `338.74 MW`, Bias `-232.19 MW`; `ERCO` 24h MAE `1,067.51 MW`, Bias `+204.98 MW`). Stratifying `ISNE` (`Demand Forecast - Demand`) by local hour establishes a **verified empirical phenomenon**:
- **Overnight `01:00–04:00` local**: `mean_diff = -696.97 MW` (`median = -670.5 MW`, **`96.1%` negative** across `1,332` hours; trough at `03:00` = `-751.8 MW`), larger in magnitude on **weekdays (`-787.5 MW`)** than **weekends (`-466.7 MW`)**, and largest in **July–August (`-950.5` to `-998.5 MW`)**.
- **Daytime `06:00–23:00` & Evening Peak `16:00–19:00`**: Daytime MAE is **`250.11 MW`** (`mean_diff = -109.7 MW`), and evening peak `16:00–19:00` has near-zero mean difference (**`+56.7 MW`**, MAE `219.84 MW`, negative-difference rate `41.2%`); a smaller midday dip (`-284` to `-317 MW`) appears at `11:00–13:00`. (In `ERCO`, `01:00–04:00` mean difference is `-160.1 MW`, `55.9%` negative.)

### 5.2 Form EIA-930 Instruction Check & Downgrade of Explanations to Unverified Hypotheses
- **Form EIA-930 Reporting Instructions Across Versions**: Re-checking Form EIA-930 instructions shows that, while earlier operational discussions contrasted Balancing Authority net generation/load telemetry against ISO Net Energy for Load (NEL), updated Form EIA-930 instructions **also explicitly direct Balancing Authorities to exclude known energy-storage charging (including pumped-storage hydro pumping and utility-scale battery charging) when reporting `Demand (MW)`**, so that `Demand` represents end-use consumption rather than storage charging. However, EIA-930 technical notes also document that individual Balancing Authorities differ in real-time metering visibility of storage/DARD loads, historical submission implementations, and post-hoc settlement revisions.
- **Unverified Hypotheses (`待验证假设` — Not Proven by Current Open Data)**: Because we do not possess ISO-NE's internal sub-hourly settlement telemetry showing exact hourly storage exclusions in its EIA-930 feed versus its day-ahead forecast feed, **all** candidate explanations for the `-696.97 MW` overnight difference must remain **unverified hypotheses**:
  1. *Hypothesis A (Residual Pumped-Storage / Battery DARD Reporting Asymmetry)*: Practical differences in how pumped-storage pumping (e.g., Northfield Mountain / Bear Swamp) or battery charging is metered or excluded between ISO-NE's submitted `Demand Forecast` feed and its realized/revised `Demand` feed on EIA-930.
  2. *Hypothesis B (Forecast Formation Cutoff & Post-Hoc Demand Revisions)*: Timing differences between the day-ahead forecast submission snapshot and subsequent meter/settlement revisions to realized `Demand (MW)`.
  3. *Hypothesis C (BTM Distributed Generation / Load Estimation Conventions & Systematic Overnight Bias)*: Differences in behind-the-meter solar/load reconstitution (especially relevant to `11:00–13:00`) or genuine overnight model conservatism.
- **Strict Methodological Handling**: We **do not** assert that ISO-NE's official forecast is erroneous, nor do we assert pumped storage as a proven cause. `EIA930_BA_DayAhead_Forecast` is treated **strictly as a non-comparable external operational reference** (reporting both 24h and daytime `06:00–23:00` descriptive metrics).

---

## 6. Re-Frozen Pre-Registered Specification for Station 4 (Independent 2025 Final Verification)

> **Three-Layer 2025 Data-Hygiene Distinction**:
> 1. *Disk File Storage*: Processed panels (`*_hourly_2021_2025.csv`) contain `2021–2025` rows on disk (downloaded in Station 1/1.5 solely for provenance and completeness verification).
> 2. *Development-Phase Slicing*: Every Station 2, Station 3, and Station 3.5 training, tuning, and evaluation script filters strictly to `local_year <= 2024` prior to modeling or error evaluation.
> 3. *2025 Forecast-Error Seal*: **Zero `2025` load forecasts have been generated and zero `2025` load forecast errors have been computed or inspected.** No hyperparameters, model families, `S2` weight scale ($\tau = 4.0^\circ\text{C}$), `SimilarDay` alert thresholds (`<= 2024` p95), or transition rules will be modified after unlocking `2025`.

### 6.1 Frozen Splits, Calibration Pairing & Model Suite (Zero Extra Models)
- **Splits** (unified with [`configs/benchmark_config.yaml`](../configs/benchmark_config.yaml)):
  - `final_train`: `2022-01-01 .. 2024-12-30` (3-year GFS-complete non-DST schedule; 1-day seam gap before `2025-01-01` dispatch at `2024-12-31 10:00` local).
  - `cal_residuals_2024`: Unified **`2024-03-01 .. 2024-12-30` (`303` complete 24h days = `7,272` finite hours)** out-of-sample residuals, enforced via [`assert_matched_calibration_residuals`](../src/evaluation/hourly_diagnostics.py) so that `none`, `median_28d_complete`, and `S2` (`temp_weighted_28d_complete`) use **identical calendar dates/hours and strictly rule-matched residuals** (`none -> none`, `median_28d -> median_28d`, `S2 -> S2`) for Split Conformal and stylized Newsvendor calibration. Specifically for `SARIMAX_DynamicReg`, 2024 calibration residuals are generated by the **same strict-schedule-masked L-BFGS State-Space MLE estimator** (`sarimax_strictmask_mle_2024.csv`) rather than legacy Station 3 FGLS residuals, ensuring estimator parity between 2024 calibration and 2025 evaluation. *Transparency disclosure*: `2024` out-of-sample residuals were also inspected during Stations 2–3.5 development rather than being a virgin holdout calibration set.
  - `final_test_2025`: `2025-01-01 .. 2025-12-31` (`363` scheduled 24h non-DST days = `8,712` hourly targets per grid; raw unimputed `load_mw` with `y_valid_mask` excluding genuine missing outage hours such as `ERCO 2025-12-04..05`).
- **Frozen Model Suite** (Station 3/3.5 locked hyperparameters, refitted once on `final_train`):
  1. `Seasonal_Naive_168h`
  2. `Ridge_Compact` (`ISNE`: 5-knot Spline $\alpha=0.01$; `ERCO`: Quadratic $\alpha=5.337$)
  3. `Ridge_Differenced` (`ISNE`: Spline $\alpha=0.01$; `ERCO`: Quadratic $\alpha=18.74`)
  4. `SARIMAX_DynamicReg` (`ISNE`: `(2,0,1), trend='c'`; `ERCO`: `(1,1,1), trend='n'`, upgraded from Station 3 FGLS to **strict-schedule-masked State-Space L-BFGS MLE** [`estimator_mode='mle'`, `mle_method='lbfgs'`, `strict_schedule_mask=True`, `maxiter=250`] prior to unlocking 2025: preserves uninterrupted `1,095`-day calendar lag continuity while masking all `29` out-of-schedule days—including the 21-day `2023-12-30..2024-01-19` GFS archive gap and `6` DST dates—to `y = NaN` with exact zero likelihood weight, preventing stale forward-filled weather/calendar pairs from contaminating parameter estimation or Kalman state updates and enforcing exact `1,066`-day training parity with `Ridge/HistGB/LSTM/SimilarDay` for `P3`; full hourly convergence, warnings, fallbacks, and runtime environment are transparently disclosed in `station4_sarimax_convergence_audit.csv` without post-hoc re-tuning)
  5. `HistGB_Compact` (`ISNE`: `absolute_error, leaves=31, lr=0.03`; `ERCO`: `absolute_error, leaves=15, lr=0.08`)
  6. `LSTM_FullRefit` (3 seeds `[42, 102, 202]`, `refit_full_train=True` on 100% of `final_train` at internally determined `best_epoch_`; locked trial `#0` on `ISNE`, trial `#6` on `ERCO`)
  7. `CausalSimilarDayForecaster` (`ExpandingLib_K5` primary + `FixedTrainLib_K5` comparator; locked weights `0.70*RMSE_24h + 0.15*|dMax| + 0.15*|dMin| + 0.02*doy_diff`, $K=5$, 4-tier day-type/holiday fallback; candidate ex-ante risk threshold frozen strictly from `<= 2024` data: `ISNE` 2024 `MarDec_304d` p95 `mean_dist_c = 3.512°C`)
  8. Cross-family combinations: `EqualComb (Ridge + HistGB + LSTM_FullRefit_seed42)` and `Ridge + SARIMAX`
  - External non-comparable operational reference: `2025` official `EIA-930` BA `Demand Forecast (MW)` evaluated alongside `Ridge_Compact` and `SARIMAX_DynamicReg` strictly on **common valid timestamps** across `all_24h`, daytime `06:00–23:00`, and overnight `01:00–04:00` (`station4_eia930_external_ref.csv`).
- **Frozen Causal Error-Correction Candidates**:
  1. `none` (uncorrected);
  2. `median_28d_complete` (primary rolling-median ongoing correction);
  3. `temp_weighted_28d_complete` (`S2`, locked $\tau = 4.0^\circ\text{C}$, zero further 2024 tuning, independent 2025 candidate verification);
  4. `mean_28d_complete` (outlier-robustness comparator).

### 6.2 Pre-Specified 2025 Model-Switch Transition, Windows & Extreme-Load Cross-Evaluation
For refitted models $M_{2022\text{--}24}$, both `median_28d_complete` and `S2` (`temp_weighted_28d_complete`) reset cleanly at `2025-01-01` using **only post-refit out-of-sample Known Complete Days (`24/24` finite hours) from $M_{2022\text{--}24}$ itself** (`cold_start_fill_zero=True`):
- `k = 0` (`2025-01-01..01-02`): `offset = 0.0 MW` (`is_cold_start_uncorrected = 1`);
- `1 <= k <= 27` (`2025-01-03..01-29`): transitional median / temperature-weighted median over all `k` available post-refit Known Complete Days (`is_warmup_partial_window = 1`);
- `k >= 28` (`2025-01-30..12-31`, automatically skipping any incomplete/missing-load days such as `ERCO 2025-12-04..05` and reaching back to retain `28` complete days): steady-state `28`-complete-day window.

**Pre-Specified Evaluation Windows**:
- **(W1) Full-Year 2025 (`2025-01-01 .. 2025-12-31`, `363` scheduled days)** — primary end-to-end operational summary including transition cost;
- **(W2) Switch-Transition Warmup (`2025-01-01 .. 2025-01-29`, `29` days)** — isolated cold-start transition diagnostic;
- **(W3) Steady-State 28-Complete-Day Window (`2025-01-30 .. 2025-12-31`, `334` scheduled days)** — primary confirmatory window for evaluating steady-state error-correction effects;
- **(W4) Multi-Label 4-Regime $\times$ Ex-Post Actual Load Tail Cross-Evaluation** (`cross_evaluate_regime_by_load_tails`, retaining Full Sample alongside every stratum): Cross-tabulates the four independent event regimes (`Routine Only`, `Predictable Special Events`, `Extreme Weather / DR` [incl. pre-registered `ERCO 2025-02` winter price response & `ISNE 2025-06-24` heatwave DR], `Sudden Outage Shocks`) against **ex-post actual load quantiles (`All Hours`, `Top-20%`, `Top-5%`, `Top-1%`)**, specifically auditing whether `S2` trades overall MAE gains against extreme-peak (`Top-1%`/`Top-5%`) under-forecasting risk. *Strict boundary*: actual load quantiles (`q80 / q95 / q99`) are restricted exclusively to post-hoc evaluation stratification and are never used as model inputs or dispatch triggers.

### 6.3 Unified Primary Hypotheses, Primary Confirmatory Family ($m = 8$), Exploratory Scope & Holm–Bonferroni Control
**Multiple-Testing Rule**: Within the pre-specified Primary Confirmatory Family ($m = 8$), raw **unrounded `float64` $p$-values** are passed to [`holm_bonferroni_adjust`](../src/evaluation/statistical_tests.py) (step-down Holm–Bonferroni FWER control at $\alpha = 0.05$; verified on synthetic data in [`test_metrics_and_cost.py`](../tests/test_metrics_and_cost.py)). Both raw $p$, Holm-adjusted $p_{\text{Holm}}$, and 95% 7-day non-circular block-bootstrap CIs are reported. **Non-rejection ($p_{\text{Holm}} > 0.05$) is NEVER interpreted as statistical equivalence.**

| ID | Linked Primary Hypothesis | Grid | Candidate vs. Reference | Expected Direction of Interest | Primary Metric | Eval Window | Test Method | Confirmatory Decision Criterion |
| :---: | :--- | :---: | :--- | :--- | :--- | :---: | :--- | :--- |
| **P1** | **H1a** (Neural vs. Linear on Stationary Grid) | `ISNE` | `LSTM_FullRefit_3SeedEns (none)` vs. `Ridge_Compact (none)` | Two-sided test of whether `LSTM` differs from `Ridge` (`delta = Cand - Ref`) | Overall Daily MAE (MW) | `W1` (`363d`) | Two-sided HLN-DM | Reject $H_0: \Delta = 0$ iff $p_{\text{Holm}} \le 0.05$ (interpret sign via $\Delta$ & 95% CI; non-rejection $\neq$ equivalence) |
| **P2** | **H4** (Operational Similar-Day on Stationary Grid) | `ISNE` | `SimilarDay_Expanding_K5 (none)` vs. `Ridge_Compact (none)` | Lower MAE for `SimilarDay` ($\Delta < 0$), tested two-sided | Overall Daily MAE (MW) | `W1` (`363d`) | Two-sided HLN-DM | Reject $H_0$ & support H4 iff $p_{\text{Holm}} \le 0.05$ and $\Delta < 0$ |
| **P3** | **H1b** (Differenced State-Space vs. Static Linear Under Drift) | `ERCO` | `SARIMAX_DynamicReg (none)` vs. `Ridge_Compact (none)` | Lower MAE for `SARIMAX` ($\Delta < 0$), tested two-sided | Overall Daily MAE (MW) | `W1` (`363d`) | Two-sided HLN-DM | Reject $H_0$ & support H1b iff $p_{\text{Holm}} \le 0.05$ and $\Delta < 0$ |
| **P4** | **H1c** (Neural vs. Linear on Drifting Grid) | `ERCO` | `LSTM_FullRefit_3SeedEns (none)` vs. `Ridge_Compact (none)` | Two-sided test of whether `LSTM` differs from `Ridge` | Overall Daily MAE (MW) | `W1` (`363d`) | Two-sided HLN-DM | Reject $H_0$ iff $p_{\text{Holm}} \le 0.05$ (interpret sign via $\Delta$ & 95% CI; non-rejection $\neq$ equivalence) |
| **P5** | **H2a** (`28d` Median Correction MAE Gain Under Drift) | `ERCO` | `Ridge_Compact (median_28d)` vs. `Ridge_Compact (none)` | Lower MAE after `median_28d` ($\Delta < 0$), tested two-sided | Overall Daily MAE (MW) | `W3` (`334d`) | Two-sided HLN-DM | Reject $H_0$ & support H2a iff $p_{\text{Holm}} \le 0.05$ and $\Delta < 0$ |
| **P6** | **H2b** (`28d` Median Peak Shortfall Reduction Under Drift) | `ERCO` | `Ridge_Compact (median_28d)` vs. `Ridge_Compact (none)` | Lower Peak-20% under-forecast ($\Delta < 0$), tested two-sided | Top-20% Peak Under-Forecast (MW) | `W3` (`334d`) | Two-sided 7d Block Ratio Boot | Reject $H_0$ & support H2b iff $p_{\text{Holm}} \le 0.05$ and $\Delta < 0$ |
| **P7** | **H3** (`S2` Temp-Weighted vs. Plain `median_28d` Under Drift) | `ERCO` | `Ridge_Compact (S2, tau=4C)` vs. `Ridge_Compact (median_28d)` | Lower MAE for `S2` ($\Delta < 0$), tested two-sided | Overall Daily MAE (MW) | `W3` (`334d`) | Two-sided HLN-DM | Reject $H_0$ & support H3 iff $p_{\text{Holm}} \le 0.05$ and $\Delta < 0$ |
| **P8** | **H2c** (`28d` Median Correction Effect on Stationary Grid) | `ISNE` | `Ridge_Compact (median_28d)` vs. `Ridge_Compact (none)` | Two-sided test of whether `median_28d` shifts `ISNE` MAE | Overall Daily MAE (MW) | `W3` (`334d`) | Two-sided HLN-DM | Reject $H_0$ iff $p_{\text{Holm}} \le 0.05$ (non-rejection indicates no detected difference, NOT equivalence) |

- **Explicitly Designated Secondary / Exploratory Comparisons (Unadjusted $p$-values + 95% CIs; Labeled Exploratory Without FWER Confirmatory Claims)**:
  - All `HistGB_Compact` comparisons across both grids;
  - `LSTM_FullRefit` error-correction gains (`none` vs. `median_28d` vs. `S2`) and `SARIMAX` / `SimilarDay` `S2` comparisons;
  - `ERCO` `SimilarDay` performance and `SimilarDay` matching-distance (`mean_dist_c`) reliability strata / pre-2025 frozen p95 (`3.512°C`) alert validation;
  - `S2` vs. `median_28d` on Top-20%, Top-5%, Top-1%, Extreme Weather, and Sudden Outage/Disaster regimes (explicitly checking whether `S2` increases extreme-peak under-forecasting);
  - `mean_28d` vs. `median_28d` outlier robustness; `Ridge_Differenced` under-/over-forecast trade-off; cross-family combinations (`EqualComb`, `Ridge+SARIMAX`);
  - `W2` 29-day switch-transition warmup & un-refitted $M_{2022\text{--}23} + \text{continuous 28d}$ continuity diagnostic;
  - `W4` Event Regime $\times$ Ex-Post Load Tail cross-evaluation matrix; small (`180d`) vs. large (`3y`) training sensitivity; daily 7-day no-future-weather (`NONE` / `HIST_ERA5_5D`) check; 2020 COVID shift diagnostic; standalone Feb 2021 Uri case; Split Conformal empirical coverage stress test (matched `2024-03..12` calibration residuals, distinguished from exchangeability statistical guarantees); and stylized asymmetric Newsvendor cost sensitivity ($r \in \{1.0, 1.5, 2.0, 3.0\}$).

---

## 7. Station 3.5 Pre-2025 Bridge: Reality, Demand-Side Mechanisms, Operational Baselines & Failure Boundaries

> **Status & Scope**: Completed strictly on `<= 2024` development data (`2025` forecast errors remain **100% sealed**). All code/report/test rules are unified: (1) [`apply_causal_error_correction`](../src/evaluation/hourly_diagnostics.py) implements `0 / 1..27 / 28` cold-start transitions for `median_28d_complete`, `mean_28d_complete`, and `S2` (`temp_weighted_28d_complete`, locked $\tau = 4.0^\circ\text{C}$), verified across `0, 1, 27, 28` and partial/48h outages; (2) [`FoldFeaturePipeline._resolve_gfs_d1_mask_strict`](../src/features/pipeline.py) enforces timestamp-exact `previous_day1` (`<= 19h`) / `previous_day2` (`<= 43h`) availability and raises a hard `ValueError` on multi-day (`h >= 2d`) daily GFS requests.
>
> **Target Definition**: `EIA-930 Demand (MW)` is defined strictly as **Balancing Authority reported actual grid load**. Conceptual illustrations linking grid load to underlying consumer demand minus BTM PV, demand-response curtailment, and outages serve strictly as explanatory framing rather than directly measured accounting identities.

### 7.1 Training-Window Recency $\times$ Regularization Scaling & Ongoing Correction Interaction
Evaluating on unified `MarDec_304d` (`2024-03-01..2024-12-31`, `7,296` hours; full tables in `results/station35/exp35a_training_recency_interaction.csv`, `results/station35/exp35g_recency_regularization_controls.csv`, and `results/station35/exp35g_recency_regularization_sig.csv` — full research archive only — with GFS and Pure ERA5 regimes strictly separated):

| `ERCO` Regularization Control (`GFS_Forecast_TierC`) | $\alpha_{2023}$ / $\alpha_{2y}$ | `2y - 2023_only` (`none`, $p$) | `2y - 2023_only` (`median_28d`, $p$) | `2y - 2023_only` (`S2`, $p$) | Interaction `(2y_28d-2y_none) - (1y_28d-1y_none)` ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LockedAlpha` (fixed $\alpha=5.337$) | `5.337 / 5.337` | `+163.07 MW` (`0.0044`) | **`-92.99 MW` (`0.0128`)** | `-132.13 MW` (`0.0001`) | **`-256.06 MW` (`<0.0001`)** |
| **`ProportionalAlpha`** (const $\alpha/N$) | `2.657 / 5.337` | `+142.58 MW` (`0.0018`) | **`-17.93 MW` (`0.5790`)** | `-60.33 MW` (`0.0444`) | **`-160.51 MW` (`0.0001`)** |
| `FixedSmallAlpha_0.5` | `0.500 / 0.500` | `+286.76 MW` (`<0.0001`) | `-8.78 MW` (`0.7539`) | `-41.29 MW` (`0.1252`) | **`-295.54 MW` (`<0.0001`)** |
| `FixedSmallAlpha_0.1` | `0.100 / 0.100` | `+207.06 MW` (`0.0001`) | `-2.85 MW` (`0.9153`) | `-33.59 MW` (`0.1821`) | **`-209.91 MW` (`<0.0001`)** |
| `CommonVal_OctDec2023` (shared val dates) | `0.010 / 5.337` | `-320.27 MW` (`<0.0001`) | `+62.88 MW` (`0.2388`) | `+22.27 MW` (`0.6660`) | `+383.15 MW` (`<0.0001`) |

- **Verified Finding & Descriptive Boundary**: Under fixed $\alpha=5.337$, the `2023_only` (`2,200.1 -> 2,036.9 MW`) vs. `2022–2023` (`2,363.2 -> 1,943.9 MW`) reversal (`-92.99 MW`, $p=0.0128$) is reproduced exactly. Once per-observation regularization $\alpha/N$ is equalized (`ProportionalAlpha`, $\alpha_{2023}=2.657$), the `2y` advantage under plain `median_28d` **shrinks from `-92.99 MW` to `-17.93 MW` ($p = 0.5790$)** (and to `-8.78` / `-2.85 MW`, $p > 0.75$, at fixed small $\alpha = 0.5 / 0.1$), while the **interaction between training length and 28d correction gain remains large and statistically significant across all matched/small-$\alpha$ regimes (`-160.5` to `-295.5 MW`, $p \le 0.0001$)**. Furthermore, across **all five** `ERCO` regularization controls, plain `median_28d` consistently narrowed the absolute MAE gap `|MAE_2y - MAE_1y|` (`163.1 -> 93.0`, `142.6 -> 17.9`, `286.8 -> 8.8`, `207.1 -> 2.9`, `320.3 -> 62.9 MW`)—retained strictly as a **development-period descriptive finding**, without claiming a universally optimal training length or general law.

### 7.2 Simplified Causal Similar-Day Forecaster (`CausalSimilarDayForecaster`): Performance, `ISNE 2024-06-19` Audit & Candidate Distance Indicator
Simplified automated replication of ISO-NE's public SOP (`0.70*RMSE_24h + 0.15*|dMax| + 0.15*|dMin| + 0.02*doy_diff`, $K=5$, strictly causal `<= D-2` GFS temperature only, avoiding 100%-missing 2022–2023 GFS RH/rad; `results/station35/exp35b_similarday_comparison.csv`, `results/station35/exp35h_similarday_holidays_isne_2024.csv`, `results/station35/exp35h_similarday_distance_isne_2024.csv` — full research archive only):
- **Cross-Grid Contrast (`MarDec_304d`, Full Sample Retained)**: On stationary `ISNE`, `SimilarDay_Expanding_K5` achieves **`614.20 MW`** (`none`) / **`613.61 MW`** (`28d`), outperforming `Ridge(none)` (`-87.85 MW`, $p=0.0009$), `Ridge(28d)` (`-63.12 MW`, $p=0.0139$), `LSTM_3SeedEns(28d)` (`-74.83 MW`, $p=0.0071$), and `SARIMAX(none)` (`-143.34 MW`, $p<0.0001$). On drifting `ERCO`, `SimilarDay_Expanding_K5` incurs large level-drift errors (`3,264.70 MW`, Bias `-2,739.6 MW`) and after `28d` correction (`2,212.23 MW`) still trails `Ridge(28d)` (`+268.31 MW`, $p=0.0370$).
- **Specific Audit of `ISNE 2024-06-19` (Juneteenth + Heatwave Overlap — Not Universal Holiday Failure)**:
  - On `2024-06-19`, target GFS daily max temperature reached **`33.56°C`**, whereas the five matched historical holiday analogs reached at most **`29.94°C`**, producing **`mean_dist_c = 7.426°C` (rank `#1` farthest out of all `304` days)** and a single-day MAE of **`5,278.8 MW`** (vs. `Ridge 1,455.8 MW`).
  - Across all 8 Federal Holidays (full sample retained), `SimilarDay` averages `1,413.6 MW` vs. `Ridge 961.9 MW`. Excluding only `2024-06-19` (`7` remaining Federal Holidays), `SimilarDay` averages **`861.4 MW`**, slightly lower than `Ridge` (`891.4 MW`). Thus the elevated 8-holiday average was driven predominantly by one extreme out-of-support heatwave-holiday overlap rather than universal holiday failure.
- **Candidate Ex-Ante Risk Indicator (`mean_dist_c`) — Single-Day Sensitivity & Pre-2025 Frozen Threshold**:
  - In `ISNE`'s farthest `Top-5%` (`16` days, `mean_dist_c > 3.512°C`, full sample MAE `970.6` vs. `Ridge 721.9 MW`), **`2024-06-19` alone accounts for `96.05%` (`3,822.9 / 3,980.0 MW`) of the cumulative net `SimilarDay - Ridge` MAE gap**. In a sensitivity check excluding `2024-06-19` alone (while retaining Full Sample in all main tables), Pearson $r$ between `mean_dist_c` and daily MAE drops from **`0.371` to `0.145`**, and the remaining `15` farthest days show `SimilarDay MAE = 683.4 MW` vs. `Ridge 673.0 MW`.
  - Accordingly, `mean_dist_c` is framed strictly as a **candidate ex-ante risk indicator** (rather than a proven monotonic predictor across all days), with its 2025 exploratory alert threshold frozen strictly from `<= 2024` data (`ISNE` 2024 p95 = **`3.512°C`**). On drifting `ERCO`, `mean_dist_c` does not positively track MAE (`r = -0.051`), because level drift dominates even close temperature matches (`Q1` `MAE = 3,543.2 MW`).

### 7.3 Multi-Label `2022–2025` Event Stratification & Extreme-Load Overlap Caveats
Using [`configs/official_events_2022_2025.yaml`](../configs/official_events_2022_2025.yaml) (Full Sample always retained alongside stratified regimes; `results/station35/exp35c_stratified_regime_eval.csv`, full research archive only):
- **`ISNE` (`Ridge_Compact`, `none -> 28d`)**: Full Sample (`304d`): `702.1 -> 676.7 MW`; Routine Only (`264d`): `670.5 -> 639.1 MW`; Predictable Special (`22d`): `898.8 -> 960.1 MW`; Extreme Weather/DR (`21d`): `973.5 -> 960.7 MW`; Overlap Predictable $\cap$ Extreme (`3d`): `1,264.6 -> 1,430.5 MW`.
- **`ERCO` (`Ridge_Compact`, `none -> 28d`)**: Full Sample (`304d`): `2,363.2 -> 1,943.9 MW`; Routine Only (`278d`): `2,366.2 -> 1,896.8 MW`; Predictable Special (`21d`): `2,077.4 -> 1,981.7 MW`; Extreme Weather/DR (**only `3` days**, `72` hours): `1,919.6 -> 1,622.9 MW`; Sudden Outage Shocks (**only `1` event / `2` days**, Hurricane Beryl `07-08..09`): `5,615.6 -> 8,577.0 MW` (`+52.7%` error amplification).
- **Extreme-Load vs. Event-Label Overlap**: In `ERCO 2024 MarDec_304d`, **`57` of the `73` ex-post Top-1% actual load hours (`>= 81,401.2 MW`, `78.1%`) fall inside `Routine_Operations_Only`** (and `16` inside `Extreme_Weather_or_DR`). Moreover, while `S2` reduced `ERCO Ridge` overall MAE (`-109.0 MW`) and Peak-20%/Peak-5% under-forecasting, Peak-1% under-forecasting edged upward (`847.8 -> 935.7 MW`). Station 4 therefore pre-specifies the `W4` Event Regime $\times$ Ex-Post Load Tail (`Top-20% / Top-5% / Top-1%`) cross-evaluation matrix.

### 7.4 Three Real-World Mechanism Cases
1. **`ISNE 2024-04-08` Total Solar Eclipse** (`results/station35/exp35d_case1_isne_eclipse_20240408.csv`, full research archive only): `14:00 -> 15:00` actual `EIA-930 Demand` rose **`+2,563 MW`** (`9,039 -> 11,602 MW`; next clear day `04-09`: `8,728 -> 9,015 MW`). Neither archived `GFS` (`625.9 W/m²`) nor `ERA5` (`609.4 W/m²`) simulated eclipse radiative obscuration (`04-09 ERA5`: `657.7 W/m²`), so all five open-data models (`10,430–11,060 MW`) missed the ramp while ISO-NE's official BA forecast jumped `+2,650 MW` (`9,350 -> 12,000 MW`).
2. **Demand Response / Conservation Appeals**:
   - **`ERCO 2024-01-16` Winter Storm Heather** (inside Open-Meteo's `2023-12-30..2024-01-20` GFS archive gap; `results/station35/exp35d_case2a_erco_heather_20240114_17.csv`, full research archive only): At `07:00` CST (`ERA5 -8.45°C`), actual `EIA-930 Demand` was `78,155 MW` vs. official `EIA-930 BA Forecast` `87,055 MW` (`+8,900 MW` gap), while ERCOT's `FWEST` zone dropped counter-cyclically from `5,929 MW` (`02:00`) to `5,233 MW` (`08:00`, `-696 MW`). ERCOT's published `~7,000 MW` curtailment estimate is cited strictly as external mechanism evidence; official forecast error is not equated with causal price-response magnitude.
   - **`ERCO 2023-09-06` EEA Level 2** (*inside `sub_tune`, development diagnostic only, NOT independent validation*; `results/station35/exp35d_case2b_erco_eea2_20230906_subtune_diag.csv`, full research archive only): `sub_train` `Ridge` under-forecasted `17:00` peak (`82,692 MW`) by `-4,326 MW`.
3. **`ERCO 2024-07-08..09` Hurricane Beryl** (`results/station35/exp35d_case3_erco_beryl_daily.csv`, full research archive only): `COAST` daily mean load dropped **`-6,882.2 MW` (`-42.64%`)** on `07-08` (`16,140 -> 9,258 MW`), while `NCENT` fell `-11.73%` and `SCENT` `-1.29%`. Applying positive 28-day offsets onto the outage amplified `Ridge` MAE from `7,182.0` to `10,158.6 MW` (`07-08`) and `4,049.3` to `6,995.4 MW` (`07-09`).

### 7.5 Post-Beryl History-Pool Isolation (Ex-Post Sensitivity), `28d` Mean vs. Median & `S2` Verification
- **Ex-Post Sensitivity: Isolating `2024-07-08..09` from Subsequent Correction History Pool (Evaluation Sample Unchanged; `results/station35/exp35i_beryl_history_isolation_expost.csv` & `results/station35/exp35i_beryl_history_isolation_sig.csv`, full research archive only)**:

| `ERCO` Model (`PostBeryl_28d: Jul 10 – Aug 06`, Unchanged 28d Eval) | Rule | Overall MAE (MW) | Bias (MW) | Overall Over-Mean (MW) | Peak-20% Under (MW) | Peak-20% Over (MW) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Ridge_Compact` | `mean_28d_complete` | 2,157.3 | -519.0 | 819.2 | 2,272.4 | 351.2 |
| `Ridge_Compact` | `median_28d_complete` | 2,187.0 | +8.0 | 1,097.5 | 1,797.4 | 490.2 |
| `Ridge_Compact` | `mean_28d_expost_excl_beryl_hist` *(ex-post)* | 2,084.3 | +65.1 | 1,074.7 | 1,718.0 | 518.3 |
| `Ridge_Compact` | `median_28d_expost_excl_beryl_hist` *(ex-post)* | 2,124.4 | +348.1 | 1,236.3 | 1,356.4 | 676.4 |
| `SARIMAX_DynamicReg` | `mean` / `median` / `mean_excl` / `med_excl` | 1,984 / 1,985 / 1,904 / 1,946 | -586 / -163 / -48 / +115 | 699 / 911 / 928 / 1,030 | 2,009 / 1,567 / 1,524 / 1,297 | 435 / 623 / 639 / 757 |
| `LSTM_723d_3SeedEns` | `mean` / `median` / `mean_excl` / `med_excl` | 1,914 / 2,009 / 1,913 / 2,027 | +38 / +652 / +582 / +947 | 976 / 1,330 / 1,248 / 1,487 | 1,440 / 976 / 1,025 / 741 | 435 / 693 / 652 / 902 |

  - *Careful Statistical Interpretation (Strictly Ex-Post Sensitivity)*: Comparing `mean_28d_excl_beryl` against `median_28d_ordinary` (`-102.69 MW`, $p = 0.0086$ on `Ridge`) **simultaneously changes both history-pool isolation and the estimator (mean vs. median)** and therefore cannot be attributed to history isolation alone. Holding the **same estimator** fixed and isolating `07-08..09` alone yields **statistically non-significant** overall MAE changes on `PostBeryl_28d` (`Ridge`: `mean_excl vs mean` = `-73.00 MW`, $p = 0.5430$; `median_excl vs median` = `-62.61 MW`, $p = 0.4710$; across full `MarDec_304d`: `-7.15` / `-5.82 MW`, $p > 0.48$). The clear, consistent effect of isolating Beryl's outage days is a **peak under-forecast vs. over-forecast trade-off**: on `PostBeryl_28d` `Ridge`, `mean_excl` reduces Peak-20% under-forecasting by `-554.38 MW` ($p = 0.0005$) while increasing Peak-20% over-forecasting by `+167.01 MW` ($p = 0.013$); `median_excl` reduces Peak-20% under-forecasting by `-441.07 MW` ($p = 0.014$) while raising Peak-20% over-forecasting by `+186.22 MW` ($p = 0.007$, `Bias +348.1 MW`).
- **Productionized `S2` (`temp_weighted_28d_complete`, locked $\tau = 4.0^\circ\text{C}$, zero further 2024 tuning; `results/station35/exp35j_s2_temp_weighted_all_models.csv`, full research archive only)**: On `ERCO MarDec_304d`, `S2` reduces overall MAE relative to `median_28d` across `Ridge` (`-109.00 MW`, `1,943.9 -> 1,834.9 MW`, $p = 0.0001$), `SARIMAX` (`-87.30 MW`, $p = 0.0007$), and `LSTM_3SeedEns` (`-105.36 MW`, `1,921.5 -> 1,816.1 MW`, $p = 0.0005$), while showing slight Top-1% under-forecasting increases (`Ridge` `847.8 -> 935.7 MW`; `LSTM` `990.8 -> 1,087.9 MW`) and continuing to amplify Beryl outage errors (`Ridge` `8,547.1 MW`). Exploratory `S1b_tempdrop4_mute` reduced `07-08` Beryl amplification (`10,158.6 -> 7,182.0 MW`, 304d MAE `-39.85 MW`, $p=0.246$), while `S3_holiday_mute_pos` was ineffective.

### 7.6 Per-Station Spatial Weather Audit & Official ERCOT 2024 Weather-Zone Load Profile
From unaggregated per-station weather (`data/raw/station35_per_station_weather_2022_2024.csv`, full research archive only) and ERCOT's 2024 8-zone load archive (`results/station35/exp35f_ercot_2024_zone_profile.csv`, full research archive only):
- `NCENT` (Dallas `28.05%`) + `COAST` (Houston `26.67%`) account for **`54.72%`** of ERCOT 2024 mean load, leaving **`45.28%`** (`SCENT 16.13%`, `FWEST 12.52%`, `SOUTH 7.95%`, `EAST 3.30%`, `NORTH 2.82%`, `WEST 2.57%`) without dedicated local weather stations; `FWEST` shows a notably flat mean daily load factor of **`0.956`** (vs. `0.825–0.869` elsewhere). **Boundary caveat**: a `45.28%` load share outside Dallas/Houston measures spatial hub coverage only and **cannot be equated to `45.28%` of weather forecast error**, because neighboring Texas zones share correlated synoptic weather systems.
- Mean daily `|T_Dallas - T_Houston|` is `2.64°C` (`p90 = 4.70°C`, `max = 10.20°C`; `ISNE` Boston–Hartford mean `1.67°C`, `max = 5.71°C`). Disaggregating our two existing hubs into separate `(T_1 - T_2, T_1^2 - T_2^2)` features yields statistically non-significant post-correction changes (`ERCO -15.83 MW`, $p = 0.3701$; `ISNE -1.02 MW`, $p = 0.7110$), and inter-station temperature spread does not positively correlate with blended-model MAE (`ERCO r = -0.178 / -0.065`).


