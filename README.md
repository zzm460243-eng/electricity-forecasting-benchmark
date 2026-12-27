# Rolling Error Correction in Day-Ahead Electricity Load Forecasting

*Evidence from Texas and New England*

**Zhaoming.Zhang**<br>
Undergraduate Student in Intelligent Supply Chain with Contemporary Entrepreneurialism<br>
Xi'an Jiaotong-Liverpool University (XJTLU) · Independent empirical research project

## Abstract

Can recent forecast errors improve tomorrow’s hourly load forecast without retraining the model? I tested two rolling corrections on public data from two U.S. electricity grids, using 2025 as a held-out evaluation year. After 28 complete days of observations, I adjusted each hourly forecast by the median error for that hour. This reduced the average daily mean absolute error (MAE) of ridge regression by **18.47% in Texas**. In New England, the estimated reduction was small and statistically inconclusive. Giving greater weight to days with similar temperature forecasts increased the Texas reduction to 23.17%, yet errors still rose on 110 of 332 days. In a separate New England simulation, a modest improvement in hourly accuracy coincided with higher costs when underforecasting was more expensive. The direction and timing of errors mattered for the resulting decision.

*Keywords* — electricity demand, day-ahead forecasting, bias correction, forecast evaluation, asymmetric loss

[Data](#2-data-and-study-design) · [Methods](#3-methods) · [Results](#4-results) · [Decision analysis](#5-decision-analysis) · [Reproducibility](#reproducibility)

![Hourly electricity demand in 2025. Texas sustained high afternoon demand across the summer, while New England saw a shorter peak in late June.](docs/load-atlas.png)

*Hourly demand in 2025.* Each column represents one local day. Darker shades indicate higher demand within each grid. The two color scales differ. Blank cells denote missing readings or excluded dates. Source — EIA-930 data for [Texas](results/station4/final_2025/hourly_predictions/erco__ridge_compact__none.csv) and [New England](results/station4/final_2025/hourly_predictions/isne__ridge_compact__none.csv).

## 1. Introduction

While reviewing the literature on ARIMA and LSTM models, I wanted to see how the methods I had studied would perform on real data. Electricity demand gave me a way to check each prediction. I could reconstruct what a forecaster would have known the previous morning, issue a forecast for each hour of the next day, and compare it with the load the grid subsequently recorded.

That exercise raised a practical question. If a model repeatedly underestimates demand at 6 p.m., how much of that error should I carry into tomorrow’s forecast? Research on adaptive load forecasting has examined how models respond to abrupt changes in consumption (Obst et al., 2021). I focused on a simpler intervention that leaves the fitted model in place and adjusts its output using recent errors.

I compared forecasting models under a common information cutoff, measured how much rolling correction narrowed their accuracy gaps, and examined when a lower average error still left a planner exposed to shortages.

## 2. Data and study design

I combined hourly demand from the U.S. Energy Information Administration’s Form EIA-930 with archived NOAA Global Forecast System (GFS) temperature forecasts and lagged ECMWF ERA5 weather data. I studied the ERCOT grid in Texas and the ISO New England grid, identified in the source data as ERCO and ISNE. The public load records span 2019–2025. The final supervised training schedule covered 1,066 eligible forecast dates in 2022–2024.

For each target day $D$, I simulated a forecast for all 24 hours of $D$, issued at 10 a.m. local time the previous day ($D-1$). With a two-hour reporting delay, the latest usable load interval ended at 8 a.m. I allowed five hours for GFS delivery and applied a five-day lag to ERA5 timestamps. The [technical notes](docs/TECHNICAL_NOTES.md) explain the weather intervals and regional features.

**Table 1. Evaluation windows in 2025.** Counts refer to days with at least one valid load observation.

| Window | Local dates | Purpose | Texas | New England |
|:---|:---|:---|---:|---:|
| W1 | Jan 1 – Dec 31 | Full year | 361 | 363 |
| W2 | Jan 1 – Jan 29 | Building the error history | 29 | 29 |
| W3 | Jan 30 – Dec 31 | Full 28-day history | 332 | 334 |

Together, W2 and W3 cover the full evaluation year. I excluded both daylight-saving transition dates and left missing targets unfilled. Texas had two further days without observed load. New England had two days with 23 valid hours. Analyses requiring a complete 24-hour profile therefore use 332 W3 days in each region.

I fixed the model specifications, tuning parameters and eight primary comparisons (P1–P8) internally before evaluating 2025 forecast errors. There was no external preregistration. I label analyses developed after seeing those errors as exploratory.

## 3. Methods

### 3.1 Baseline forecasts

I fitted a separate ridge regression for each local hour $h$. Let $x_{d,h}$ denote the transformed features available at the forecast cutoff, $z_{d,h}$ the standardized load, and $\mathcal T_h$ the training dates with a valid target for that hour. I estimated an intercept and coefficients by minimizing

```math
(\hat b_h,\hat\beta_h)=\arg\min_{b,\beta} \left[\sum_{d\in\mathcal T_h}(z_{d,h}-b-x_{d,h}^{\top}\beta)^2 +\alpha\Vert\beta\Vert_2^2\right]\qquad (1)
```

The penalty limits the size of the fitted coefficients. The features combine recent load, weather and calendar information. I estimated all scaling parameters on training data and converted predictions back to megawatts (MW). The Texas specification used 34 features and $\alpha=5.337$. New England used 38 features and $\alpha=0.01$.

I also evaluated dynamic regression with autoregressive errors (SARIMAX), gradient-boosted trees, a three-seed LSTM ensemble and a five-neighbor similar-day forecast. These models use different features and representations of recent demand. The comparisons measure the performance of those particular specifications.

### 3.2 Learning from past errors

Let $y_{d,h}$ be observed load and $\hat y_{d,h}^{(0)}$ the original forecast. I define the residual as actual minus forecast, so a positive residual means the model predicted too little demand. I add the estimated correction $c_{D,h}$ to the original forecast.

```math
e_{d,h}=y_{d,h}-\hat y_{d,h}^{(0)}, \qquad \hat y_{D,h}^{(c)}=\hat y_{D,h}^{(0)}+c_{D,h}\qquad (2)
```

For each model and grid, I used the most recent 28 complete days available by the cutoff, denoted by $\mathcal H_D$. The latest eligible date was $D-2$. I skipped incomplete days and looked further back. I reset the history on January 1, 2025. With no eligible day I used zero correction, then used all available days until the history reached 28. I always computed residuals from the original forecasts, so earlier corrections never fed back into the history.

**Ordinary median.** For each hour I used the median residual at that same hour on previous days.

```math
c^{(M)}_{D,h}=\mathrm{median}_{d\in\mathcal H_D}\left(e_{d,h}\right)\qquad (3)
```

For example, if the median residual at 6 p.m. were +300 MW, I would raise tomorrow’s 6 p.m. forecast by 300 MW. Each of the other hours receives its own adjustment.

**Temperature-weighted median (S2).** I used the mean of each day’s 24 hourly GFS temperature forecasts, denoted by $\bar T_d$. A historical day with a temperature forecast close to tomorrow’s receives more weight. The temperature scale was fixed at $\tau=4^{\circ}\mathrm{C}$.

```math
w_{D,d}=\exp\left(-\frac{\vert\bar T_D-\bar T_d\vert}{\tau}\right), \qquad c^{(S2)}_{D,h}=\mathrm{wmed}_{d\in\mathcal H_D}(e_{d,h},w_{D,d})\qquad (4)
```

I sorted the residuals for each hour and selected the first value whose cumulative weight reached half the total. This rule requires a complete set of hourly temperature forecasts for each historical day. The [implementation](src/evaluation/hourly_diagnostics.py) computes both adjustments without refitting. In the exported files, the signed error column records forecast minus actual, the reverse of equation (2).

### 3.3 Accuracy, shortfall and statistical inference

For method $m$, I computed the mean absolute error (MAE) over the valid hours $H_d$ of each day. I then averaged paired differences over the same set of valid days $\mathcal D$, giving each day equal weight.

```math
L_d^{(m)}=\frac{1}{\vert H_d\vert}\sum_{h\in H_d}\vert y_{d,h}-\hat y^{(m)}_{d,h}\vert, \qquad \Delta_{A,B}=\frac{1}{\vert\mathcal D\vert}\sum_{d\in\mathcal D}(L_d^{(A)}-L_d^{(B)})\qquad (5)
```

A negative difference favors method A. For the peak-load test P6, I used the set $P$ of Texas W3 hours at or above the 80th percentile of observed load. The shortfall is zero whenever the forecast meets or exceeds actual load.

```math
U^{(m)}=\frac{1}{\vert P\vert}\sum_{(d,h)\in P} \max\left(y_{d,h}-\hat y^{(m)}_{d,h},0\right)\qquad (6)
```

I used observed load to identify peak hours only after forecasting. The threshold of 65,390.2 MW selected 1,594 hours across 159 days.

For the seven daily comparisons, I used two-sided [Diebold–Mariano tests](src/evaluation/statistical_tests.py) (Diebold & Mariano, 1995) with a small-sample correction (Harvey et al., 1997). I allowed for serial dependence up to six days in the variance estimate. For P6, I resampled seven-day blocks and divided the total difference in shortfall by the number of peak hours in each resample. I calculated 95% confidence intervals from seven-day block resampling and applied Holm’s adjustment to the eight unrounded *p*-values to control the family-wise error rate at 5% (Holm, 1979).

## 4. Results

### 4.1 Forecast accuracy across the two grids

The ordinary median correction reduced the mean daily MAE of ridge regression (Ridge) in Texas from 2,483.69 to 2,025.06 MW in W3. In New England the estimated reduction was 11.58 MW, with a confidence interval that included zero. These separate tests leave the size of any regional difference uncertain.

![Two daily load profiles in each grid. Temperature weighting increased the Texas error on January 30 and reduced it on April 1.](results/station4/figures/hero_rolling_correction_examples.png)

*Illustrative profiles.* I selected January 30, the first day with a full history, and April 1, the start of the second quarter, after inspecting the 2025 results. The columns compare S2 with uncorrected Ridge. In New England that exploratory W3 difference was −7.87 MW (95% CI −40.24 to +21.81). P8 tests the ordinary median. [Vector PDF](results/station4/figures/hero_rolling_correction_examples.pdf)

**Table 2. Prespecified comparisons on the 2025 holdout.** Each row reports the first method minus the second. The outcome is mean daily MAE except for P6, which measures mean peak-hour shortfall. Median and S2 refer to corrections applied to Ridge.

| Test | Grid · window | Comparison | Δ (MW) | 95% CI (MW) | Holm *p* |
|:---|:---|:---|---:|---:|---:|
| P1 | New England · W1 | LSTM vs. Ridge | +8.27 | [−19.69, +38.22] | 1.0000 |
| P2 | New England · W1 | Similar day vs. Ridge | −22.88 | [−73.48, +23.11] | 1.0000 |
| P3 | Texas · W1 | SARIMAX vs. Ridge | −697.34 | [−941.35, −479.40] | 3.40 × 10⁻⁸ |
| P4 | Texas · W1 | LSTM vs. Ridge | +348.53 | [+70.74, +614.31] | 0.0452 |
| P5 | Texas · W3 | Median vs. Ridge | −458.63 | [−671.75, −278.92] | 7.79 × 10⁻⁵ |
| P6 | Texas · W3 | Median vs. Ridge, peak | −1,743.64 | [−2,116.26, −1,412.75] | 0.0030 |
| P7 | Texas · W3 | S2 vs. median | −116.84 | [−176.22, −40.74] | 0.0068 |
| P8 | New England · W3 | Median vs. Ridge | −11.58 | [−38.84, +11.86] | 1.0000 |

*Note.* P3–P7 met the prespecified significance criterion. P4 was sensitive to the lag choice. Increasing the lag from six to seven days raised its adjusted *p* from 0.0452 to 0.0583. P1, P2 and P8 leave statistical equivalence unresolved. [Full results](results/station4/final_2025/station4_primary_p1_p8_holm.csv) · [Lag sensitivity](results/station4/post_unlock_decision_value/exp_post_p1_p8_hac_sensitivity.csv)

In Texas, S2 reduced mean daily MAE by a further 5.77% relative to the ordinary median (P7). Against uncorrected Ridge, the reductions were 18.47% for the median and 23.17% for S2 in W3. Including January’s initial learning period, the full-year reductions were 16.59% and 21.99%.

![Full-year and stable-window comparisons, individual model errors in Texas and matched corrections for Ridge and SARIMAX.](results/station4/figures/fig1_complexity_correction_and_early_year.png)

**Figure 1. Model performance and the effect of rolling correction.** Panel A shows the seven daily MAE tests. Panel B compares hourly MAE in Texas. Panel C applies the same correction rule to both models. Intervals show 95% confidence limits.

### 4.2 How much of the model gap remained?

In an exploratory comparison, I applied S2 separately to Ridge and SARIMAX. In Texas W3, Ridge’s MAE fell by 575.47 MW and SARIMAX’s fell by 4.47 MW. Their signed mean gap narrowed from 611.46 to 40.46 MW (95% CI −70.00 to +184.86 for the remaining gap).

The small average gap conceals substantial daily differences. Ridge performed better on 184 days and SARIMAX on 148. The mean **absolute** daily gap was 545.41 MW. During the first 29 days of the year, the signed mean gap was 1,065.79 MW in favor of SARIMAX. [Matched comparisons](results/station4/post_unlock_decision_value/exp_post_matched_ridge_sarimax_gaps.csv)

The balancing authorities’ own day-ahead forecasts provide an external benchmark. On the same valid W3 hours, their hourly MAE was 1,331.34 MW in Texas and 307.60 MW in New England. Ridge with S2 recorded 1,901.95 and 736.66 MW, respectively. Operators may have different weather inputs, station coverage and issue times. [Common-hour comparison](results/station4/post_unlock_decision_value/exp_post_w3_common_eia930_alignment.csv)

### 4.3 What improved, and when did correction fail?

I separated the S2 adjustment on complete days into a daily level shift $\ell_d$ and an hourly deviation $s_{d,h}$ around that level.

```math
\ell_d=\frac{1}{24}\sum_{h=0}^{23} c^{(S2)}_{d,h}, \qquad s_{d,h}=c^{(S2)}_{d,h}-\ell_d\qquad (7)
```

In Texas, applying the daily shift alone retained 90.82% of the full S2 improvement in MAE (95% CI 85.74% to 95.43%). Yet S2 increased the error in predicting changes between adjacent hours by 29.92 MW in Texas and 20.63 MW in New England relative to uncorrected Ridge. Each comparison used 332 complete days. Correcting the general level of demand left a separate problem of predicting how quickly demand changed.

![Texas results by forecast temperature, sensitivity to omitting individual months and shortfall at high observed loads.](results/station4/figures/fig2_s2_temp_gain_and_lomo_robustness.png)

**Figure 2. Conditions associated with better or worse correction in Texas.** Panels A and C compare S2 with the ordinary median. Panel B compares Ridge with S2 against uncorrected SARIMAX, omitting one month at a time. These analyses are exploratory.

**Daily reliability.** In Texas, daily MAE exceeded the uncorrected baseline on 116 days with the median and 110 with S2. The number of days with larger errors in every hour fell from 27 to 12. On all 15 days that left this category, S2 still had higher daily MAE than the baseline.

In New England, I measured the downside of correction by averaging daily increases in MAE over all 334 days, counting improvements as zero. This excess MAE rose from 78.61 MW with the median to 92.00 MW with S2, a difference of 13.39 MW. [Daily risk estimates](results/station4/post_unlock_decision_value/exp_post_correction_failure_risk.csv)

**Temperature and peak demand.** The 171 days with forecast mean temperatures below 25 °C accounted for 85.29% of S2’s net Texas gain over the median. Only 11 days averaged at least 32 °C. For the highest 20% of observed loads, the ordinary median cut mean shortfall by 1,743.64 MW (P6) while increasing mean overforecasting by 486.77 MW. In the highest 1% of hours, S2 provided no clear additional shortfall protection over the median (+17.26 MW, 95% CI −34.89 to +72.14, 80 hours across 22 days).

## 5. Decision analysis

I used a single-period newsvendor model to ask whether the same forecast change would help a planner facing unequal penalties for shortages and surplus. For each one-hour interval, let $q$ be planned supply in MW, $y$ observed load and $r$ the ratio of the shortage penalty to the surplus penalty. I set the surplus penalty to 45 USD/MWh and simulated the following cost in dollars per interval.

```math
C_r(y,q)=45\,\Delta t\left[r\max(y-q,0)+\max(q-y,0)\right], \qquad \Delta t=1\ \mathrm{h}\qquad (8)
```

Figure 3 reports ratios of 1, 1.5, 2 and 3. For the uncalibrated plans I used each forecast directly. For the calibrated plans I added the hourly quantile at probability $r/(1+r)$ from that forecast method’s own 2024 residuals. These estimates describe a hypothetical decision. I did not observe actual dispatch expenditures.

![Simulated cost changes at four penalty ratios in both regions and the additional effect of correction after calibration in Texas.](results/station4/figures/fig3_decision_value_asymmetry_and_overlap.png)

**Figure 3. Asymmetric costs and forecast calibration.** Panel A compares the median correction with raw Ridge. Panel B compares Texas plans before and after calibration at a 2:1 penalty ratio. The exploratory intervals are unadjusted for multiple comparisons. [Figures 1–3 in vector format](results/station4/figures/research_figures.pdf)

In New England, the median correction reduced average overforecasting by 85.75 MW but increased average underforecasting by 74.18 MW. With equal penalties, hourly MAE fell by 1.55%. Once a shortage cost twice as much as a surplus, the extra shortfall outweighed the reduction in surplus. **Simulated cost rose by 5.87%** (95% CI 1.75% to 10.35%).

In Texas, at the same 2:1 ratio, the median correction reduced simulated cost by 34.07% and S2 by 37.21% relative to raw Ridge. Calibrating raw Ridge alone reduced cost by 40.99%. Relative to that calibrated baseline, the corresponding changes were +1.44% for the calibrated median and −4.12% for calibrated S2. Both 95% intervals included zero (−1.63% to +4.34% and −7.98% to +0.26%, respectively). [Paired cost estimates](results/station4/post_unlock_decision_value/exp_mod3_paired_cost_bootstrap.csv)

## 6. Discussion and limitations

### Managerial implications

For a team that already issues forecasts, I would first record the original prediction, the correction and the eventual outcome side by side. Before adopting the correction, I would check how often it makes the day worse, whether it deepens shortages at peak hours, and whether existing reserve or inventory rules already compensate for the same bias.

The distinction between observed load and underlying demand also matters. A power outage can suppress metered load even when customers still need electricity. A stockout can similarly suppress observed sales. Treating either shortfall as evidence of weaker demand could lower the next forecast precisely when supply recovers. Testing that possibility requires outage or stockout records and a measure of unmet demand.

### Limits of the evidence

I evaluated two grids and one holdout year. I represented each grid with two weather locations. The early GFS archive lacked humidity and radiation for 2022–2023, and public load records may include revisions unavailable at the time of forecasting. The simulated publication delays cannot recover every historical data release.

Two of the 24 New England SARIMAX fits issued convergence warnings. I retained both under the fixed protocol. I had no periodic retraining benchmark, complete demand-response records or observed operating costs. Testing a new year or grid, comparing periodic retraining and validating the inventory example with actual orders and stockouts are [open research questions](docs/TECHNICAL_NOTES.md#7-long-term-research-program-roadmap-outside-current-branch-scope).

## 7. Conclusion

In Texas, recent errors helped correct the general level of the next day’s load and narrowed the average gap between Ridge and SARIMAX. The same median rule produced little evidence of an overall gain in New England. My main practical finding is that the value of correction depends on which errors it removes. A planner who pays more for shortages can be worse off even when the average forecast is closer to observed demand.

## References

- Diebold, F. X., & Mariano, R. S. (1995). [Comparing predictive accuracy](https://doi.org/10.1080/07350015.1995.10524599). *Journal of Business & Economic Statistics, 13*(3), 253–263.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). [Testing the equality of prediction mean squared errors](https://doi.org/10.1016/S0169-2070(96)00719-4). *International Journal of Forecasting, 13*(2), 281–291.
- Holm, S. (1979). [A simple sequentially rejective multiple test procedure](https://www.jstor.org/stable/4615733). *Scandinavian Journal of Statistics, 6*(2), 65–70.
- Obst, D., de Vilmarest, J., & Goude, Y. (2021). [Adaptive methods for short-term electricity load forecasting during COVID-19 lockdown in France](https://doi.org/10.1109/TPWRS.2021.3067551). *IEEE Transactions on Power Systems, 36*(5), 4754–4763.

## Research contribution and AI use

I initiated the study, set its scope and evaluated the proposed explanations. My questions about how much training history to use and how to distinguish routine demand from exceptional events led to the training-window comparisons and the event analysis. I coordinated the reviews and decided which findings the evidence supported.

AI agents proposed technical approaches and carried out most of the programming, model implementation, statistical calculations, debugging and figure generation. They also assisted with literature checks, documentation and cross-review.

## Reproducibility

The [verification script](scripts/verify_public_results.py) checks eight file fingerprints and ten model parameters, replays P1–P8 from saved hourly forecasts and tests figure generation. It runs without PyTorch or model retraining. The [frozen manifest](results/station4/frozen_manifest.json) covers selected pre-evaluation assets. The [scope of the protocol](docs/TECHNICAL_NOTES.md#14-definition--scope-of-frozen-experimental-protocol-v4) explains why the 2025 predictions, exploratory work, figures and text are outside that fingerprint check.

<details>
<summary>Run the verification on Windows (PowerShell, Python 3.10–3.12)</summary>

Run these commands from the repository root. The fourth step is optional and overwrites the local figure exports.

```powershell
# 1. Create a lightweight verification environment (Python 3.10–3.12)
python -m venv .venv-verify
.\.venv-verify\Scripts\python.exe -m pip install -r requirements-verify.txt

# 2. Run the PyTorch-free core verification
.\.venv-verify\Scripts\python.exe scripts/verify_public_results.py

# 3. Run PyTorch-free pytest replay & frozen-protocol static tests
.\.venv-verify\Scripts\python.exe -B -m pytest -p no:cacheprovider tests/test_metrics_and_cost.py -k "replay_saved_primary_results or v4_frozen_manifest_static" -q

# 4. (Optional) Regenerate the illustrative profiles and Figures 1-3 in-place
.\.venv-verify\Scripts\python.exe -m src.experiments.generate_hero_figure
.\.venv-verify\Scripts\python.exe -m src.experiments.generate_core_figures
```

</details>

<details>
<summary>Run the verification on macOS or Linux</summary>

I tested the commands on Windows. These are the corresponding commands for macOS and Linux.

```bash
python3 -m venv .venv-verify
.venv-verify/bin/python -m pip install -r requirements-verify.txt
.venv-verify/bin/python scripts/verify_public_results.py
```

</details>

<details>
<summary>Research files, full dependencies and archive requirements</summary>

| Resource | Contents |
|:---|:---|
| [Technical notes](docs/TECHNICAL_NOTES.md) | Model specifications, sensitivity analyses, evidence tables, literature and research reflections |
| [Data and archive](docs/DATA_AND_ARCHIVE.md) | Dataset provenance, processing, attribution and the separate research archive |
| [Configuration](configs/) and [source code](src/) | Forecast schedules, features, models, evaluation and event definitions |
| [2025 holdout results](results/station4/final_2025/) | Summary tables and 17 published hourly prediction series |
| [Exploratory results](results/station4/post_unlock_decision_value/) | 24 tables and one verification record |
| [Tests](tests/) and [full dependencies](requirements.txt) | Checks for information leakage, metric calculations and protocol integrity |

The full test suite requires additional dependencies. Tests requiring unavailable PyTorch or archived datasets report a skip. Full retraining and regeneration of all exploratory results require the separate archive, including the complete set of 54 hourly prediction files, 12 calibration files and the underlying datasets.

</details>

Original code and documentation are available under the [MIT License](LICENSE). The [data attribution notes](docs/DATA_AND_ARCHIVE.md) describe the terms for EIA-930, NOAA GFS and ECMWF ERA5 data, including weather data obtained through Open-Meteo.
