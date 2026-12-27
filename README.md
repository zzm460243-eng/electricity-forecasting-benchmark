# Rolling Error Correction in Day-Ahead Electricity Load Forecasting

**Evidence from Two U.S. Grids on Forecast Accuracy, Reliability, and Decision Value**

**Zhaoming.Zhang** · Independent Empirical Research Project  
Undergraduate Student in Intelligent Supply Chain with Contemporary Entrepreneurialism  
Xi'an Jiaotong-Liverpool University (XJTLU)

> **Can I use past forecasting errors to improve tomorrow's electricity demand forecast without retraining the model?**

![Hourly electricity demand in 2025. Texas sustained high afternoon demand across the summer, while New England saw a shorter peak in late June.](docs/load-atlas.png)

*Each column shows one day from midnight to 11 p.m. local time. Darker shades mean higher demand within each grid. The two scales differ. Blank cells mark missing readings or excluded dates.* EIA-930 · [Texas data](results/station4/final_2025/hourly_predictions/erco__ridge_compact__none.csv) · [New England data](results/station4/final_2025/hourly_predictions/isne__ridge_compact__none.csv)

[Key Findings](#key-findings-at-a-glance) · [Managerial Implications](#managerial-implications) · [Research Contribution & AI-Assisted Workflow](#research-contribution--ai-assisted-workflow) · [Quick Verification](#quick-verification-no-pytorch-required) · [Technical Notes](docs/TECHNICAL_NOTES.md) · [Data Provenance & Archive](docs/DATA_AND_ARCHIVE.md)

---

## Research Motivation

My earlier literature review on ARIMA-based and LSTM-based electricity forecasting led me to a question I wanted to investigate empirically: how would the methods and principles I had studied perform when applied to real data under realistic forecasting constraints?

I initiated this project to explore that question through an end-to-end empirical study—from collecting public data and building leakage-checked models to generating forecasts and checking them against actual outcomes. Electricity demand offered a particularly useful setting because forecasts could be systematically evaluated against subsequently observed load, forming a self-verifying workflow.

As the study progressed, my interest expanded to whether historical forecasting errors could improve future predictions without retraining, and whether greater accuracy would translate into better operational decisions.

---

## Key Findings at a Glance

Using public `2019–2025` grid load (`EIA-930`), archived weather forecasts (`NOAA GFS`), and 5-day lagged weather reanalysis (`ECMWF ERA5`) across **Texas (`ERCOT` / `ERCO`)** and **New England (`ISO-NE` / `ISNE`)**, models are trained on `2022–2024` (`1,066` valid origins) and evaluated once on `2025` under a simulated `10:00 AM D−1` cutoff across the full year (`W1`: Jan 1 – Dec 31), early ramp-up (`W2`: Jan 1 – Jan 29), and stable 28-day history window (`W3`: Jan 30 – Dec 31). Both grids carry equal empirical weight:

1. **Rolling correction improved forecasts in Texas, with limited evidence of improvement in New England.**
   During the stable `2025` evaluation window (`W3`), ordinary 28-day hourly median error correction (`med28d`) reduced linear `Ridge` daily MAE by **`18.47%`** (`−458.63 MW`, `Holm p = 7.79e−5`) in Texas (`332` valid days) without retraining the model. The same approach produced no statistically clear overall improvement in New England (`−11.58 MW`, `Holm p = 1.0000`, `334` valid days).

2. **Average improvements concealed day-to-day risks.**
   Temperature-weighted 28-day correction (`S2`) reduced `Ridge` average daily MAE by **`23.17%`** relative to uncorrected `Ridge` in Texas `W3`, yet still worsened daily MAE on **`110` of `332` evaluation days (`33.13%`)**. In New England `W3`, `S2` increased average excess degradation error relative to `med28d` (`+13.39 MW`, `334` valid days) and adjacent-hour load-change MAE relative to uncorrected `Ridge` (`+20.63 MW`, `332` complete 24-hour days).

3. **Greater forecasting accuracy did not guarantee lower decision costs.**
   In New England `W3`, ordinary `med28d` reduced hourly MAE by **`1.55%`** while increasing stylized simulated operating costs by **`5.87%`** when under-forecasting was twice as costly as over-forecasting (`2:1`, `45 USD/MWh` base over-forecast cost).

![How Rolling Error Correction Can Help or Hurt Forecasts](results/station4/figures/hero_rolling_correction_examples.png)

*Figure 0 (Illustrative Overview). Actual hourly load versus baseline `Ridge` and temperature-weighted rolling correction (`S2`) under the simulated `10:00 AM D−1` cutoff on two calendar anchors (`30 Jan` = first full 28-day pool; `1 Apr` = start of Q2). Both dates were chosen after observing 2025 results to illustrate how correction can worsen or improve daily MAE—not as prespecified case studies. Full `W3` mean summaries in the column headers reflect the `332`-day Texas and `334`-day New England evaluation windows (`no clear gain` in New England refers to the exploratory `S2` vs. raw `Ridge` comparison, `−7.87 MW`, 95% CI `[−40.24, +21.81] MW`, distinct from `P8`).*

---

## Study Design & Evidence Hierarchy

To keep confirmatory evidence separate from post-hoc diagnostics and stylized simulations, this study is organized around one shared foundation and three linked modules:

| Component | Focus | Evidence Tier |
| :--- | :--- | :--- |
| **Foundation: Data & Evaluation** | Simulated `10:00 AM D−1` cutoff, archived `GFS` forecast temperature, `5`-day lagged `ERA5` auxiliary weather, unimputed `EIA-930` targets, and an internally frozen experimental protocol prior to the 2025 holdout evaluation. | Shared empirical protocol |
| **Module 1: Accuracy & Correction** | Concrete model specifications (`Ridge`, `SARIMAX`, `HistGB`, `LSTM`, `SimilarDay`) and training-free rolling correction (`med28d`, `S2`) across `W1` and `W3`. | **Core confirmatory (`P1–P8`, Holm-adjusted)** + matched exploratory checks |
| **Module 2: Reliability & Risk** | Daily-level vs. intraday-shape decomposition, daily worsening rates, all-24-hour failures, ramp trade-offs, and `Top-20% / 5% / 1%` load tails. | **Core extension** (`P6` confirmatory + post-hoc exploratory diagnostics) |
| **Module 3: Decision Value** | Asymmetric Newsvendor penalties (`1:1` to `3:1`) and interaction between rolling correction and 2024 residual-quantile calibration. | **Stylized simulation extension** (exploratory, unadjusted) |

**How the two causal correction rules work (at `10:00 AM D−1`):**
- **Ordinary 28-day median (`med28d`):** For each target hour `00:00–23:00`, adds the median realized residual (`actual − raw forecast`) over the most recent `28` complete days already published by `D−2`. During `W2` (`Jan 1–29`), both rules use all complete days observed so far (`0` to `27` days).
- **Temperature-weighted 28-day median (`S2`):** Uses the same causal `28`-day pool, weighting each historical day `d` by forecast daily-mean temperature proximity to target day `D`: $w_d = \exp\!\left(-|T^{\text{fcst}}_D - T^{\text{fcst}}_d| / 4\right)$ with fixed scale $\tau = 4\,^\circ\text{C}$ (fixed prior to the final holdout evaluation).

**Scope of the Frozen Experimental Protocol:** Prior to evaluating `2025` forecast errors, I internally froze model specifications, hyperparameters, and the `P1–P8` primary test family (no external preregistration). The committed [frozen protocol manifest](results/station4/frozen_manifest.json) (version `V4`; exact 8-asset scope detailed in [TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md#14-definition--scope-of-frozen-experimental-protocol-v4)) verifies SHA-256 digests for eight pre-evaluation protocol assets plus `10` locked model hyperparameters; it does not directly hash `2025` prediction CSVs, post-hoc exploratory scripts, figures, or documentation.

---

## Module 1: Forecasting Performance & Rolling Error Correction

All primary models obey the same `10:00 AM D−1` cutoff, but differ in feature subsets and history handling (for example, `Ridge` uses `38` tabular features in `ISNE` / `34` in `ERCO`, whereas `SARIMAX` drops explicit `load_*` and intraday harmonics in favor of Kalman state filtering). Comparisons therefore evaluate **concrete forecasting specifications**, not abstract model complexity in isolation.

### Internally Pre-Frozen 2025 Confirmatory Tests (`P1–P8`)

Negative values favor the candidate. `P1–P5`, `P7`, and `P8` use two-sided HLN Diebold–Mariano tests (`HAC lag = 6`) on daily MAE with 7-day block-bootstrap 95% intervals; `P6` uses a 7-day block-bootstrap ratio test over the `1,594` top-20% observed load hours (`159` of `332` valid days). Family-wise Holm adjustment uses exact unrounded p-values at $\alpha = 0.05$.

| ID | Grid / Window | Candidate vs. Reference | Metric | $\Delta$ (Cand − Ref) | 95% CI (MW) | $p_{\text{Holm}}$ | Verdict |
| :---: | :---: | :--- | :--- | ---: | :---: | :---: | :--- |
| **P1** | New England `W1` (`363d`) | `LSTM (3-Seed)` vs. `Ridge` | Daily MAE | `+8.27 MW` | `[−19.69, +38.22]` | `1.0000` | No clear difference |
| **P2** | New England `W1` (`363d`) | `SimilarDay (K=5)` vs. `Ridge` | Daily MAE | `−22.88 MW` | `[−73.48, +23.11]` | `1.0000` | No clear difference |
| **P3** | Texas `W1` (`361d`) | `SARIMAX (MLE)` vs. `Ridge` | Daily MAE | **`−697.34 MW`** | `[−941.35, −479.40]` | **`3.40e−8`** | **Reject $H_0$** |
| **P4** | Texas `W1` (`361d`) | `LSTM (3-Seed)` vs. `Ridge` | Daily MAE | **`+348.53 MW`** | `[+70.74, +614.31]` | **`0.0452`** | **Reject $H_0$** *(HAC-sensitive)* |
| **P5** | Texas `W3` (`332d`) | `Ridge + med28d` vs. `Ridge` | Daily MAE | **`−458.63 MW`** | `[−671.75, −278.92]` | **`7.79e−5`** | **Reject $H_0$** |
| **P6** | Texas `W3` (`1,594 h`) | `Ridge + med28d` vs. `Ridge` | Top-20% Under | **`−1,743.64 MW`** | `[−2,116.26, −1,412.75]` | **`0.0030`** | **Reject $H_0$** |
| **P7** | Texas `W3` (`332d`) | `Ridge + S2` vs. `Ridge + med28d` | Daily MAE | **`−116.84 MW`** | `[−176.22, −40.74]` | **`0.0068`** | **Reject $H_0$** |
| **P8** | New England `W3` (`334d`) | `Ridge + med28d` vs. `Ridge` | Daily MAE | `−11.58 MW` | `[−38.84, +11.86]` | `1.0000` | No clear difference |

*Notes:* Non-rejection in `P1`, `P2`, and `P8` does not prove statistical equivalence, and a significant gain in Texas alongside a non-significant change in New England does not establish a formally tested regional interaction effect. In post-hoc exploratory HAC lag sensitivity (`lag = 7, 13, 27`), `P3`, `P5`, `P6`, `P7`, and non-rejections `P1, P2, P8` remain unchanged, whereas `P4` fails to reject at `lag ≥ 7` (`p_holm = 0.0583–0.3992`). Relative `W1` full-year daily MAE reductions for Texas `Ridge` were `−16.59%` (`med28d`) and `−21.99%` (`S2`), compared with `−18.47%` and `−23.17%` in `W3` (`P7` tests the additional `−5.77%` reduction from `med28d` to `S2`).

![Figure 1: Model specifications, rolling error correction, and early-year gap](results/station4/figures/fig1_complexity_correction_and_early_year.png)

- **Matched-rule comparison (`Ridge` vs. `SARIMAX`, exploratory):** In Texas `W3`, `SARIMAX` barely benefited from rolling correction (`+65.93 MW` under `med28d`, `−4.47 MW` under `S2`) because its differenced `(1,1,1)` state filter already adapts to level drift. Applying `S2` to both models narrowed their signed mean gap from `+611.46` to `+40.46 MW` (`Ridge` gained `571.00 MW` more than `SARIMAX`, 7d CI `[−757.36, −395.62]`), yet `mean |daily gap|` remained `545.41 MW` (`184` wins vs. `148` losses) and the `W2` early-year gap remained `+1,065.79 MW`.
- **External operational benchmark (`EIA-930` balancing authority forecast):** On common valid `W3` hours, official balancing-authority day-ahead forecasts achieved `1,331.34 MW` MAE in Texas (`7,944 h`) and `307.60 MW` in New England (`8,014 h`), compared with `1,901.95` and `736.66 MW` for `Ridge + S2`. Because grid operators hold different weather inputs, station coverage, and issuance timing, this provides an external operational benchmark rather than a theoretical accuracy ceiling.

---

## Module 2: Forecast Reliability, Error Structure & Risk

Average MAE gains conceal day-to-day failure modes and structural trade-offs uncovered in post-hoc exploratory diagnostics (complete tables in [TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md)):

![Figure 2: Applicability boundaries, monthly sensitivity, and failure risks of S2](results/station4/figures/fig2_s2_temp_gain_and_lomo_robustness.png)

- **What correction actually fixes (`~90%` daily level):** Splitting `S2`'s shift into a daily mean level shift (`LevelOnly`) and an intraday shape shift shows that `LevelOnly` alone retains **`90.82%`** of Texas `W3` MAE improvement (`7d` CI `[85.74%, 95.43%]`) and `93.92%` of total MSE reduction. Adding intraday shape adjustments yields modest extra shape MAE improvement (`−88.51 MW` in Texas) while increasing within-day adjacent-hour load-change MAE relative to uncorrected `Ridge` (`+29.92 MW` in Texas; `+20.63 MW` in New England, across `332` complete 24-hour days each).
- **Routine degradation vs. all-24-hour failures:** In Texas `W3`, `S2` did not clearly reduce how often a day degraded relative to uncorrected `Ridge` (`33.13%` vs. `34.94%` for `med28d`, `110` vs. `116` of `332` days). Its clearest reliability advantage was reducing consecutive all-24-hour degradation from `27` to `12` complete days (`−4.52 pp`). However, auditing those `15` avoided days shows **damage mitigation rather than recovery**: on all `15/15` days, `S2` still had higher daily MAE than uncorrected `Ridge` (`+701.41 MW` mean excess error vs. `+1,614.47 MW` under `med28d`).
- **Temperature regimes & extreme-load tail boundaries:** In Texas `W3`, `85.29%` of `S2`'s net gain over `med28d` came from the `171` days with daily-mean forecast temperatures below `25 °C`, whereas only `11` days averaged `≥32 °C` (`+23.45 MW`). Separately, in ex-post observed load tails, `S2` improved `Top-20%` and `Top-5%` (`400 h / 82d`) shortfall over `med28d`, but showed **no clear extra shortfall protection over ordinary `med28d` in `Top-1%`** (`80 h / 22d`: `−1.36 MW` MAE, `+17.26 MW` shortfall, 95% CI `[−34.89, +72.14] MW`).
- **Peak-hour trade-off (`P6` `1,594` hours):** Cutting Texas `Ridge` peak under-forecasting by `1,743.64 MW` (`3,297.15 → 1,553.51 MW`) traded off `+486.77 MW` in higher peak over-forecasting (`256.47 → 743.24 MW`), netting `−1,256.86 MW` in peak MAE.

---

## Module 3: Operational Decision Value (Stylized Simulation)

To examine how forecast improvements translate into asymmetric operational outcomes, this module evaluates a stylized single-period Newsvendor cost model (`45 USD/MWh` over-forecast penalty, `45 × ratio USD/MWh` under-forecast penalty, `1:1` to `3:1`) alongside hourly residual-quantile calibration fitted on `2024` residuals. **All economic cost results below come from stylized simulations rather than realized grid dispatch costs.**

![Figure 3: Asymmetric decision costs and calibration overlap](results/station4/figures/fig3_decision_value_asymmetry_and_overlap.png)

- **Asymmetry can invert a small MAE gain:** In New England `W3`, ordinary `med28d` lowered hourly MAE slightly (`−1.55%`) by cutting over-forecasting (`−85.75 MW`) at the expense of higher under-forecasting (`+74.18 MW`). Under the tested cost model, estimated cost differences crossed zero near a `1.156` penalty ratio (`p = 0.9805` at `1.16`—not a statistically significant threshold) and rose to **`+5.87%`** (`[+1.75%, +10.35%]`) at `2:1` and **`+9.84%`** (`[+4.90%, +15.57%]`) at `3:1`.
- **Upstream correction overlaps with downstream calibration:** In Texas `W3` at `2:1`, ordinary correction cut uncalibrated `Ridge` cost by **`−34.07%`** (`−70,292 USD/h`) and `S2` by **`−37.21%`** (`−76,779 USD/h`). Standalone 2024 residual-quantile calibration alone cut raw `Ridge` cost by **`−40.99%`** (`−84,572 USD/h`). Once each forecast stream was calibrated on its own matched 2024 residuals, adding ordinary correction changed cost by **`+1.44%`** (`[−1.63%, +4.34%]`, direct paired interaction **`+72,048 USD/h`**, 95% CI `[+59,180, +86,131]`), while adding `S2` changed calibrated cost by `−4.12%` (`[−7.98%, +0.26%]`).

### Managerial Implications

This study has potential applications in demand forecasting, capacity planning, and inventory management, subject to the stylized simulation scope above:

1. **Test training-free correction before committing to model redevelopment—but check local risks first.** Organizations with existing forecasting systems can evaluate whether recent forecast errors carry persistent, useful corrective information before investing in full model redevelopment. However, even when average accuracy improves, local degradation risks (such as worsening on one-third of Texas days or adding noise in New England) require monitoring.
2. **Evaluate forecast changes alongside error direction, shortage costs, and excess capacity.** Symmetric MAE alone can hide directional shifts that increase shortage exposure when under-forecasting is more costly than over-forecasting. Decision-oriented evaluation should track directional shortfall, tail periods, and day-level worsening rates alongside average accuracy.
3. **Coordinate forecast post-processing with existing safety buffers.** Safety stocks or reserve margins calibrated from historical forecast residuals may already absorb systematic forecast bias, reducing the incremental value of adding upstream rolling correction without joint recalibration. Applications to inventory management remain a proposed extension requiring validation with real supply chain data rather than realized commercial savings.

---

## Key Limitations

This study covers two U.S. electricity grids and one independent holdout year (`2025`), without external preregistration. Public weather archives (missing archived `2022–2023` GFS humidity and radiation), two-hub geographical weather coverage per grid, potential historical `EIA-930` data revisions, and simulated information-release delays constrain how closely this backtest represents live operations.

Observed electricity load may also differ from underlying demand during outages or supply constraints—raising a related question for supply chain forecasting, where recorded sales may underestimate true demand during stockouts. In addition, complete demand-response records, actual grid operating and maintenance costs, and periodic retraining benchmarks are absent, and the compared models differ in feature subsets and history representations rather than isolating abstract model complexity alone. Future research directions—including comparisons against periodic retraining, real inventory decision validation, and censored demand—are outlined in [TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md#7-long-term-research-program-roadmap-outside-current-branch-scope).

---

## Research Contribution & AI-Assisted Workflow

I initiated this study, defined its research motivation, and guided its scope throughout the project. I questioned the relevance of historical datasets and training windows, raised the importance of distinguishing routine demand from exceptional events, and coordinated staged reviews of the research findings and their limitations. For example, questioning the training-window span and insisting that exceptional events be separated from routine operations led directly to the training-window sensitivity controls and multi-label official event stratification.

AI agents contributed technical proposals and carried out most of the programming, model implementation, statistical computations, debugging, and figure generation. They also assisted with literature checks, documentation, and cross-review.

I evaluated the proposed research directions, questioned the practical interpretation of results, and made decisions about the project's priorities and scope.

---

## Quick Verification (No PyTorch Required)

Core verification—checking all `8/8` frozen protocol SHA-256 digests, `10/10` locked model hyperparameters, replaying `P1–P8` directly from saved 2025 hourly predictions, and confirming Hero + 3 core figure regeneration—runs **without PyTorch** and without retraining models. [Download the three core figures as a vector PDF](results/station4/figures/research_figures.pdf).

```powershell
# 1. Create a lightweight verification environment (Python 3.10–3.12)
python -m venv .venv-verify
.\.venv-verify\Scripts\python.exe -m pip install -r requirements-verify.txt

# 2. Run the PyTorch-free core verification (frozen protocol integrity + P1-P8 replay + figure checks)
.\.venv-verify\Scripts\python.exe scripts/verify_public_results.py

# 3. Run PyTorch-free pytest replay & frozen-protocol static tests
.\.venv-verify\Scripts\python.exe -B -m pytest -p no:cacheprovider tests/test_metrics_and_cost.py -k "replay_saved_primary_results or v4_frozen_manifest_static" -q

# 4. (Optional) Regenerate Hero figure and the 3 core figures in-place
.\.venv-verify\Scripts\python.exe -m src.experiments.generate_hero_figure
.\.venv-verify\Scripts\python.exe -m src.experiments.generate_core_figures
```

On **macOS / Linux**, use the equivalent virtual-environment Python path (the verification commands were tested on Windows and have not been directly run on macOS/Linux):

```bash
python3 -m venv .venv-verify
.venv-verify/bin/python -m pip install -r requirements-verify.txt
.venv-verify/bin/python scripts/verify_public_results.py
```

The remaining `pytest` and figure-regeneration commands above can be run with `.venv-verify/bin/python` in place of `.\.venv-verify\Scripts\python.exe`.

**What requires full dependencies or the separate research archive?**
- Running the full `pytest` suite (`35` tests total, including `SARIMAX`/`HistGB`/`LSTM` causality canaries and final holdout runner guard tests) requires `requirements.txt` (which includes `scikit-learn`, `statsmodels`, `holidays`, and `torch`). Tests requiring `torch` or archived processed datasets (`data/processed/*.csv`) explicitly report as `SKIPPED` rather than silently passing.
- Recomputing all `25` post-hoc exploratory outputs (24 CSV files and one JSON file) (`src.experiments.station4_post_unlock_decision_analysis`) or retraining models from scratch requires the full research archive (`54` 2025 hourly CSVs, `12` 2024 calibration CSVs across `station3`/`station35`, and `2019–2025` processed/raw datasets), documented in [DATA_AND_ARCHIVE.md](docs/DATA_AND_ARCHIVE.md).

---

## License & Data Attribution

Original source code and documentation in this repository are released under the [MIT License](LICENSE). Third-party public datasets (`EIA-930`, Open-Meteo `NOAA GFS`, and `ECMWF ERA5` reanalysis) and derived data outputs remain subject to their respective upstream licenses and attribution requirements detailed in [DATA_AND_ARCHIVE.md](docs/DATA_AND_ARCHIVE.md).

---

## Repository Map & Documentation

```text
./
├── LICENSE                                    # Standard MIT License (original code & documentation)
├── README.md                                  # Concise main overview (this file)
├── docs/
│   ├── TECHNICAL_NOTES.md                     # Detailed specs, disclosures, exploratory tables, roadmap & reflections
│   ├── DATA_AND_ARCHIVE.md                    # Data provenance, licenses, public-subset vs. full-archive manifest
│   └── STATION1..3*.md                        # Historical 2022–2024 development audit records
├── configs/                                   # Frozen protocol configs & official_events_2022_2025.yaml
├── scripts/verify_public_results.py           # PyTorch-free frozen-protocol, P1–P8 replay, & figure verifier
├── src/                                       # Data, splits, features, models, evaluation, & experiment scripts
├── tests/                                     # Automated leakage, metric, replay, & protocol guard tests
├── data/                                      # Provenance manifest.json & quality_report.json (bulk CSVs archived)
└── results/
    ├── station3/                              # Locked 2024 model hyperparameter record & 2 SARIMAX MLE calibration CSVs
    └── station4/
        ├── frozen_manifest.json               # Committed frozen protocol manifest (8 pre-evaluation SHA-256 digests)
        ├── figures/                           # Hero figure (PNG/PDF) + 3 core figures (450 dpi PNG + vector PDF)
        ├── final_2025/                        # Final 2025 holdout summary CSVs + 17 core hourly prediction CSVs
        └── post_unlock_decision_value/        # 25 post-hoc exploratory & stylized decision CSVs/JSON
```
