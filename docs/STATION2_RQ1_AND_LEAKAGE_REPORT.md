> **Historical Development Document (Archived Record):** Written during the 2022–2024 development phase prior to the 2025 holdout evaluation. Retained for methodological provenance. For final 2025 specifications, verified results, and current boundaries, see [README.md](../README.md) and [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md).

# Station 2 (Revised) Empirical Report: Protocol Sensitivity & RQ1 Factorial Analysis

*Development-period historical backtest on `2022–2024` (`723` common training days in `2022–2023`; hyperparameter selection on `2022-01-01..2023-06-29 -> 2023-07-01..2023-12-31` enforcing a >=1-day dispatch seam gap; out-of-sample evaluation on `2024-02-01..2024-12-31`, `333` complete 24-hour non-DST days = `7,992` hourly targets per grid).*
*All p-values below are exploratory development-period tests (daily paired HLN Diebold-Mariano with 6-lag Bartlett HAC and 2,000-draw 7-day block bootstrap) without multiplicity adjustment. No 2025 load forecast errors were used.*

---

## 1. Prior Literature Context

The experiments in Station 2 build directly on established load-forecasting methodology rather than claiming priority over known phenomena:
- **Ex-post weather vs. forecast weather**: Fay and Ringwood (2010) and Fan and Hyndman (2010) documented that evaluating load models on realized weather overstates operational accuracy achievable with weather forecasts.
- **Data availability, NWP schedules & splitting pitfalls**: Haben, Voss, and Holderbaum (2023, Ch. 13.6.4) cataloged ex-post weather substitution, random splitting, load reporting lags, and NWP update schedules.
- **Nonlinear temperature curves, lagged weather & regional thresholds**: Fan and Hyndman (2010) used cubic regression splines; Wang, Liu, and Hong (2016) studied lagged temperature effects; and Wang and Bielicki (2018) showed that heating/cooling threshold temperatures vary substantially across U.S. climate regions.

Within our unified two-grid historical backtest, Station 2 quantifies these effects without variable confounding in order to establish clean, well-specified linear baselines before comparing higher-complexity architectures (`DHR-ARIMA`, `HistGradientBoosting`, `LSTM`) in Station 3 (RQ2).

---

## 2. Experiment 1 — Unconfounded Protocol Sensitivity & Leakage Audit

Our baseline (`0_Baseline_GFS_Temp_ERA5_5dAux`) enforces a simulated 2-hour EIA load buffer at `10:00 AM` local dispatch (`<= 07:00` local load), a simulated 5-hour GFS NWP delivery buffer (`previous_day1` for local hours `00:00–05:00`, `previous_day2` for `06:00–23:00`), and a **120-hour (5-day) ERA5 delay** on auxiliary relative humidity and shortwave radiation.

### 2.1 Variable-Isolated Ex-Post Weather & Delay Sensitivity (`exp1_leakage_audit_2024.csv`)

| Grid | Protocol Variant | MAE (MW) | $\Delta$ vs. Baseline (MW / %) | 7d Block-Boot 95% CI | HLN-DM $p$ |
| :--- | :--- | ---: | :--- | :--- | ---: |
| **ISNE** | **0. Baseline (`GFS Temp + 5d-Lag ERA5 RH/Rad`)** | **746.07** | Reference | — | — |
| **ISNE** | `1a` Ex-post ERA5 **Temperature ONLY** (5d-lag RH/rad fixed) | 727.43 | `-18.64 MW` (`-2.50%`) | `[-39.47, +0.38]` | `0.0688` |
| **ISNE** | `1b` Ex-post ERA5 **RH & Radiation ONLY** (GFS temp fixed) | **628.50** | **`-117.58 MW` (`-15.76%`)** | `[-149.64, -90.28]` | `< 0.0001` |
| **ISNE** | `1c` Ex-post ERA5 **Temp + RH + Radiation jointly** | 598.40 | `-147.68 MW` (`-19.79%`) | `[-182.28, -116.62]` | `< 0.0001` |
| **ISNE** | `1d` Short-lag (`3–26h`) ERA5 RH/rad approximation | 746.14 | `+0.06 MW` (`+0.01%`) | `[-3.52, +2.97]` | `0.9695` |
| **ISNE** | `2` Ignored 2h load & 5h GFS buffers | 736.71 | `-9.37 MW` (`-1.26%`) | `[-37.62, +18.63]` | `0.5064` |
| **ISNE** | `3` Global pre-split feature/target scaling (`2022–2024`) | 746.06 | `-0.01 MW` (`0.00%`) | `[-0.03, 0.00]` | `0.0421` |
| **ERCO** | **0. Baseline (`GFS Temp + 5d-Lag ERA5 RH/Rad`)** | **2,276.95** | Reference | — | — |
| **ERCO** | `1a` Ex-post ERA5 **Temperature ONLY** (5d-lag RH/rad fixed) | 2,211.55 | `-65.40 MW` (`-2.87%`) | `[-171.72, +31.24]` | `0.2087` |
| **ERCO** | `1b` Ex-post ERA5 **RH & Radiation ONLY** (GFS temp fixed) | 2,224.98 | `-51.98 MW` (`-2.28%`) | `[-97.06, -12.08]` | `0.0161` |
| **ERCO** | `1c` Ex-post ERA5 **Temp + RH + Radiation jointly** | 2,117.32 | `-159.64 MW` (`-7.01%`) | `[-279.22, -40.50]` | `0.0085` |
| **ERCO** | `1d` Short-lag (`3–26h`) ERA5 RH/rad approximation | 2,282.04 | `+5.09 MW` (`+0.22%`) | `[-18.28, +30.42]` | `0.6685` |
| **ERCO** | `2` Ignored 2h load & 5h GFS buffers | 2,370.07 | `+93.11 MW` (`+4.09%`) | `[-7.09, +199.47]` | `0.0703` |
| **ERCO** | `3` Global pre-split feature/target scaling (`2022–2024`) | 2,297.73 | `+20.78 MW` (`+0.91%`) | `[+10.88, +31.16]` | `< 0.0001` |

*Note*: Each row refits Ridge under the same tuning rule; individual variable effects are not strictly additive.
- **Interpretation**:
  1. Separating temperature from humidity/radiation reveals that replacing GFS forecast temperature alone with target-hour ERA5 temperature reduces MAE by only **`2.50%` (`-18.64 MW`, $p = 0.0688$)** in `ISNE` and **`2.87%` (`-65.40 MW`, $p = 0.2087$)** in `ERCO` (and `747.48 -> 728.51 MW`, $p = 0.0676$ when RH/radiation are omitted entirely). By contrast, replacing 5-day-lagged RH and radiation with target-hour ERA5 accounts for **`-15.76%` (`-117.58 MW`)** in `ISNE`, highlighting the strong sensitivity of `ISNE` net load to contemporaneous solar irradiance and humidity.
  2. Replacing 3–26h lagged ERA5 RH/radiation (`1d`) with 5-day-lagged ERA5 (`0`) alters MAE by less than `0.25%` in both grids (`+0.06 MW` in `ISNE`; `-5.09 MW` in `ERCO`).
  3. Protocol violations do not uniformly lower test error: in `ERCO`, global scaling slightly **increases** MAE (`+0.91%`), and removing the 2h load / 5h NWP buffers increases MAE by `+4.09%`.

### 2.2 Controlled Same-Exam-Day, Matched-Sample-Size Random Split (`exp1_same_exam_random_split_2024.csv`)
Holding the exact **167 evaluation days in 2024** and **training sample count (`N_train = 723` days)** identical across **5 random seeds** (`[42, 102, 202, 302, 402]`):
- **`ISNE`**: Chronological past-only train `751.89 ± 10.86 MW` vs. interleaved random train `735.26 ± 12.70 MW` $\implies$ paired MAE difference **`-16.62 ± 2.11 MW` (`-2.21%`)**.
- **`ERCO`**: Chronological past-only train `2,309.81 ± 47.28 MW` vs. interleaved random train `2,085.87 ± 29.49 MW` $\implies$ paired MAE difference **`-223.94 ± 36.14 MW` (`-9.70%`)**.

---

## 3. RQ1 — Weather Source, Functional Form & Threshold Adaptation

### 3.1 Complete `2 × 2` Factorial Interaction (`Weather Source × Quadratic vs. Linear`)
Evaluated on the **Pure Temperature-Only Track (`AuxWeatherMode.NONE`, zero ERA5 RH/radiation dependency)**:

| Grid | Lag Temp: Linear (`T1`) | Lag Temp: Quad (`T2`) | GFS Temp: Linear (`T3`) | GFS Temp: Quad (`T4`) | Additive DiD Interaction `(T4-T3) - (T2-T1)` | 7d Block-Boot 95% CI | HLN-DM $p$ |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **ISNE** | 879.32 | 873.67 (`-5.65`) | 878.15 | **747.48** (`-130.67`) | **`-125.02 MW`** | **`[-191.78, -65.93]`** | **`0.0001`** |
| **ERCO** | 2,414.56 | 2,416.61 (`+2.05`) | 2,382.82 | **2,327.97** (`-54.85`) | `-56.89 MW` | `[-263.75, +142.36]` | `0.5750` |

- **Interpretation**:
  - In `ISNE`, the additive MAE reduction from quadratic over linear temperature is substantially larger under day-ahead GFS temperature forecasts than under lagged historical temperature (`-125.02 MW`, $p = 0.0001$; `-122.77 MW`, $p = 0.0001$ when 5d-lag RH/radiation are included).
  - In `ERCO`, linear GFS forecast temperature alone already reduces MAE relative to the load+calendar baseline (`2,440.74 -> 2,382.82 MW`, `-57.92 MW`, $p = 0.0197$), and the additive `2 × 2` interaction estimate (`-56.89 MW`, $p = 0.5750$) has wide confidence intervals and does not provide comparable statistical support. Thus, neither "linear forecast weather never helps" nor a universal cross-grid interaction magnitude is claimed.

### 3.2 Fixed `18/22°C` Thresholds vs. Train-Tuned Regional Thresholds vs. Smooth Curves
To test whether `18°C / 22°C` degree-day underperformance reflects the specific fixed constants rather than piecewise threshold structure itself (cf. Wang & Bielicki 2018), candidate threshold pairs $(T_h, T_c)$ were selected strictly on `2022-01..2023-06 -> 2023-07..2023-12` (zero 2024 access):

| Curve Specification (`GFS Temp + 5d-Lag Aux`) | ISNE MAE (MW) | ERCO MAE (MW) | Notes |
| :--- | ---: | ---: | :--- |
| `J3` Linear `T` | 874.27 | 2,379.49 | 1 thermal term |
| `F3a` Fixed `HDD(18°C) + CDD(22°C)` | 761.70 | 2,741.57 | Pre-set constants |
| `F3b` **Train-Tuned `HDD(T_h*) + CDD(T_c*)`** | **713.12** | **2,396.56** | Selected on 2022–2023: `ISNE (10°C, 18°C)`, `ERCO (10°C, 22°C)` |
| `J4` Quadratic `T + T²` | 746.07 | **2,276.95** | Lowest 2024 MAE in `ERCO` |
| `F4b` Train-Tuned `HDD/CDD` + Squares & Interactions | **693.16** | 2,496.30 | Selected on 2022–2023: `(10°C, 15°C)` in both grids |
| `F2` **5-Uniform-Knot Cubic B-Spline(T)** | **690.39** | 2,394.65 | Uniform knots across train `[min, max]` (`691.67 MW` pure temp-only in `ISNE`) |

- **Interpretation**:
  - **Training-set threshold adaptation substantially improves piecewise degree-day models**: Compared with fixed `(18°C, 22°C)`, 2022–2023 tuned thresholds lower 2024 MAE by **`-48.57 MW` ($p = 0.0006$)** in `ISNE` (outperforming quadratic `T + T²` by `-32.95 MW`, $p = 0.0099$) and by **`-345.01 MW` ($p < 0.0001$)** in `ERCO` (reducing the `18–22°C` bin MAE in `ERCO` from `2,617.19 MW` down to `1,931.91 MW`; see `rq1_temperature_bin_diagnostics_2024.csv`).
  - With interactions (`F4b`), train-tuned degree-days (`693.16 MW`) perform similarly to the 5-uniform-knot cubic B-spline (`690.39 MW`, difference `-2.78 MW`, 95% CI `[-12.04, +7.51]`, $p = 0.567$ — no significant difference detected) in `ISNE`, whereas smooth quadratic `T + T²` (`2,276.95 MW`) retains a statistically significant edge over both tuned thresholds (`+119.61 MW`, $p = 0.0159$) and uniform-knot splines (`+117.69 MW`, $p = 0.0059$) in `ERCO`.

### 3.3 Strictly Nested Load-History Check (`RQ1D`)
- Comparing `H1 Pure 168h Raw Lags` (`764.44 MW` in `ISNE`; `2,458.56 MW` in `ERCO`) against the strict superset `H2 (168h Raw + Compact 2-Week/Rolling Features)` (`759.52 MW` in `ISNE`, $p = 0.0492$; `2,337.39 MW` in `ERCO`, $p < 0.0001$) shows that explicit 2-week target-aligned lags and rolling level summaries carry information beyond a raw 7-day window, particularly in `ERCO`.
- Comparing `H2` against `J4 Compact Aligned Only` (`746.07 MW` in `ISNE`; `2,276.95 MW` in `ERCO`) detects no significant gain from adding the remaining 160+ intermediate hourly lags (`+13.44 MW`, $p = 0.2455$ in `ISNE`; `+60.43 MW`, $p = 0.2148$ in `ERCO`). Both compact and 168h-matched inputs will be carried forward into Station 3 (RQ2) so architectural comparisons against `LSTM` control explicitly for input history representation.
