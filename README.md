# Indonesian Seismicity Dashboard

An interactive web dashboard for analyzing seismicity in Indonesia: mapping seismic zones (clustering) and estimating the earthquake rate in each area (forecast), with clear statistical reasoning. Data source: the USGS ComCat catalog (real data, not synthetic).

> **Disclaimer:** This project is an educational analysis tool, **not** an early warning system. Individual earthquakes cannot be predicted.

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Scope](#2-scope)
3. [Success Metrics](#3-success-metrics-defined-before-modeling)
4. [Project Structure](#4-project-structure)
5. [How to Run](#5-how-to-run)
6. [Analysis Steps by File](#6-analysis-steps-by-file)
7. [Main Findings](#7-main-findings)
8. [Limitations](#8-limitations)
9. [Phase Status](#9-phase-status)

## 1. Problem Statement

Indonesia is located where the Indo-Australian, Eurasian, Pacific, and Philippine plates meet. Mitigation planning needs a quantitative view of where active zones are and what earthquake rates can reasonably be expected.

**Research Questions**

1. Where are Indonesia's active seismic zones, and what are the characteristics of each zone (rate, depth, b-value)?
2. How many earthquakes with M >= 4.5 are expected in each 1-degree grid cell per month, and how well does the model perform compared to the historical-rate baseline?
3. How large is the uncertainty in the estimates (b-value, rate, and predictions)?

## 2. Scope

| Item | Decision |
|---|---|
| Area | Latitude -11 to 6, Longitude 95 to 141 (rectangular bounding box) |
| Main data source | USGS ComCat catalog (historical data, FDSN Event API) |
| Additional data source | USGS latest earthquake feed (optional, for the live panel) |
| Download period | 1990 to present, M >= 4.0 |
| Analysis period | 2010 to present, Mc = 4.5 |
| Forecast target | Number of mainshocks with M >= 4.5 per 1-degree grid cell per month |
| Time split | Train <= 2018, validation 2019-2021, test >= 2022 |

All parameters are in `src/config.py`.

## 3. Success Metrics (Defined Before Modeling)

- The best model must beat the **historical-rate baseline** on the test data, measured using Poisson deviance and log-likelihood.
- Pass basic calibration tests (CSEP-style N-test and L-test, plus calibration plots).
- All key estimates (b-value and rate) must be reported with uncertainty intervals.
- If a model is only slightly better than the baseline, the results will be reported as they are (see [Main Findings](#7-main-findings)).

## 4. Project Structure

```text
seismic-dashboard/
├── streamlit_app.py        dashboard entry point (st.navigation, 6 pages)
├── requirements.txt
├── src/                    analysis pipeline (run in order)
│   ├── config.py           all parameters and design decisions
│   ├── ingest.py           Phase 1: download the USGS catalog
│   ├── clean.py            Phase 2: cleaning and validation
│   ├── catalog_stats.py    Phase 3: Mc, b-value, declustering, process tests
│   ├── zones.py            Phase 4: zone clustering (HDBSCAN)
│   ├── features.py         Phase 5.1: cell x month panel + lag features
│   ├── models.py           Phase 5.2: forecast models
│   ├── evaluate.py         Phase 5.3: probabilistic metrics and CSEP tests
│   └── forecast.py         Phase 5: orchestration, evaluation, next-month forecast
├── dashboard/              dashboard code
│   ├── data.py             cached loader for pipeline outputs
│   ├── plots.py            Plotly chart builders (pure functions)
│   ├── ui.py               shared Streamlit helpers
│   └── views/              overview, catalog, zones, forecast, live, methods
├── scripts/                phase check scripts (print results in the terminal)
├── tests/                  102 unit tests (synthetic data, no internet needed)
├── data/raw/               raw data by year (not committed)
├── data/processed/         pipeline output (parquet and JSON, not committed)
└── models/                 saved LightGBM models
```

## 5. How to Run

### 5.1 Setup (Windows PowerShell)

```powershell
cd D:\ai-ml\python\tugas\ast\seismic-dashboard
python -m venv .venv                 # skip if you already have a venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q -p no:warnings   # 102 tests, all should pass
```

Linux/macOS: `python -m venv .venv && source .venv/bin/activate`. The other commands are the same.

Run all commands below from the **project root** using `python -m ...`.

### 5.2 Run the Pipeline (Required Order)

The dashboard only reads files from `data/processed/`, so you need to run the pipeline first. Each step reads the output from the previous step.

```powershell
python -m src.ingest                    # 1. download the USGS catalog to data/raw/ (internet required)
python -m src.clean                     # 2. cleaning -> catalog_clean.parquet, cleaning_report.json
python -m src.catalog_stats             # 3. statistics -> catalog_stats.json, catalog_declustered.parquet
python -m src.zones                     # 4. zones -> catalog_zones.parquet, zones.json
python -m src.forecast                  # 5. forecast (main target: Zaliapin-Ben-Zion)
python -m src.forecast --target gk_mainshock  # 5b. optional: Gardner-Knopoff target
```

Available options:

| Command | Options |
|---|---|
| `src.ingest` | `--start-year`, `--end-year`, `--force` (download all years again) |
| `src.forecast` | `--target {zbz_mainshock,gk_mainshock}`, `--n-sim` (default 500), `--n-boot` (default 2000) |

`src.ingest` skips years that have already been downloaded, so it is safe to run again.

### 5.3 Check Results in the Terminal

```powershell
python -m scripts.phase3_check
python -m scripts.phase4_check
python -m scripts.phase5_check                    # forecast evaluation table (ZBZ)
python -m scripts.phase5_check --target gk_mainshock  # same, GK target
python -m scripts.phase4_map                       # interactive zone map (HTML)
python -m scripts.phase4_regions                    # zone locations and noise points
```

### 5.4 Run the Dashboard

```powershell
streamlit run streamlit_app.py
```

Open the address shown in the terminal (usually http://localhost:8501). The map uses Carto tiles, so an **internet connection is required**. If an output file is missing, the related page will show the command you need to run.

## 6. Analysis Steps by File

### 6.1 Configuration

**`src/config.py`**: The only place for project parameters: bounding box, catalog period, minimum magnitude (4.0 for download; 4.5 for forecast), grid size (1 degree), split limits (`TRAIN_END`, `VALID_END`), analysis start year (2010), HDBSCAN parameters, random seed (42), and paths to `data/processed` and `models`.

### 6.2 Pipeline (`src/`)

**`ingest.py` (Phase 1: Data Collection)**

1. Splits the time range by year and requests CSV files from the USGS FDSN Event API.
2. If a time window has more than 20,000 rows, it is split into two smaller windows recursively until all rows are collected. The results are then combined.
3. Saves one file per year in `data/raw/` (years that already exist are skipped).
4. `fetch_recent` gets the latest earthquake feed for the live panel.

**`clean.py` (Phase 2: Cleaning and Validation)**

1. Removes rows without a location, time, or magnitude, and keeps events inside the study area.
2. Limits depth to a physical range and removes duplicate events.
3. Groups magnitude types (mb, Mw, and others).
4. **Does not remove magnitude outliers**: large earthquakes are real data, not errors.
5. Writes `catalog_clean.parquet` and `cleaning_report.json` (the number of rows removed by each rule).

**`catalog_stats.py` (Phase 3: Catalog Statistics)**

1. **Magnitude of completeness (Mc)** using MAXC and a goodness-of-fit test.
2. **b-value** using Aki-Utsu MLE, bootstrap confidence intervals, a test of b-value stability against Mc, and a table by period.
3. **Declustering** using two methods: Gardner-Knopoff (space-time windows) and Zaliapin-Ben-Zion (nearest-neighbor eta distance, with the threshold from GMM).
4. **Point-process tests** on mainshocks: dispersion index, Lilliefors, coefficient of variation, Kendall tau, and Ljung-Box.
5. Writes `catalog_stats.json` and `catalog_declustered.parquet`.

**`zones.py` (Phase 4: Seismic Zones)**

1. Converts lat/lon/depth into 3-D Cartesian coordinates (km).
2. HDBSCAN on mainshocks finds 9 zones; the remaining events are marked as noise.
3. Creates a profile for each zone: number of events, rate per year with Poisson intervals (Garwood), depth, and b-value.
4. Writes `catalog_zones.parquet`, `zones.json`, and `zones_map.html`.

**`features.py` (Phase 5.1: Forecast Panel)**

1. Creates an **active cells x month** panel with the number of mainshocks in each cell-month.
2. All features use **strict lags** (only information from before the target month): rolling-window counts, neighbor counts, and kernel-smoothed rates (bandwidths 1.0 / 1.5 / 2.0 / 3.0 degrees).
3. There are causality tests in `tests/` to make sure there is no time leakage.

**`models.py` (Phase 5.2: Models)**

1. `static`: average rate from the training data, kept constant.
2. `expanding`: growing average (with shrinkage) that also uses new data.
3. `smoothed`: expanding baseline with a spatial kernel; bandwidth and weights are selected using validation data.
4. `nb_glm`: negative binomial GLM (NB2); alpha is estimated using Cameron-Trivedi, with standard errors clustered by month.
5. `lightgbm`: LightGBM with a Poisson objective and early stopping.
6. `estimate_alpha` estimates overdispersion on validation data, then uses it for the test score.

**`evaluate.py` (Phase 5.3: Evaluation)**

1. Poisson deviance and negative binomial log-likelihood.
2. Randomized PIT with a KS test, and calibration by decile.
3. CSEP-style tests (N-test, L-test), plus monthly total interval coverage.
4. `paired_month_bootstrap`: compares models using monthly blocks and gives confidence intervals for claims such as "model A is better than B".

**`forecast.py` (Phase 5: Orchestration)**

1. Builds the panel, trains all models on the training data, selects hyperparameters using validation data, and evaluates them on the test data.
2. Trains again using all observed months, then predicts the next month.
3. Writes `forecast_results[_gk].json`, `forecast_eval[_gk].parquet`, `forecast_next[_gk].parquet`, and `models/lgbm[_gk].txt`.

### 6.3 Check Scripts (`scripts/`)

| File | Purpose |
|---|---|
| `phase3_check.py` | Prints Mc, b-value, declustering, and process test results |
| `phase4_check.py` | Prints HDBSCAN parameter search and zone profiles |
| `phase4_map.py` | Creates an interactive HTML map of clustered mainshocks |
| `phase4_regions.py` | Shows zone locations and which events were removed as noise |
| `phase5_check.py` | Prints the forecast evaluation table (`--target` zbz or gk) |

### 6.4 Dashboard (`dashboard/` and `streamlit_app.py`)

| File | Role |
|---|---|
| `streamlit_app.py` | Entry point; registers 6 pages using `st.navigation` |
| `dashboard/data.py` | Cached loader (key: file modification time), list of required files, and messages when files are missing |
| `dashboard/plots.py` | Plotly charts (maps, choropleths, calibration, and others); does not call Streamlit |
| `dashboard/ui.py` | Disclaimer, p-value formatting, tables, and notes |
| `views/overview.py` | Main numbers, event map, main findings (automatically created from bootstrap CI) |
| `views/catalog.py` | Catalog completeness, b-value, declustering, and process tests |
| `views/zones.py` | HDBSCAN zone map and profiles |
| `views/forecast.py` | Forecast map for each model, evaluation, and model details; default model is `expanding` |
| `views/live.py` | Latest earthquakes from the USGS feed (optional, internet required) |
| `views/methods.py` | Methodology, data quality, and limitations |

### 6.5 Tests (`tests/`)

All tests use synthetic data (`synth.py`, `synth_artifacts.py`), so they run without an internet connection and without running the pipeline.

| File | What It Tests |
|---|---|
| `test_smoke.py` | Configuration and basic imports |
| `test_ingest.py` | Window splitting and CSV merging |
| `test_clean.py` | Cleaning rules |
| `test_catalog_stats.py` | Mc, b-value, declustering, and process tests |
| `test_zones.py` | Clustering and zone profiles |
| `test_features.py` | Panel and feature causality (no leakage) |
| `test_models.py` | Forecast models and alpha estimation |
| `test_evaluate.py` | Metrics, PIT, calibration, CSEP tests, and bootstrap |
| `test_forecast.py` | End-to-end orchestration using synthetic data |
| `test_dashboard.py` | Streamlit pages using `AppTest` (headless) |

## 7. Main Findings

Results from real data (ZBZ target; exact numbers are available on the Forecast page):

- **No model beats the `expanding` baseline on the test data.** The smoothed version performs worse, the GLM is almost the same, and LightGBM performs worse with a bias of around +7%. For the GK target, `smoothed` is roughly equal.
- `expanding` beats `static` significantly (monthly block bootstrap): the continuously updated long-term rate is the best predictor in this catalog.
- Overdispersion: alpha is around 0.19 (ZBZ) and around 0 (GK).
- Monthly totals are well calibrated (95% interval coverage is around 0.93-0.98).
- Next-month estimate: around 55 mainshocks with M >= 4.5 across the whole study area.

Based on the criteria in Section 3, these results are reported as they are: model complexity does not improve prediction for this dataset.

## 8. Limitations

- The study area is a rectangular box, not a tectonic boundary.
- The catalog uses mixed magnitude types (mb and Mw) from a global catalog.
- Zone labels come from clustering the full 2010-present catalog (a small amount of look-ahead); the forecast panel uses only the majority zones from the training data.
- Poisson intervals for zone rates are a little too narrow; CSEP tests assume independent cells.
- Only active cells are predicted (around 98.6% of test events fall inside them).
- Map tiles need an internet connection.
- This is not an early warning system.
