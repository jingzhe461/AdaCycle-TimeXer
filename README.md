# AdaCycle-TimeXer

Experimental code, data, and completed results for BDG2 electricity load forecasting. Includes the main model, five baselines, three ablations, five training seeds, and the interpretability computations and results for Section 3.7/Fig.7 of the paper. The organization follows [FA-M2TN](https://github.com/shuhaochen618-svg/FA-M2TN), separating data processing, models, training/evaluation, and interpretation by function, with unified invocation through `run.py`. The repository contains 47 files, including 21 Python files.

This page directly presents the [five-seed experimental results](#experimental-results) and [interpretability analysis and SHAP Top-10 results](#interpretability-analysis).

## Obtaining the Code and Raw Data

Download the [current repository source](https://github.com/jingzhe461/AdaCycle-TimeXer) first (“Code → Download ZIP” or clone). The current version includes the unified entry point, all experimental results, 5 processed inputs, raw weather/building tables, and the interpretation results and frozen weights for the paper's representative case. Models can be run and interpretation results verified directly.

The **[full raw-data Release package experiments-v1.0.0](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/download/experiments-v1.0.0/AdaCycle-TimeXer_code_data_results.zip)** (approximately 140 MB, 38 files) remains available, together with its [SHA256 checksum file](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/download/experiments-v1.0.0/AdaCycle-TimeXer_code_data_results.zip.sha256). This is an archive of the older code, data, and results: its code still uses the old standalone script entry points and does not integrate the current interpretability module. To rebuild from the raw data, first download the current source, then extract `data/raw/electricity.csv` and `data/raw/electricity_cleaned.csv` from that Release package into the corresponding directory of the current project; these two electricity tables exceed 100 MiB and are not included directly in Git. The remaining data are already provided in the current repository, and `data/processed` in the Release is byte-for-byte identical to the current repository. Do not overwrite the current source with the old Release code.

The earlier [data archive datasets-v1.0.0](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/tag/datasets-v1.0.0) also remains available. [DATA_MANIFEST.csv](DATA_MANIFEST.csv) and [SHA256SUMS.txt](SHA256SUMS.txt) refer to that older data archive; [manifest.json](manifest.json) is authoritative for input and result verification in this experimental version. Data sources and attribution are listed in [DATA_SOURCES.md](DATA_SOURCES.md), and the original BDG2 license is in [BDG2-UPSTREAM-LICENSE.txt](BDG2-UPSTREAM-LICENSE.txt).

## Experimental Settings

| Item | Fixed setting |
| --- | --- |
| Sites | Fox, Rat |
| Historical window | 168 hours |
| Forecast horizons | 24, 48, 96, 168 hours |
| Training seeds | 42, 2024, 2025, 777, 1234 |
| Main experiments | AdaCycle-TimeXer, CycleNet, TimeXer, DAG, GCGNet, CrossLinear; 240 runs in total |
| Ablations | w/o-RCF, w/o-Cluster, StaticCycle; 120 runs in total |
| Epoch selection for the main model and ablations | Minimum validation peak-weighted Huber + explicit L2 |
| Epoch selection for the five baselines | Minimum validation total-load MAE |

## Directory Structure

The current Git repository contains 47 files, including 21 Python files. The training, preprocessing, and interpretation entry points are merged into `run.py`, the interpretability documentation is incorporated into this page, and the dedicated tests are merged into `tests/test_core.py`; numerical algorithms remain in separate modules. The two large electricity tables are obtained from the older Release above and are not counted among the 47 files. The tree below omits each package's `__init__.py`, `.gitattributes`, and the 4 existing files for data sources, licensing, and older checksums; details of the data files are provided in the “Data” section.

```text
AdaCycle-TimeXer/
├── run.py                    # Unified training/testing/summary, prepare-data, and explain entry point
├── adacycle/
│   ├── config.py             # Fixed experimental protocol and model parameters
│   ├── training.py           # Loss, early stopping, recovery, and numerical retries
│   ├── evaluation.py         # Testing frozen weights and per-seed summaries
│   ├── study.py              # Parallel scheduling, signatures, and freezing
│   ├── utils.py              # Batch caching, file operations, and verification
│   ├── interpretability.py   # Three-component decomposition, cycle coefficients, and grouped SHAP
│   ├── data/
│   │   ├── dataset.py        # Forecast-origin-safe input windows
│   │   └── preprocess.py     # Cleaning, features, clustering, and aggregation
│   └── models/
│       ├── adacycle.py        # Main model and three ablations
│       ├── baselines.py       # Unified adaptation of the five baselines
│       ├── layers.py          # Shared network layers
│       ├── cyclenet.py
│       ├── timexer.py
│       ├── dag.py
│       ├── gcgnet.py
│       └── crosslinear.py
├── data/
│   ├── raw/                  # Weather/building tables; two electricity tables obtained from the Release
│   └── processed/            # 5 processed files used in the formal experiments
├── results/
│   ├── test_metrics.csv      # 1680 rows of full-precision test metrics
│   ├── run_summary.csv       # Training summaries and signatures for 360 runs
│   └── interpretability/
│       ├── manifest.json     # Index, sources, and file hashes for 40 interpretation tasks
│       └── Fox/H24/seed42/
│           ├── best.pt                   # Original frozen weights for the paper's representative case, about 2 MB
│           ├── decomposition.csv         # Three components, forecasts, and observations over 240 hours
│           ├── cycle_prototypes.csv      # Two standardized 24-hour cycle prototypes
│           ├── cycle_coefficients.csv    # Alpha and gamma for 240 hours × 4 clusters
│           ├── grouped_shap.csv          # 6048 attribution rows and Monte Carlo standard errors
│           └── grouped_ranking.csv       # Mean absolute contributions for 21 groups
├── tests/test_core.py        # Core experiment and interpretability checks
├── manifest.json             # Raw/processed data hashes, baseline sources, and result verification
├── requirements.txt
├── THIRD_PARTY_LICENSES.txt
├── .gitignore
└── README.md
```

## Installation

Linux/macOS are supported; Python 3.11 or 3.12 is recommended. The original experimental environment used Python 3.12.3, PyTorch 2.8.0+cu128, NumPy 1.26.4, Pandas 2.2.3, and scikit-learn 1.4.2. The CUDA build must match the local driver; use WSL2 on Windows. Training, evaluation, preprocessing, and interpretation share `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Running

Inspect the plan only, or verify the inputs of the completed experiments:

```bash
python run.py --stage plan --suite all
python run.py --stage check-data
```

The unified script supports the full 360 runs, 240 model-comparison runs, and 120 ablation runs, using separate output directories:

```bash
python run.py --stage all --suite all --output ./outputs/all --device cuda
python run.py --stage all --suite comparison --output ./outputs/comparison --device cuda
python run.py --stage all --suite ablations --output ./outputs/ablations --device cuda
```

Train a single configuration, then test it separately:

```bash
python run.py --stage train --sites Fox --horizons 24 --seeds 42 \
  --models AdaCycle-TimeXer \
  --output ./outputs/fox24_seed42 --device cuda
python run.py --stage test \
  --output ./outputs/fox24_seed42 --device cuda
```

The bundled `data/processed` is read by default, without additional data-path configuration; pass `--data-root` to use another data directory. Defaults are `--workers 1 --threads 2 --cache gpu`; increase the worker count when GPU memory permits, or use `--cache off` if there is insufficient memory for caching. When `study_plan.json` already exists, omitting the scope arguments loads the original plan. All training in the selected plan is completed and frozen before testing; completion markers and file hashes are used to verify signatures, skip completed tasks, and resume interrupted training.

Keep the environment, thread count, device, and cache settings the same for training and testing. Use a new output directory after changing code, inputs, or parameters. The modules and signatures in this package have been reorganized and do not directly continue the source signatures from the old server directories.

New run artifacts are written to `outputs/` by default. Per-seed CSVs are generated after testing; they can also be exported again with `--stage summary` using the same `--data-root` and `--output`. `results/` holds the existing experimental results published with the package.

## Data

The older full Release package contains the original BDG2 electricity, weather, building information, and upstream-cleaned electricity tables required by this project, together with the processed Fox/Rat sequences used in the formal experiments. The current Git repository directly provides 5 processed files and the raw weather/building tables; the two electricity tables must be obtained from the Release. All 9 data files were copied directly from existing data and experimental archives without repeating cleaning. The two formal-experiment result CSVs retain their original bytes; complete metrics and training summaries are stored in `results/`. For the paper's Fox/H24/seed42 representative case, the current version additionally provides the frozen weights and 5 interpretation CSVs; other trained weights and the complete pointwise prediction arrays are not bundled.

```text
data/
├── raw/
│   ├── electricity.csv         # Electricity table without upstream cleaning (full Release package)
│   ├── electricity_cleaned.csv # Upstream electricity table actually read by preprocessing (full Release package)
│   ├── weather.csv             # Raw weather table
│   └── metadata.csv            # Building, meter, and site information
└── processed/
    ├── cleaning_rules.json     # Completed cleaning rules, raw input hashes, and records
    ├── Fox/
    │   ├── hourly.csv          # Hourly Fox cluster loads, total load, and weather
    │   └── unreleased_interpolation.npz # Forecast-origin interpolation corrections
    └── Rat/
        ├── hourly.csv          # Hourly Rat cluster loads, total load, and weather
        └── unreleased_interpolation.npz # Forecast-origin interpolation corrections
```

Although `electricity_cleaned.csv` contains “cleaned” in its name, it is still an upstream input to this project's preprocessing and therefore belongs in `data/raw`; `data/processed` contains the formal experimental inputs after this project's cleaning, clustering, and aggregation. `electricity.csv` retains the more original electricity records and does not replace `electricity_cleaned.csv`, which is read by the established pipeline.

Starting at 2016-01-01 00:00, each site contains 17,544 continuous local hours, without time-zone conversion. Training/validation/test lengths are 12,240/1,752/3,552; validation and test target windows lie entirely within their respective splits, while histories may extend into the preceding split.

`hourly.csv` is indexed by `timestamp` and requires the columns `C1,C2,C3,C4,load_kWh,airTemperature,dewTemperature,windSpeed,cloudCoverage,seaLvlPressure`. The four clusters must sum to the total, loads must be nonnegative, and required values must be finite.

`unreleased_interpolation.npz` contains `columns` and `delta`; the latter has shape `[17544, 3, number of columns]` and corrects two-sided interpolation that would not yet have been available in the last 3 historical hours at each forecast origin, covering both load and weather columns. This file is part of the original experimental input and must not be omitted or replaced with an all-zero array; see `adacycle.data.dataset.Data.batch` and `adacycle.data.preprocess.unresolved_delta` for the direction and indexing.

Standardization, historical statistics, and peak thresholds are fitted on the training period; all model seeds use the same K=4 cluster labels. In `manifest.json`, the `inputs` field records the 5 formal processed inputs' SHA256 hashes, and `raw_data` records the 4 raw source files' SHA256 hashes, sizes, and purposes. The hashes of the 3 inputs actually used by preprocessing also match the records in `data/processed/cleaning_rules.json`.

`cleaning_rules.json` is an original experimental archive file and retains records for historical Panama data; this package's Fox/Rat experiments and preprocessing do not depend on those data, so the corresponding `continuous dataset.csv` is not included.

### Rebuilding from Raw BDG2 Data

First follow “Obtaining the Code and Raw Data” to add the two electricity tables from the Release to `data/raw` in the current source; the required `electricity_cleaned.csv`, `weather.csv`, and `metadata.csv` will then be complete. Retain all buildings for training-period clustering; do not first subset Fox/Rat and refit K-means. The existing `data/processed` can be used to run models directly; run the following command only when preprocessing needs to be rebuilt, and write to a new directory:

```bash
python run.py prepare-data --raw-root ./data/raw \
  --output ./outputs/rebuilt_processed --workers 4
```

The entry point retains the Pandas numerical path: missing-value handling, faulty-meter screening, rolling STL outlier repair, training-period 10-dimensional behavioral features and 24-hour shape features, K-means++, and forecast-origin interpolation corrections. The output must be a new directory.

Candidate cluster counts K range from 2 to 8, with the selection constraint K>3; clustering initialization seeds are 42/2024/2025/2026/777, and labels are taken from 42. Here, 2026 is used only for the established clustering diagnostics and differs from the five model training seeds. The four cluster labels represent behavioral groups, not four pure building-use categories. If upstream data, package versions, or serialization metadata change during rebuilding, record the input differences and use a separate results directory.

## Models and Training Protocol

Main model: historical residual patch encoding, a dynamic cycle branch, weather/calendar exogenous attention, and cluster-feature fusion; the forecast is the sum of the future dynamic cycle and residual. D=128, 8 heads, 2 layers, patch24, dropout0.1, condition dimension 32, with no added per-token FFN.

Main model and three ablations: AdamW, LR=5e-4, weight_decay=1e-4, explicit L2=1e-4, batch128, at most 50 epochs, patience8, and a cosine learning-rate schedule; the additional peak weight is 0.5. Peak thresholds come from each target's training-period 90% quantile. The validation objective is weighted by sample count (including the final partial batch), with L2 counted once. Both explicit L2 and AdamW decay are retained.

| Baseline | LR | batch | Maximum epochs / patience | Schedule |
| --- | ---: | ---: | --- | --- |
| CycleNet | 5e-3 | 64 multichannel origins | 30 / 5 | cycle_type3, 0.8 |
| TimeXer | 1e-4 | 4 target windows | 10 / 3 | type1 |
| DAG | 1e-3 | 64 target windows | 50 / 5 | type3, 0.9 |
| GCGNet | 1e-4 | 32 target windows | 50 / 5 | type3, 0.9 |
| CrossLinear | 1e-3 | 8 target windows | 10 / 3 | type1 |

The baselines use Adam and their respective losses/normalization. GCGNet additionally retains the engineering stability rules used in the completed experiments: a gradient limit of 100 and FP64 fallback when the norm of finite gradients overflows; only on FloatingPointError is one retry made from the same seed's initial state at LR/10, retaining all failure records and using the first attempt that completes with valid numerics. These are interventions in this project, not native upstream settings.

Three ablations: w/o-RCF removes the dynamic cycle; w/o-Cluster directly predicts the total and removes the cluster embedding/fusion branch; StaticCycle uses a learnable 168-hour static cycle.

The main model, three ablations, DAG, and GCGNet use measured weather at the target time (oracle); TimeXer and CrossLinear use historical weather/calendar inputs, while CycleNet uses historical load and cycle information. Future load is used only as a training label or evaluation target.

## Interpretability Analysis

The explanation computations corresponding to Section 3.7 and Fig. 7 of the manuscript have been integrated into the current project. The representative case is **Fox, H=24 h, model training seed 42**: the [case directory](results/interpretability/Fox/H24/seed42) provides the original frozen checkpoint [best.pt](results/interpretability/Fox/H24/seed42/best.pt) (approximately 2 MB) and the 5 CSV files listed below, for a total of 6 files. The computation code is in [adacycle/interpretability.py](adacycle/interpretability.py). It reuses the core model, data loader, and 5 processed input files, and only reads frozen weights without retraining or selecting weights. This version retains the explanation computations and results but does not include plotting code.

### Four Analyses and Result Files

| Manuscript analysis | Computation functions and methods | Result CSV |
| --- | --- | --- |
| Fig. 7(a): Three-component decomposition | `decomposition_window()`, `decomposition_tables()`; separate calendar base, modulation, and residual | [decomposition.csv](results/interpretability/Fox/H24/seed42/decomposition.csv): components, forecasts, and observed load over 240 consecutive hours |
| Fig. 7(b): Dual cycle prototypes | `decomposition_tables()`; read the two trained standardized cycle prototypes | [cycle_prototypes.csv](results/interpretability/Fox/H24/seed42/cycle_prototypes.csv): two 24-hour prototypes |
| Fig. 7(c): Calendar gate and amplitude coefficients | `decomposition_tables()`; export alpha and gamma for each target time and cluster | [cycle_coefficients.csv](results/interpretability/Fox/H24/seed42/cycle_coefficients.csv): 240 hours × 4 clusters, totaling 960 rows |
| Fig. 7(d): Grouped SHAP and importance | `ForecastAdapter`, `permutation_shap()`, `grouped_shap_tables()`; Permutation SHAP with 21 groups | [grouped_shap.csv](results/interpretability/Fox/H24/seed42/grouped_shap.csv): 6048 rows of contributions and standard errors; [grouped_ranking.csv](results/interpretability/Fox/H24/seed42/grouped_ranking.csv): mean absolute contributions for 21 groups |

The 4 CSV files containing the decomposition, prototypes, coefficients, and ranking preserve the original file bytes. `grouped_shap.csv` is filtered from the original `grouped_and_temporal_SHAP.csv` using `scheme=grouped`, `sample_type=uniform`, and `reference_quantile=0.5`, preserving the original string in every selected field. Sources, transformations, and hashes are recorded in the [explanation result manifest](results/interpretability/manifest.json).

### Original SHAP Top-10 Results

The table below directly lists the top 10 of the 21 groups in the above `grouped_ranking.csv`, sorted by `mean_abs_contribution` in descending order and preserving the original numerical precision of the CSV. Each value is the mean absolute contribution over 12 test origins × 24 forecast steps, in kWh, and describes only this representative checkpoint.

| Rank | Feature group (original CSV name) | mean_abs_contribution (kWh) |
| ---: | --- | ---: |
| 1 | Past load day -1 | 1554.2494667900933 |
| 2 | Weekday and weekend | 754.1543521881104 |
| 3 | Future airTemperature | 404.95314174228247 |
| 4 | Historical airTemperature | 350.56960995992023 |
| 5 | Past load day -2 | 250.48142645094129 |
| 6 | Past load day -5 | 135.1273521847195 |
| 7 | Past load day -3 | 123.76748614841037 |
| 8 | Past load day -7 | 122.60042190551758 |
| 9 | Past load day -6 | 94.41258218553331 |
| 10 | Past load day -4 | 83.91455756293402 |

### Verification and Computation

The explanation entry point is `python run.py explain`, which provides three stages: `verify`, `plan`, and `compute`. It uses the already installed dependencies in `requirements.txt`:

```bash
# Verify the 5 processed inputs, the paper case's 5 CSV files, and the bundled checkpoint
python run.py explain --stage verify

# View the index of all 40 completed main-model explanation cases without starting computation
python run.py explain --stage plan

# Default: Fox/H24/seed42; read the bundled best.pt and write to a new directory
python run.py explain --stage compute \
  --output ./outputs/xai_recomputed --device cpu

# Verify the newly computed results and their completion record
python run.py explain --stage verify --xai-root ./outputs/xai_recomputed
```

The 5 newly generated CSV files are saved under `outputs/xai_recomputed/Fox/H24/seed42/`, together with `numerical_checks.json` and a `complete.json` containing file hashes and method settings. Existing task output directories cannot be overwritten. `--data-root` can specify processed inputs of the same version; `--device` supports `cpu`, `cuda`, and `auto`; and `--threads` defaults to 2. Computation uses the CPU by default.

### Mathematical and Data Conventions

**Three-component decomposition.** The consecutive ten-day window is selected using only the calendar and observed temperature, not model errors. The manuscript case spans 2017-08-31 00:00 to 2017-09-09 23:00, concatenating the first 24 steps of forecasts issued at 00:00 each day. During inverse standardization, the training mean is allocated only to the calendar base, while modulation and residual are multiplied only by the training standard deviation. After summing across the four clusters, `forecast = base + modulation + residual` holds. Load values in the CSV are in kWh; Fig. 7(a) of the manuscript uses MWh.

**Prototypes and coefficients.** The prototypes retain their standardized values. The workday/off-day interpretation of prototypes 0/1 applies only to the manuscript's representative checkpoint and is not automatically extended to other checkpoints. Fig. 7(c) takes the arithmetic mean of alpha and gamma separately across the four clusters at each target time; the calendar gate alpha is shared across clusters. The original `cycle_coefficients.csv` **has no beta column**. Beta participates in the internal modulation computation but is not exported as a separate column.

**SHAP reference window.** Training origins with the same clock hour as the explained origin are first selected. The real window at the zero-based index `round((N-1)*0.5)` in chronological order is then used. This reference is **the middle chronological training window at the same clock hour, not a feature-wise median**. The manuscript's wording “training-set same-hour medians” differs from this implementation; the algorithm described here and the code should be used when checking the results.

**Grouping and sampling.** The 21 non-overlapping feature groups comprise 7 historical load days, 10 groups covering historical/future windows for 5 weather variables, and 4 calendar groups. The 12 uniformly spaced test origins and the ten-day decomposition display window are two separate samples. Each origin uses 16 random permutations, with the permutation seed fixed at 42 independently of the model training seed; the coalition evaluation batch size is fixed at 32. The manuscript case contains `12 × 24 × 21 = 6048` attribution rows, with 288 forecast steps per group. The explained output is the sum of the four clusters' physical load predictions. Contributions and Monte Carlo standard errors are both in kWh; the standard errors reflect permutation estimation error, not variability across the five model training seeds.

After raw inputs are replaced, thermal features and historical load statistics are recomputed; the pre-window EMA state, cluster identity, and time indices remain fixed. Future load cells are not explanation features. The model retains the observed future weather used in the formal experiments, i.e., the oracle/known-weather setting. Decomposition and SHAP diagnose a fixed model and do not establish causal effects of weather or calendar variables on actual electricity consumption.

### Index of 40 Cases and Numerical Verification

The original archive has been checked item by item for **40 frozen checkpoints and 200 corresponding CSV files**, covering Fox/Rat × 4 horizons (24/48/96/168) × 5 training seeds (42/2024/2025/777/1234). The [explanation result manifest](results/interpretability/manifest.json) retains the source and hash index for all 40 cases. The current repository includes only the 6 files for the manuscript's representative case; the results and weights for the other 39 cases remain in the original archive. All 40 cases concern explanations of the full main model and do not include baseline or ablation explanation results.

Other completed cases can be recomputed by supplying the original `best.pt` whose hash matches the index, for example:

```bash
python run.py explain --stage compute \
  --site Rat --horizon 168 --seed 1234 \
  --checkpoint ./checkpoints/Rat/H168/seed1234/best.pt \
  --output ./outputs/xai_rat168_seed1234 --device cuda

python run.py explain --stage verify \
  --site Rat --horizon 168 --seed 1234 \
  --xai-root ./outputs/xai_rat168_seed1234
```

SHAP uses all forecast steps of the selected horizon; the ten-day decomposition still concatenates the first 24 steps from each daily forecast origin. Weights and processed inputs must pass the hash checks in the original records.

All 12 origins of the manuscript case have been fully verified: compared with the original archived SHAP results, CPU recomputation has a maximum absolute difference of 0.001709 kWh for an individual contribution and a maximum difference of 0.000138 kWh for group mean absolute contributions, with identical Top-10 rankings. The maximum difference in decomposition forecasts is 0.003 kWh, and the prototype values are identical. Different devices and numerical libraries may produce small floating-point differences. The original experiment CSV files provided with the repository have not been replaced by recomputed values; the files and their hashes define the original values. IG, temporal-group/peak SHAP, and attention heatmaps that were not used in the manuscript are not included in this version.

## Experimental Results

The following are the completed formal test results from November 2026. All five seeds are reported individually, without averaging or selecting the best seed. **Each cell reports total-load MAE / RMSE (kWh), rounded to two decimals for display only; lower is better.** The full-model entries in the ablation tables reuse the main-experiment results for the same seed.

- [test_metrics.csv](results/test_metrics.csv): 1680 rows preserving full-precision MAE, RMSE, standardized errors, MAPE, NMAE, and Peak_MAE for total load and individual targets.
- [run_summary.csv](results/run_summary.csv): 360 rows recording the best epoch, validation selection metric, actual learning rate, numerical retry count, provenance, and signatures.
- The `results` field in [manifest.json](manifest.json): original experiment sources, verification scope, and hashes of both result files.

Metrics are computed over all forecast origins and leads; test windows may overlap. Peak_MAE uses the test partition's own 90th percentile, MAPE excludes zero denominators, and NMAE is normalized by the range of test target values. The w/o-ExoAtt ablation and experiments added on December 4 are outside the release scope. The manuscript's interpretability computation and representative results are included in the current version, as described above. This reorganization does not rerun the formal experiments; the bundled metrics retain the original records.

<details>
<summary>Seed 42: Main Experiments and Three Ablations</summary>

### Main Experiments: Full Model and Five Baselines

| Site / Horizon | AdaCycle-TimeXer | CycleNet | TimeXer | DAG | GCGNet | CrossLinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fox / 24h | 313.61 / 501.40 | 383.46 / 640.09 | 409.98 / 643.29 | 324.51 / 516.22 | 347.46 / 533.25 | 313.98 / 478.17 |
| Fox / 48h | 346.36 / 549.49 | 436.99 / 721.48 | 480.69 / 739.80 | 388.19 / 608.90 | 355.54 / 545.50 | 367.83 / 569.01 |
| Fox / 96h | 385.49 / 603.82 | 496.43 / 800.36 | 556.31 / 839.27 | 460.34 / 713.78 | 470.48 / 695.30 | 453.08 / 720.43 |
| Fox / 168h | 430.53 / 648.54 | 541.80 / 848.52 | 593.48 / 854.58 | 505.65 / 796.02 | 482.66 / 725.99 | 500.84 / 790.72 |
| Rat / 24h | 897.36 / 1201.14 | 1085.94 / 1522.37 | 1184.68 / 1608.70 | 1001.89 / 1392.30 | 1018.13 / 1379.12 | 1023.75 / 1399.84 |
| Rat / 48h | 1055.46 / 1411.69 | 1400.48 / 1914.21 | 1480.96 / 2009.40 | 1372.36 / 1844.14 | 1189.18 / 1676.09 | 1378.51 / 1887.86 |
| Rat / 96h | 1153.76 / 1558.54 | 1765.47 / 2352.83 | 1900.34 / 2551.14 | 1758.38 / 2345.37 | 1571.22 / 2112.52 | 1817.55 / 2447.71 |
| Rat / 168h | 1266.81 / 1718.94 | 2078.31 / 2755.78 | 2298.46 / 3071.35 | 2030.32 / 2715.50 | 2163.08 / 2831.29 | 2113.98 / 2855.69 |

### Three Ablations

| Site / Horizon | AdaCycle-TimeXer | AdaCycle-w/o-RCF | AdaCycle-w/o-Cluster | AdaCycle-StaticCycle |
| --- | ---: | ---: | ---: | ---: |
| Fox / 24h | 313.61 / 501.40 | 385.75 / 625.07 | 359.66 / 574.17 | 379.91 / 620.08 |
| Fox / 48h | 346.36 / 549.49 | 452.60 / 722.73 | 401.29 / 634.57 | 447.23 / 712.74 |
| Fox / 96h | 385.49 / 603.82 | 524.25 / 828.00 | 426.36 / 665.78 | 548.45 / 856.64 |
| Fox / 168h | 430.53 / 648.54 | 584.32 / 863.01 | 483.39 / 737.02 | 576.86 / 873.56 |
| Rat / 24h | 897.36 / 1201.14 | 1298.36 / 1779.26 | 1191.53 / 1625.10 | 1206.25 / 1673.43 |
| Rat / 48h | 1055.46 / 1411.69 | 1548.72 / 2127.36 | 1498.16 / 2021.61 | 1493.16 / 2034.49 |
| Rat / 96h | 1153.76 / 1558.54 | 1838.04 / 2471.65 | 1838.80 / 2366.92 | 1869.76 / 2528.71 |
| Rat / 168h | 1266.81 / 1718.94 | 2144.81 / 2937.43 | 2152.59 / 2772.33 | 2034.22 / 2754.13 |

</details>

<details>
<summary>Seed 2024: Main Experiments and Three Ablations</summary>

### Main Experiments: Full Model and Five Baselines

| Site / Horizon | AdaCycle-TimeXer | CycleNet | TimeXer | DAG | GCGNet | CrossLinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fox / 24h | 314.43 / 495.95 | 377.76 / 634.85 | 401.94 / 625.34 | 325.80 / 520.92 | 331.97 / 527.63 | 313.28 / 477.68 |
| Fox / 48h | 350.35 / 553.78 | 434.57 / 718.86 | 468.02 / 737.02 | 395.65 / 624.23 | 417.23 / 632.90 | 364.86 / 563.97 |
| Fox / 96h | 398.36 / 619.26 | 496.54 / 800.06 | 549.45 / 832.67 | 446.76 / 697.86 | 477.35 / 714.80 | 448.32 / 712.91 |
| Fox / 168h | 451.73 / 659.72 | 540.55 / 845.73 | 593.02 / 857.22 | 516.75 / 802.61 | 489.68 / 746.42 | 502.66 / 789.41 |
| Rat / 24h | 972.47 / 1411.91 | 1092.98 / 1535.15 | 1145.34 / 1571.15 | 1016.41 / 1384.05 | 964.43 / 1318.03 | 1041.80 / 1424.29 |
| Rat / 48h | 1159.62 / 1657.97 | 1406.67 / 1925.97 | 1499.27 / 2052.83 | 1422.20 / 1908.47 | 1243.83 / 1723.93 | 1371.78 / 1887.02 |
| Rat / 96h | 1476.35 / 2019.64 | 1784.64 / 2376.62 | 1886.39 / 2528.09 | 1734.05 / 2295.89 | 1842.88 / 2427.26 | 1868.15 / 2533.45 |
| Rat / 168h | 1197.72 / 1617.39 | 2088.11 / 2768.26 | 2351.04 / 3138.59 | 2215.24 / 2868.20 | 2051.89 / 2735.76 | 2160.54 / 2949.98 |

### Three Ablations

| Site / Horizon | AdaCycle-TimeXer | AdaCycle-w/o-RCF | AdaCycle-w/o-Cluster | AdaCycle-StaticCycle |
| --- | ---: | ---: | ---: | ---: |
| Fox / 24h | 314.43 / 495.95 | 390.46 / 631.49 | 348.73 / 546.01 | 378.14 / 622.16 |
| Fox / 48h | 350.35 / 553.78 | 458.96 / 732.87 | 391.82 / 622.55 | 444.36 / 722.51 |
| Fox / 96h | 398.36 / 619.26 | 508.39 / 813.55 | 425.89 / 673.49 | 509.30 / 804.52 |
| Fox / 168h | 451.73 / 659.72 | 580.86 / 859.91 | 478.13 / 717.33 | 584.33 / 860.96 |
| Rat / 24h | 972.47 / 1411.91 | 1261.91 / 1738.21 | 1135.43 / 1565.37 | 1200.46 / 1624.42 |
| Rat / 48h | 1159.62 / 1657.97 | 1537.93 / 2096.44 | 1517.13 / 2030.59 | 1511.76 / 2007.42 |
| Rat / 96h | 1476.35 / 2019.64 | 1688.55 / 2311.10 | 2034.97 / 2622.52 | 1682.52 / 2300.10 |
| Rat / 168h | 1197.72 / 1617.39 | 1923.50 / 2618.13 | 1898.93 / 2409.83 | 1929.04 / 2592.08 |

</details>

<details>
<summary>Seed 2025: Main Experiments and Three Ablations</summary>

### Main Experiments: Full Model and Five Baselines

| Site / Horizon | AdaCycle-TimeXer | CycleNet | TimeXer | DAG | GCGNet | CrossLinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fox / 24h | 316.02 / 501.01 | 380.44 / 638.01 | 399.11 / 615.60 | 334.35 / 525.29 | 334.68 / 517.73 | 314.79 / 478.58 |
| Fox / 48h | 363.00 / 581.81 | 434.85 / 718.33 | 479.82 / 743.12 | 373.99 / 590.35 | 382.73 / 582.05 | 366.40 / 566.24 |
| Fox / 96h | 410.66 / 651.96 | 495.69 / 800.00 | 546.83 / 818.52 | 465.98 / 737.00 | 498.59 / 766.10 | 456.13 / 727.07 |
| Fox / 168h | 500.02 / 724.37 | 536.16 / 841.52 | 591.36 / 849.23 | 509.69 / 793.98 | 481.99 / 716.95 | 499.77 / 781.52 |
| Rat / 24h | 846.14 / 1136.35 | 1085.36 / 1522.42 | 1163.11 / 1617.76 | 1041.33 / 1410.59 | 1008.91 / 1369.38 | 1021.24 / 1395.87 |
| Rat / 48h | 1014.79 / 1362.68 | 1398.26 / 1909.65 | 1493.54 / 2042.27 | 1348.68 / 1815.04 | 1246.74 / 1719.35 | 1369.97 / 1872.12 |
| Rat / 96h | 1173.66 / 1589.61 | 1758.88 / 2341.90 | 1869.92 / 2498.31 | 1856.43 / 2401.22 | 1696.92 / 2261.64 | 1816.96 / 2457.15 |
| Rat / 168h | 1285.18 / 1719.18 | 2084.87 / 2769.69 | 2308.44 / 3085.19 | 2173.53 / 2883.02 | 1856.67 / 2476.57 | 2138.89 / 2927.68 |

### Three Ablations

| Site / Horizon | AdaCycle-TimeXer | AdaCycle-w/o-RCF | AdaCycle-w/o-Cluster | AdaCycle-StaticCycle |
| --- | ---: | ---: | ---: | ---: |
| Fox / 24h | 316.02 / 501.01 | 378.62 / 611.59 | 361.83 / 588.95 | 376.17 / 609.61 |
| Fox / 48h | 363.00 / 581.81 | 453.17 / 731.05 | 418.49 / 684.37 | 438.07 / 715.96 |
| Fox / 96h | 410.66 / 651.96 | 517.36 / 825.84 | 428.86 / 666.49 | 536.25 / 842.39 |
| Fox / 168h | 500.02 / 724.37 | 594.66 / 891.93 | 472.27 / 708.53 | 559.05 / 855.48 |
| Rat / 24h | 846.14 / 1136.35 | 1203.07 / 1650.80 | 1199.84 / 1691.47 | 1188.10 / 1635.47 |
| Rat / 48h | 1014.79 / 1362.68 | 1468.81 / 2012.11 | 1456.88 / 2006.75 | 1541.22 / 2101.14 |
| Rat / 96h | 1173.66 / 1589.61 | 1767.91 / 2418.92 | 1854.28 / 2345.58 | 1791.63 / 2507.83 |
| Rat / 168h | 1285.18 / 1719.18 | 1811.80 / 2472.70 | 1461.77 / 1923.89 | 1775.94 / 2460.76 |

</details>

<details>
<summary>Seed 777: Main Experiments and Three Ablations</summary>

### Main Experiments: Full Model and Five Baselines

| Site / Horizon | AdaCycle-TimeXer | CycleNet | TimeXer | DAG | GCGNet | CrossLinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fox / 24h | 324.06 / 512.90 | 376.78 / 634.14 | 401.83 / 625.68 | 331.78 / 529.78 | 318.42 / 513.41 | 312.53 / 474.74 |
| Fox / 48h | 351.04 / 557.07 | 440.42 / 725.50 | 484.72 / 743.54 | 382.03 / 604.38 | 357.50 / 556.49 | 367.71 / 570.47 |
| Fox / 96h | 394.60 / 621.59 | 494.28 / 797.42 | 558.95 / 839.83 | 460.84 / 727.61 | 474.73 / 703.40 | 448.59 / 714.11 |
| Fox / 168h | 473.56 / 681.94 | 537.89 / 843.30 | 598.22 / 863.33 | 505.16 / 802.79 | 674.25 / 948.04 | 506.84 / 793.89 |
| Rat / 24h | 869.20 / 1173.34 | 1098.69 / 1537.95 | 1175.84 / 1610.04 | 1013.35 / 1377.95 | 979.58 / 1344.83 | 1062.32 / 1433.17 |
| Rat / 48h | 1041.85 / 1398.63 | 1421.73 / 1938.16 | 1467.11 / 1978.92 | 1284.11 / 1752.95 | 1301.24 / 1756.48 | 1368.39 / 1876.93 |
| Rat / 96h | 1135.89 / 1535.24 | 1767.29 / 2353.48 | 1927.91 / 2538.64 | 1799.11 / 2390.88 | 1631.58 / 2196.68 | 1843.91 / 2455.79 |
| Rat / 168h | 1295.16 / 1733.24 | 2076.80 / 2755.80 | 2292.28 / 3037.56 | 2112.62 / 2770.57 | 2150.87 / 2848.19 | 2117.78 / 2883.06 |

### Three Ablations

| Site / Horizon | AdaCycle-TimeXer | AdaCycle-w/o-RCF | AdaCycle-w/o-Cluster | AdaCycle-StaticCycle |
| --- | ---: | ---: | ---: | ---: |
| Fox / 24h | 324.06 / 512.90 | 382.74 / 623.25 | 345.64 / 546.62 | 373.83 / 612.36 |
| Fox / 48h | 351.04 / 557.07 | 454.15 / 725.04 | 398.75 / 637.89 | 446.96 / 723.90 |
| Fox / 96h | 394.60 / 621.59 | 530.44 / 830.76 | 432.91 / 672.38 | 541.34 / 861.52 |
| Fox / 168h | 473.56 / 681.94 | 575.23 / 871.11 | 471.51 / 709.75 | 590.76 / 881.83 |
| Rat / 24h | 869.20 / 1173.34 | 1159.34 / 1592.93 | 1203.83 / 1661.12 | 1166.55 / 1603.82 |
| Rat / 48h | 1041.85 / 1398.63 | 1512.85 / 2039.74 | 1691.25 / 2299.57 | 1495.27 / 2020.62 |
| Rat / 96h | 1135.89 / 1535.24 | 1701.50 / 2260.31 | 1811.11 / 2373.90 | 1771.34 / 2337.71 |
| Rat / 168h | 1295.16 / 1733.24 | 1915.25 / 2636.77 | 2115.81 / 2625.56 | 1890.64 / 2608.12 |

</details>

<details>
<summary>Seed 1234: Main Experiments and Three Ablations</summary>

### Main Experiments: Full Model and Five Baselines

| Site / Horizon | AdaCycle-TimeXer | CycleNet | TimeXer | DAG | GCGNet | CrossLinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fox / 24h | 314.26 / 500.43 | 376.82 / 634.15 | 390.69 / 613.39 | 324.86 / 514.86 | 314.29 / 494.03 | 312.09 / 475.62 |
| Fox / 48h | 342.53 / 545.48 | 437.71 / 719.43 | 472.75 / 741.65 | 374.37 / 589.79 | 377.33 / 578.26 | 367.23 / 567.23 |
| Fox / 96h | 402.46 / 638.78 | 497.97 / 802.27 | 551.09 / 829.45 | 454.63 / 708.90 | 451.20 / 686.74 | 448.98 / 719.41 |
| Fox / 168h | 517.26 / 734.76 | 537.37 / 843.23 | 593.62 / 853.56 | 518.31 / 812.37 | 517.10 / 745.94 | 519.54 / 808.82 |
| Rat / 24h | 869.98 / 1169.15 | 1080.89 / 1513.44 | 1177.83 / 1600.58 | 1039.86 / 1412.23 | 940.91 / 1283.24 | 1018.73 / 1396.96 |
| Rat / 48h | 1054.62 / 1410.21 | 1390.38 / 1904.01 | 1484.39 / 2003.08 | 1301.02 / 1747.19 | 1364.43 / 1838.63 | 1386.96 / 1896.68 |
| Rat / 96h | 1084.77 / 1470.32 | 1764.94 / 2353.79 | 1878.18 / 2503.72 | 1720.86 / 2332.23 | 1730.32 / 2350.90 | 1810.84 / 2443.83 |
| Rat / 168h | 1364.00 / 1835.16 | 2070.98 / 2752.26 | 2344.24 / 3146.44 | 2125.17 / 2794.11 | 2193.31 / 2870.92 | 2138.04 / 2879.30 |

### Three Ablations

| Site / Horizon | AdaCycle-TimeXer | AdaCycle-w/o-RCF | AdaCycle-w/o-Cluster | AdaCycle-StaticCycle |
| --- | ---: | ---: | ---: | ---: |
| Fox / 24h | 314.26 / 500.43 | 382.28 / 612.47 | 346.99 / 562.57 | 373.51 / 610.39 |
| Fox / 48h | 342.53 / 545.48 | 451.80 / 735.13 | 392.70 / 644.89 | 439.29 / 717.24 |
| Fox / 96h | 402.46 / 638.78 | 537.26 / 849.11 | 460.80 / 725.73 | 526.63 / 838.40 |
| Fox / 168h | 517.26 / 734.76 | 587.09 / 888.25 | 484.00 / 739.17 | 587.65 / 874.28 |
| Rat / 24h | 869.98 / 1169.15 | 1248.82 / 1729.11 | 1032.27 / 1395.39 | 1205.87 / 1648.14 |
| Rat / 48h | 1054.62 / 1410.21 | 1525.45 / 2118.77 | 1447.96 / 1971.84 | 1512.03 / 2062.38 |
| Rat / 96h | 1084.77 / 1470.32 | 1693.13 / 2298.58 | 1866.73 / 2411.60 | 1778.95 / 2464.43 |
| Rat / 168h | 1364.00 / 1835.16 | 1932.90 / 2620.86 | 1668.80 / 2169.98 | 1993.02 / 2706.04 |

</details>

## Sources and Consolidation

The code uses the final configurations of the completed experiments. Experiment protocols and fixed parameters, baseline adapters, data cleaning and preprocessing, testing and summarization, and batching and file utilities have each been consolidated. Each baseline is organized into one module, with shared network layers in `models/layers.py`. Training losses, validation-based early stopping, numerical retries, and temporal input boundaries are part of the experiment definition and retain their complete implementations.

The directory structure and README result presentation follow [FA-M2TN](https://github.com/shuhaochen618-svg/FA-M2TN). Model implementations come from this project and the pinned baseline versions below. Full commits, parameter scripts, and historical source hashes are recorded in the `baselines` field of `manifest.json`. Historical hashes identify the original sources; the reorganized module paths are shown in the directory tree above.

| Implementation | Pinned Commit | License Record |
| --- | --- | --- |
| [CycleNet](https://github.com/ACAT-SCUT/CycleNet) | `d807e51fc2dcd143885ee639d97965a7ab0926f4` | Apache-2.0 |
| [TimeXer](https://github.com/thuml/TimeXer) | `76011909357972bd55a27adba2e1be994d81b327` | The historical source package did not provide a standalone LICENSE |
| [DAG](https://github.com/decisionintelligence/DAG) | `0758990e2c73bb54138ea3e7b11a35cbc5476bcc` | MIT |
| [GCGNet](https://github.com/decisionintelligence/GCGNet) | `4c48c87402ea8a975c14889c6aaf74ecebff222a` | MIT |
| [CrossLinear](https://github.com/mumiao2000/CrossLinear) | `d22366e2f59ced560a02b2b1c7cc673e3c02a13f` | This pinned commit did not include a LICENSE |

The three available license texts and source identifiers are consolidated in [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt), and each implementation retains its original authorship attribution. No additional unified license is assigned to the mixed-source code in this package.

CycleNet paper: Shengsheng Lin et al., *CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns*, NeurIPS 2024. TimeXer paper: Yuxuan Wang et al., *TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables*, NeurIPS 2024.
