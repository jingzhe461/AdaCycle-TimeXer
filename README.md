<div align="center">

<h1>AdaCycle-TimeXer</h1>

<h3>Adaptive Cycle Decomposition and Exogenous Attention Fusion for Building Electricity Load Forecasting</h3>

<p><strong>Multi-horizon multi-building load forecasting, exogenous-modulated cycle decomposition, and grouped-SHAP interpretability over 24–168 h</strong></p>

<p><code>Python 3.12</code> &nbsp;&middot;&nbsp; <code>PyTorch 2.8</code> &nbsp;&middot;&nbsp; <code>BDG2 Fox &amp; Rat</code> &nbsp;&middot;&nbsp; <code>500k–537k parameters</code></p>

<p><a href="#overview">Overview</a> &nbsp;&middot;&nbsp; <a href="#core-contributions">Contributions</a> &nbsp;&middot;&nbsp; <a href="#results">Results</a> &nbsp;&middot;&nbsp; <a href="#interpretability">Interpretability</a> &nbsp;&middot;&nbsp; <a href="#data">Data</a> &nbsp;&middot;&nbsp; <a href="#reproduction">Reproduction</a></p>

</div>

<p align="center">
  <img src="assets/figure1.png" width="100%" alt="AdaCycle-TimeXer framework overview">
</p>

## Overview

AdaCycle-TimeXer forecasts hourly multi-building electricity loads over 24–168 h horizons. It unifies unsupervised building consumption-behavior clustering, Exogenous-Modulated Adaptive Cycle Decomposition (EM-ACD), residual self-attention, exogenous cross-attention, and peak-weighted optimization in a compact multi-step direct architecture.

End-to-end models trained on raw aggregate loads let dominant daily and weekly periodicities obscure non-periodic fluctuations, while static cycle templates degrade under holidays and extreme temperatures and site-level aggregation masks heterogeneous building profiles. AdaCycle-TimeXer strips exogenous-modulated cycles upfront, forecasts behavioral clusters through shared learnable embeddings, and sums cluster outputs into total multi-building load.

| Item | Setting |
|---|---|
| Input | 168 h historical cluster loads, 5 weather variables, 10 calendar features |
| Forecast horizons | 24, 48, 96, 168 hours |
| Datasets | BDG2 multi-building sites — Fox (132 buildings), Rat (270 buildings) |
| Building clusters | `K = 4` behavioral clusters (`C1`–`C4`), summed to total load |
| Cycle prototypes | 48 learnable parameters (`2 × 24 h`) |
| Backbone | `d_model = 128`, 8 heads, 2 encoder layers, 24 h patches |
| Parameters | 500,181 (`H = 24 h`) to 537,189 (`H = 168 h`) |
| Data split | Chronological 12,240 / 1,752 / 3,552 hours (train / val / test) |
| Training seeds | `42`, `2024`, `2025`, `777`, `1234` (360 formal runs) |

## Core Contributions

1. **Behavioral clustering with unified aggregation.** Buildings are grouped on 34-dimensional training-period consumption features into `K = 4` clusters and modeled inside one shared network via learnable cluster embeddings, preserving inter-cluster heterogeneity without separate sub-models.
2. **Exogenous-Modulated Adaptive Cycle Decomposition (EM-ACD).** Removes periodic load structure upfront using only 48 base prototype parameters (`2 × 24 h`), blending dual prototypes via a calendar soft gate and modulating amplitude and offset with thermal-temperature features and cluster embeddings.
3. **Residual exogenous attention and peak-weighted optimization.** Patch-level residual self-attention, global-token exogenous cross-attention, and adaptive gated fusion model non-periodic residual dynamics, while a peak-weighted Smooth-L1 loss sharpens top-decile peak-load accuracy.
4. **Transparent, reproducible protocol and built-in interpretability.** Fixed five-seed evaluation across 24–168 h, origin-safe interpolation revisions, validation-only checkpoint selection, SHA-256 verification manifests, three-component load decomposition, and 21-group Permutation SHAP attribution.

The fixed training objective for AdaCycle-TimeXer and its three ablations is:

```text
L = mean( (1 + 0.50 * I[y >= q_0.9]) * SmoothL1(y_hat, y; beta=1.0) ) + 1e-4 * sum(||theta||_2^2)
```

where `q_0.9` is each target's training-period 90th percentile; optimization uses AdamW (`LR = 5e-4`, `weight_decay = 1e-4`, cosine schedule, up to 50 epochs, patience 8).

## Results

All models were evaluated on held-out chronological test partitions of Fox and Rat across five fixed seeds (`42`, `2024`, `2025`, `777`, `1234`). Checkpoint epochs were selected using validation loss only (peak-weighted Smooth-L1 + explicit L2 for AdaCycle-TimeXer and ablations; total-load physical MAE for baselines); the test partition was never used for model or checkpoint selection. Full-precision per-seed metrics (1,680 rows) and training records (360 runs) are stored in [results/test_metrics.csv](results/test_metrics.csv) and [results/run_summary.csv](results/run_summary.csv).

### AdaCycle-TimeXer Summary (Five-Seed Mean ± Std)

| Site / Horizon | Parameters | Test MAE (kWh) | Test RMSE (kWh) | Peak-MAE (kWh) | MAPE (%) |
|---|---:|---:|---:|---:|---:|
| Fox / 24 h | 500,181 | 316.48 ± 4.33 | 502.34 ± 6.30 | 253.38 ± 4.71 | 1.61 |
| Fox / 48 h | 506,349 | 350.66 ± 7.70 | 557.53 ± 14.26 | 283.30 ± 14.29 | 1.78 |
| Fox / 96 h | 518,685 | 398.32 ± 9.33 | 627.08 ± 18.63 | 314.47 ± 13.68 | 2.03 |
| Fox / 168 h | 537,189 | 474.62 ± 35.11 | 689.87 ± 38.36 | 418.59 ± 54.94 | 2.39 |
| Rat / 24 h | 500,181 | 891.03 ± 49.01 | 1218.38 ± 110.60 | 1027.43 ± 38.84 | 3.13 |
| Rat / 48 h | 506,349 | 1065.27 ± 55.25 | 1448.24 ± 118.90 | 1131.32 ± 47.38 | 3.74 |
| Rat / 96 h | 518,685 | 1204.89 ± 155.30 | 1634.67 ± 219.62 | 1220.50 ± 47.38 | 4.23 |
| Rat / 168 h | 537,189 | 1281.77 ± 59.67 | 1724.78 ± 77.22 | 1242.37 ± 27.49 | 4.54 |

### Baseline Comparison

Each cell reports five-seed mean total-load **MAE / RMSE (kWh)**; lower is better. Best values per row are in bold.

| Site / Horizon | AdaCycle-TimeXer | CycleNet | TimeXer | DAG | GCGNet | CrossLinear |
|---|---:|---:|---:|---:|---:|---:|
| Fox / 24 h | 316.48 / 502.34 | 379.05 / 636.25 | 400.71 / 624.66 | 328.26 / 521.41 | 329.36 / 517.21 | **313.34** / **476.96** |
| Fox / 48 h | **350.66** / **557.53** | 436.91 / 720.72 | 477.20 / 741.03 | 382.85 / 603.53 | 378.07 / 579.04 | 366.81 / 567.38 |
| Fox / 96 h | **398.32** / **627.08** | 496.18 / 800.02 | 552.53 / 831.95 | 457.71 / 717.03 | 474.47 / 713.27 | 451.02 / 718.79 |
| Fox / 168 h | **474.62** / **689.87** | 538.75 / 844.46 | 593.94 / 855.58 | 511.11 / 801.55 | 529.14 / 776.67 | 505.93 / 792.87 |
| Rat / 24 h | **891.03** / **1218.38** | 1088.77 / 1526.27 | 1169.36 / 1601.65 | 1022.57 / 1395.42 | 982.39 / 1338.92 | 1033.57 / 1410.03 |
| Rat / 48 h | **1065.27** / **1448.24** | 1403.50 / 1918.40 | 1485.05 / 2017.30 | 1345.68 / 1813.56 | 1269.08 / 1742.90 | 1375.12 / 1884.12 |
| Rat / 96 h | **1204.89** / **1634.67** | 1768.24 / 2355.72 | 1892.55 / 2523.98 | 1773.77 / 2353.12 | 1694.58 / 2269.80 | 1831.48 / 2467.58 |
| Rat / 168 h | **1281.77** / **1724.78** | 2079.81 / 2760.36 | 2318.89 / 3095.82 | 2131.37 / 2806.28 | 2083.16 / 2752.54 | 2133.85 / 2899.14 |

On Fox, AdaCycle-TimeXer cuts 168 h MAE and Peak-MAE by **6.2%** and **10.4%** over the strongest baseline while keeping MAPE within **1.61%–2.39%**. On the more heterogeneous Rat site, it leads every horizon and metric, lowering 168 h MAE and Peak-MAE by **38.4%** and **60.5%** over the strongest baseline. Note that AdaCycle-TimeXer, its ablations, DAG, and GCGNet use observed target-hour weather (known-weather/oracle setting); TimeXer and CrossLinear use historical weather/calendar covariates; CycleNet uses historical load and cycle phase.

### Component Ablations

Each cell reports five-seed mean total-load **MAE / RMSE (kWh)** across the full model and three architectural ablations.

| Site / Horizon | `AdaCycle-TimeXer` | `w/o-RCF` | `w/o-Cluster` | `StaticCycle` |
|---|---:|---:|---:|---:|
| Fox / 24 h | **316.48** / **502.34** | 383.97 / 620.78 | 352.57 / 563.67 | 376.31 / 614.92 |
| Fox / 48 h | **350.66** / **557.53** | 454.14 / 729.37 | 400.61 / 644.85 | 443.18 / 718.47 |
| Fox / 96 h | **398.32** / **627.08** | 523.54 / 829.45 | 434.96 / 680.77 | 532.39 / 840.70 |
| Fox / 168 h | **474.62** / **689.87** | 584.43 / 874.84 | 477.86 / 722.36 | 579.73 / 869.22 |
| Rat / 24 h | **891.03** / **1218.38** | 1234.30 / 1698.06 | 1152.58 / 1587.69 | 1193.45 / 1637.06 |
| Rat / 48 h | **1065.27** / **1448.24** | 1518.75 / 2078.88 | 1522.28 / 2066.07 | 1510.69 / 2045.21 |
| Rat / 96 h | **1204.89** / **1634.67** | 1737.83 / 2352.11 | 1881.18 / 2424.10 | 1778.84 / 2427.76 |
| Rat / 168 h | **1281.77** / **1724.78** | 1945.65 / 2657.18 | 1859.58 / 2380.32 | 1924.57 / 2624.23 |

Removing dynamic cycle stripping (`w/o-RCF`) or replacing it with a fixed 168 h vector (`StaticCycle`) causes substantial error degradation across all horizons, while removing behavioral clustering (`w/o-Cluster`) sharply increases error on the more heterogeneous Rat site.

## Interpretability

The repository bundles the frozen checkpoint and five archived interpretability tables for the manuscript's representative case (**Fox / H = 24 h / seed 42**) under [results/interpretability/Fox/H24/seed42/](results/interpretability/Fox/H24/seed42), implemented in [adacycle/interpretability.py](adacycle/interpretability.py) without retraining.

| Analysis | Output file | Description |
|---|---|---|
| Three-component decomposition | [decomposition.csv](results/interpretability/Fox/H24/seed42/decomposition.csv) | Exact additive `forecast = base + modulation + residual` over 240 h (2017-08-31 to 2017-09-09) |
| Dual cycle prototypes | [cycle_prototypes.csv](results/interpretability/Fox/H24/seed42/cycle_prototypes.csv) | Two learned standardized 24 h prototypes |
| Calendar gate & amplitude | [cycle_coefficients.csv](results/interpretability/Fox/H24/seed42/cycle_coefficients.csv) | `alpha` and `gamma` across 240 h × 4 clusters (`beta` is computed internally) |
| Grouped Permutation SHAP | [grouped_shap.csv](results/interpretability/Fox/H24/seed42/grouped_shap.csv), [grouped_ranking.csv](results/interpretability/Fox/H24/seed42/grouped_ranking.csv) | 21 feature groups × 12 uniform test origins × 24 steps (16 permutations, seed `42`) |

Top-5 feature groups in [grouped_ranking.csv](results/interpretability/Fox/H24/seed42/grouped_ranking.csv) (mean absolute contribution in kWh over 12 origins × 24 steps):

| Rank | Feature group | Mean \|SHAP\| (kWh) |
|---:|---|---:|
| 1 | `Past load day -1` | 1554.25 |
| 2 | `Weekday and weekend` | 754.15 |
| 3 | `Future airTemperature` | 404.95 |
| 4 | `Historical airTemperature` | 350.57 |
| 5 | `Past load day -2` | 250.48 |

> **Implementation note:** The SHAP baseline uses the middle chronological training window at the same clock hour (`round((N - 1) * 0.5)`), not a feature-wise median. Full provenance and SHA-256 hashes for all 40 completed main-model explanation tasks are indexed in [results/interpretability/manifest.json](results/interpretability/manifest.json).

## Why It Matters

- **Multi-day stability:** stripping exogenous-modulated periodic patterns prevents repetitive cycles from masking multi-day weather and occupancy residuals.
- **Peak-load reliability:** cluster-aware modeling and peak-weighted Smooth-L1 training reduce 168 h Peak-MAE by 10.4% on Fox and 60.5% on Rat over the strongest baseline.
- **Compact & interpretable:** a 500k–537k parameter network with 48 cycle prototypes exposes exact `base + modulation + residual` decomposition and grouped SHAP attributions.
- **Leakage-free evaluation:** training-only scaling and clustering, forecast-origin-safe interpolation corrections (`unreleased_interpolation.npz`), and hash-verified manifests guarantee direct reproducibility.

## Repository Structure

```text
AdaCycle-TimeXer/
|-- assets/
|   `-- figure1.png                  # framework overview figure
|-- adacycle/
|   |-- config.py                    # fixed protocol, model presets, and training recipes
|   |-- training.py                  # peak-weighted loss, early stopping, and retries
|   |-- evaluation.py                # frozen-checkpoint testing and per-seed summaries
|   |-- study.py                     # parallel scheduling, signatures, and freezing
|   |-- interpretability.py          # decomposition, prototypes, and grouped SHAP
|   |-- utils.py                     # batch caching, atomic I/O, and verification
|   |-- data/
|   |   |-- dataset.py               # origin-safe input windows and interpolation deltas
|   |   `-- preprocess.py            # cleaning, STL repair, K-means++ clustering
|   `-- models/
|       |-- adacycle.py              # AdaCycle-TimeXer and three component ablations
|       |-- baselines.py             # unified adapters for the five baselines
|       |-- layers.py                # shared network layers
|       `-- {cyclenet,timexer,dag,gcgnet,crosslinear}.py
|-- data/
|   |-- raw/                         # BDG2 weather & metadata (electricity tables in Release)
|   `-- processed/                   # 5 formal Fox/Rat processed inputs & cleaning_rules.json
|-- results/
|   |-- test_metrics.csv             # 1,680 full-precision test metric rows
|   |-- run_summary.csv              # 360 formal run training summaries and signatures
|   `-- interpretability/            # manifest + Fox/H24/seed42 checkpoint and 5 CSVs
|-- tests/test_core.py               # core pipeline and interpretability unit tests
|-- run.py                           # unified CLI (train/test/summary, prepare-data, explain)
|-- manifest.json                    # SHA-256 hashes for inputs, results, and baseline commits
|-- requirements.txt
|-- DATA_SOURCES.md
|-- BDG2-UPSTREAM-LICENSE.txt
`-- THIRD_PARTY_LICENSES.txt
```

> This repository bundles all training, evaluation, preprocessing, and interpretability code, the five processed Fox/Rat inputs, raw weather/metadata tables, completed five-seed metrics, and the frozen `Fox/H24/seed42` checkpoint. The two >100 MiB raw electricity tables (`electricity.csv`, `electricity_cleaned.csv`) are hosted in the [`experiments-v1.0.0` Release](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/download/experiments-v1.0.0/AdaCycle-TimeXer_code_data_results.zip) (do not overwrite the current source with code from that archive). Manuscript plotting scripts and full pointwise prediction arrays are not included.

## Installation

```bash
git clone https://github.com/jingzhe461/AdaCycle-TimeXer.git
cd AdaCycle-TimeXer

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Linux and macOS (or WSL2 on Windows) with Python 3.11 or 3.12 are recommended. The reported environment used Python 3.12.3, PyTorch 2.8.0+cu128, NumPy 1.26.4, Pandas 2.2.3, scikit-learn 1.4.2, SciPy 1.13.1, and statsmodels 0.14.4.

## Data

The five processed inputs used by the formal experiments are included directly under `data/processed/`:

```text
data/
|-- raw/
|   |-- electricity.csv              # optional: from experiments-v1.0.0 Release
|   |-- electricity_cleaned.csv      # required only to rebuild preprocessing (from Release)
|   |-- weather.csv                  # included
|   `-- metadata.csv                 # included
`-- processed/
    |-- cleaning_rules.json          # cleaning rules, clustering diagnostics, raw hashes
    |-- Fox/
    |   |-- hourly.csv               # C1–C4, load_kWh, and 5 weather columns
    |   `-- unreleased_interpolation.npz
    `-- Rat/
        |-- hourly.csv               # C1–C4, load_kWh, and 5 weather columns
        `-- unreleased_interpolation.npz
```

Each site covers 17,544 continuous local hours (`2016-01-01 00:00` to `2017-12-31 23:00`). Keep `unreleased_interpolation.npz` (`shape [17544, 3, C]`) alongside `hourly.csv`: it restores two-sided interpolation revisions not yet observable during the final 3 hours of each forecast origin.

| Partition | Hours per site | Boundary convention |
|---|---:|---|
| Train | 12,240 | Fitting scalers, peak thresholds, and `K = 4` clustering |
| Validation | 1,752 | Target windows strictly inside validation; epoch selection only |
| Test | 3,552 | Target windows strictly inside test; held out until training freezes |

## Reproduction

### Verify Inputs and Inspect the Study Plan

```bash
python run.py --stage check-data
python run.py --stage plan --suite all
```

### Train and Evaluate AdaCycle-TimeXer

Run a single `(site, horizon, seed, model)` configuration:

```bash
python run.py --stage train --sites Fox --horizons 24 --seeds 42 \
    --models AdaCycle-TimeXer \
    --output ./outputs/fox24_seed42 --device cuda

python run.py --stage test \
    --output ./outputs/fox24_seed42 --device cuda
```

Or run the full 240-run baseline comparison (`--suite comparison`) or all 360 formal runs (`--suite all`):

```bash
python run.py --stage all --suite comparison --output ./outputs/comparison --device cuda
python run.py --stage all --suite all --output ./outputs/all --device cuda
```

Defaults use bundled `data/processed/`, `--workers 1`, `--threads 2`, and `--cache gpu` (pass `--cache off` on lower-VRAM GPUs). All training jobs in a plan are completed and hash-frozen before testing begins.

### Run the Ablations

```bash
python run.py --stage all --suite ablations --output ./outputs/ablations --device cuda
```

This runs `AdaCycle-w/o-RCF`, `AdaCycle-w/o-Cluster`, and `AdaCycle-StaticCycle` across both sites, four horizons, and five seeds (120 runs).

### Verify and Recompute Interpretability

```bash
# Verify the 5 processed inputs, bundled Fox/H24/seed42 checkpoint, and 5 CSVs
python run.py explain --stage verify

# Recompute decomposition and grouped SHAP into a new directory
python run.py explain --stage compute \
    --output ./outputs/xai_recomputed --device cpu

# Verify recomputed outputs against manifest and completion records
python run.py explain --stage verify --xai-root ./outputs/xai_recomputed
```

### Rebuild Processed Data from Raw BDG2

After placing `electricity_cleaned.csv` from the `experiments-v1.0.0` Release into `data/raw/`:

```bash
python run.py prepare-data --raw-root ./data/raw \
    --output ./outputs/rebuilt_processed --workers 4
```

## Attribution and Licenses

- **Datasets:** Derived from the Building Data Genome Project 2 (BDG2; Miller et al., *Scientific Data*, 2020). See [DATA_SOURCES.md](DATA_SOURCES.md) and [BDG2-UPSTREAM-LICENSE.txt](BDG2-UPSTREAM-LICENSE.txt).
- **Third-party baselines:** Pinned upstream implementations of [CycleNet](https://github.com/ACAT-SCUT/CycleNet) (`d807e51`, Apache-2.0), [TimeXer](https://github.com/thuml/TimeXer) (`7601190`), [DAG](https://github.com/decisionintelligence/DAG) (`0758990`, MIT), [GCGNet](https://github.com/decisionintelligence/GCGNet) (`4c48c87`, MIT; with project-level gradient clipping at 100 and single `LR/10` retry on `FloatingPointError`), and [CrossLinear](https://github.com/mumiao2000/CrossLinear) (`d22366e`). Full commit hashes and available license texts are recorded in [manifest.json](manifest.json) and [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).
