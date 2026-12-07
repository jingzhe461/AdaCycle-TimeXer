<div align="center">

<h1>AdaCycle-TimeXer</h1>
<h3>Interpretable Building Load Forecasting with Adaptive Cycles</h3>

<p><code>Python 3.11</code> &middot; <code>PyTorch 2.8</code> &middot; <code>BDG2</code> &middot; <code>Five-seed evaluation</code></p>

<p><a href="#overview">Overview</a> &middot; <a href="#results">Results</a> &middot; <a href="#data">Data</a> &middot; <a href="#reproduction">Reproduction</a> &middot; <a href="#interpretability">Interpretability</a></p>

</div>

## Overview

AdaCycle-TimeXer combines learned calendar cycles, conditional modulation, and an exogenous-attention residual branch for hourly building electricity forecasting. Building clusters capture differences in consumption patterns, while the additive prediction components support model interpretation.

| Item | Setting |
|---|---|
| Dataset | Building Data Genome Project 2: Fox and Rat |
| History / forecast | 168 hours / 24, 48, 96, 168 hours |
| Training seeds | 42, 2024, 2025, 777, 1234 |
| Baselines | CycleNet, TimeXer, DAG, GCGNet, CrossLinear |
| Ablations | w/o-RCF, w/o-Cluster, StaticCycle |

Checkpoints are selected using validation peak-weighted Huber loss plus explicit L2 for the main model and ablations, and validation total-load MAE for the baselines. The main model, ablations, DAG, and GCGNet use observed future weather (the known-weather/oracle setting).

## Results

**24-hour forecasting: total-load MAE in kWh, mean ± sample standard deviation across five seeds.** Lower is better. Values are rounded to two decimals.

| Model | Fox | Rat |
|---|---:|---:|
| **AdaCycle-TimeXer** | 316.48 ± 4.33 | 891.03 ± 49.01 |
| CycleNet | 379.05 ± 2.88 | 1088.77 ± 7.04 |
| TimeXer | 400.71 ± 6.92 | 1169.36 ± 15.53 |
| DAG | 328.26 ± 4.50 | 1022.57 ± 17.33 |
| GCGNet | 329.36 ± 13.32 | 982.39 ± 31.75 |
| CrossLinear | 313.34 ± 1.09 | 1033.57 ± 18.46 |
| w/o-RCF | 383.97 ± 4.42 | 1234.30 ± 54.02 |
| w/o-Cluster | 352.57 ± 7.58 | 1152.58 ± 72.71 |
| StaticCycle | 376.31 ± 2.75 | 1193.45 ± 16.73 |

All four horizons and individual seeds are preserved in [test_metrics.csv](results/test_metrics.csv) (1,680 rows). [run_summary.csv](results/run_summary.csv) records the 360 completed runs, selected epochs, and training metadata. Original result precision and provenance are retained in the CSVs and [manifest.json](manifest.json).

## Repository Structure

```text
AdaCycle-TimeXer/
├── adacycle/
│   ├── data/                 # preprocessing and forecasting windows
│   ├── models/               # main model, five baselines, three ablations
│   ├── config.py             # fixed experiment settings
│   ├── training.py           # optimization and checkpoint selection
│   ├── evaluation.py         # test metrics and summaries
│   ├── study.py              # experiment scheduling and freezing
│   ├── interpretability.py   # decomposition and grouped SHAP
│   └── utils.py
├── data/{raw,processed}/
├── results/                  # forecasting and interpretation results
├── tests/test_core.py
├── run.py                    # unified command-line entry point
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/jingzhe461/AdaCycle-TimeXer.git
cd AdaCycle-TimeXer
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Data

Prepared Fox/Rat inputs are included in `data/processed`, alongside weather and building metadata in `data/raw`. Training uses the prepared inputs directly; retain the `.npz` interpolation corrections with each site's `hourly.csv`.

To rebuild preprocessing, download the [full raw-data archive](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/download/experiments-v1.0.0/AdaCycle-TimeXer_code_data_results.zip) and copy `electricity.csv` and `electricity_cleaned.csv` into `data/raw`. Preprocessing reads the latter. The archive contains an older code version; use the current repository for the commands below. See [data sources](DATA_SOURCES.md) and the [BDG2 license](BDG2-UPSTREAM-LICENSE.txt).

## Reproduction

```bash
# Inspect the full experiment plan and validate prepared inputs.
python run.py --stage plan --suite all
python run.py --stage check-data

# Train, freeze, and test all 360 runs.
python run.py --stage all --suite all --output ./outputs/all --device cuda

# Optional: rebuild preprocessing from raw inputs.
python run.py prepare-data --raw-root ./data/raw --output ./outputs/rebuilt_processed
```

Use `--suite comparison` or `--suite ablations` for a subset, and `--device cpu` for CPU execution. Training artifacts are saved under the selected output directory. Use a new directory when changing code or settings; preprocessing also requires a new output directory.

## Interpretability

The paper's representative **Fox / 24-hour / seed 42** case includes its [frozen checkpoint](results/interpretability/Fox/H24/seed42/best.pt) and five result tables:

- [Decomposition](results/interpretability/Fox/H24/seed42/decomposition.csv): calendar base, modulation, and residual over a 240-hour window.
- [Cycle prototypes](results/interpretability/Fox/H24/seed42/cycle_prototypes.csv): two learned 24-hour patterns.
- [Cycle coefficients](results/interpretability/Fox/H24/seed42/cycle_coefficients.csv): per-cluster alpha and gamma; beta is not exported.
- [Grouped SHAP](results/interpretability/Fox/H24/seed42/grouped_shap.csv) and [global ranking](results/interpretability/Fox/H24/seed42/grouped_ranking.csv): feature contributions and mean absolute importance.

**Top-10 mean absolute SHAP contributions (kWh), rounded to two decimals:**

| Feature group | Contribution |
|---|---:|
| Past load day -1 | 1554.25 |
| Weekday and weekend | 754.15 |
| Future air temperature | 404.95 |
| Historical air temperature | 350.57 |
| Past load day -2 | 250.48 |
| Past load day -5 | 135.13 |
| Past load day -3 | 123.77 |
| Past load day -7 | 122.60 |
| Past load day -6 | 94.41 |
| Past load day -4 | 83.91 |

Permutation SHAP uses 21 groups, 12 uniformly sampled test origins, and 16 permutations with attribution seed 42. The reference is the middle chronological training window with the same starting clock hour, rather than a feature-wise median. These are model attributions, not causal effects.

```bash
python run.py explain --stage verify
python run.py explain --stage compute --output ./outputs/xai_recomputed --device cpu
```

Recomputation uses frozen weights and a new output directory; floating-point differences across environments are possible. The [interpretability manifest](results/interpretability/manifest.json) indexes 40 completed main-model cases, while only this representative case's checkpoint and CSVs are bundled. Other cases require their matching checkpoints. Plotting utilities are not included.

## Acknowledgments

Repository presentation follows [FA-M2TN](https://github.com/shuhaochen618-svg/FA-M2TN). Baseline implementations build on their original projects; see [third-party licenses and attribution](THIRD_PARTY_LICENSES.txt).
