<div align="center">

<h1>AdaCycle-TimeXer</h1>
<h3>Adaptive Cycle Decomposition and Exogenous Attention Fusion for Building Electricity Load Forecasting</h3>

<p><a href="#overview">Overview</a> &middot; <a href="#experimental-protocol">Protocol</a> &middot; <a href="#results">Results</a> &middot; <a href="#reproduction">Reproduction</a> &middot; <a href="#interpretability">Interpretability</a></p>

</div>

This repository provides the model implementations, prepared data, and archived experiments for AdaCycle-TimeXer. It includes the full model, five comparison models, three component ablations, and the computation underlying the manuscript's interpretability analysis.

## Overview

AdaCycle-TimeXer performs direct multi-step forecasting of hourly building electricity demand. It separates recurring load structure from residual variation and conditions prediction on building behavior, weather, and calendar information.

- **Behavior-based clustering.** Training-period consumption features define four building clusters. Within each site/horizon/seed run, a shared network forecasts the cluster-level series using learned cluster embeddings. Predictions are inverse-standardized and summed to obtain site demand.
- **Exogenous-Modulated Adaptive Cycle Decomposition (EM-ACD).** A calendar-dependent gate blends two learned 24-hour prototypes. Thermal features and cluster embeddings determine the amplitude and offset of the cycle, which is removed from historical load and restored over the forecast horizon.
- **Residual attention and gated fusion.** Daily residual patches and a global token undergo self-attention. The global token cross-attends to weather and calendar tokens; gated fusion combines residual context, exogenous context, and cluster identity to predict the future residual sequence.

For each cluster, the adaptive cycle and forecast are defined in standardized load space, with $h_{\tau}$ denoting the hour of day:

$$
b_{\tau}=(1-\alpha_{\tau})q_0[h_{\tau}]+\alpha_{\tau}q_1[h_{\tau}],\qquad
c_{\tau}=\gamma_{\tau}b_{\tau}+\beta_{\tau},\qquad
\widehat{y}_{\mathrm{future}}=c_{\mathrm{future}}+\widehat{r}_{\mathrm{future}}.
$$

Here, $q_0$ and $q_1$ are the daily prototypes, $\alpha$ is the calendar gate, and $\gamma$ and $\beta$ are the conditional scale and offset. See [the model implementation](adacycle/models/adacycle.py) for the complete architecture.

## Experimental Protocol

| Item | Setting |
|---|---|
| Dataset | Building Data Genome Project 2 (BDG2), Fox and Rat sites |
| Historical input | 168 hours |
| Forecast horizons | 24, 48, 96, and 168 hours |
| Forecast origin interval | 1 hour |
| Model training seeds | 42, 2024, 2025, 777, and 1234 |
| Comparison models | CycleNet, TimeXer, DAG, GCGNet, and CrossLinear |
| Study size | 2 sites × 4 horizons × 9 configurations × 5 seeds = 360 runs |

Both sites use the same chronological split. Target windows lie entirely within their assigned split; validation and test histories may extend into the preceding split.

| Partition | Period, inclusive | Hours |
|---|---|---:|
| Training | 2016-01-01 to 2017-05-24 | 12,240 |
| Validation | 2017-05-25 to 2017-08-05 | 1,752 |
| Test | 2017-08-06 to 2017-12-31 | 3,552 |

Standardization, clustering features, and loss-weighting thresholds are fitted using training data. Clustering uses a separate initialization protocol: K is selected under the K > 3 constraint, and the seed-42 assignment is shared across all model training seeds; see [preprocess.py](adacycle/data/preprocess.py). The archived assignment has four clusters. The prepared inputs also retain origin-specific interpolation corrections, which are applied when constructing forecasting windows.

**Checkpoint selection.** The full model and ablations minimize validation peak-weighted Smooth-L1 loss (Huber at delta = 1) plus explicit L2 regularization. Peaks are defined by each target's training-set 90th percentile. AdamW weight decay and the explicit L2 term are both retained. The five baselines select checkpoints by validation total-load MAE. Training and checkpoint freezing precede test evaluation; the test set is not used to select epochs.

**Input information.** The full model, its ablations, DAG, and GCGNet use observed weather over the historical and forecast windows (a known-weather/oracle setting). TimeXer and CrossLinear use historical weather and calendar inputs; CycleNet uses historical load and cycle phase. Reported comparisons retain these model-specific input settings and do not evaluate weather-forecast errors.

**Ablations.** `w/o-RCF` removes the cycle branch; `w/o-Cluster` predicts total load directly without cluster embeddings; `StaticCycle` replaces the adaptive cycle with a learned 168-hour static cycle. The retained branches are otherwise unchanged. Exact model and optimization settings are defined in [config.py](adacycle/config.py).

**Baseline implementation.** GCGNet uses an additional gradient-norm clip of 100. A `FloatingPointError` permits one restart from the initial weights and random state at one-tenth of the initial learning rate; the first completed attempt is retained. Actual learning rates and retry counts are recorded in [run_summary.csv](results/run_summary.csv).

## Results

The tables report **test total-load MAE in kWh (lower is better), as mean ± sample standard deviation across all five training seeds**. Each column represents a separately trained forecast horizon. Bold marks the lowest mean in that column, not statistical significance. Values are rounded to two decimals; the source CSV retains full precision.

### Fox

| Model | H = 24 h | H = 48 h | H = 96 h | H = 168 h |
| --- | ---: | ---: | ---: | ---: |
| AdaCycle-TimeXer | 316.48 ± 4.33 | **350.66 ± 7.70** | **398.32 ± 9.33** | **474.62 ± 35.11** |
| CycleNet | 379.05 ± 2.88 | 436.91 ± 2.38 | 496.18 ± 1.35 | 538.75 ± 2.34 |
| TimeXer | 400.71 ± 6.92 | 477.20 ± 6.70 | 552.53 ± 4.99 | 593.94 ± 2.56 |
| DAG | 328.26 ± 4.50 | 382.85 ± 9.27 | 457.71 ± 7.32 | 511.11 ± 6.14 |
| GCGNet | 329.36 ± 13.32 | 378.07 ± 24.93 | 474.47 ± 16.94 | 529.14 ± 82.37 |
| CrossLinear | **313.34 ± 1.09** | 366.81 ± 1.22 | 451.02 ± 3.45 | 505.93 ± 8.07 |
| AdaCycle-w/o-RCF | 383.97 ± 4.42 | 454.14 ± 2.83 | 523.54 ± 11.23 | 584.43 ± 7.23 |
| AdaCycle-w/o-Cluster | 352.57 ± 7.58 | 400.61 ± 10.76 | 434.96 ± 14.71 | 477.86 ± 5.92 |
| AdaCycle-StaticCycle | 376.31 ± 2.75 | 443.18 ± 4.28 | 532.39 ± 15.16 | 579.73 ± 12.66 |

### Rat

| Model | H = 24 h | H = 48 h | H = 96 h | H = 168 h |
| --- | ---: | ---: | ---: | ---: |
| AdaCycle-TimeXer | **891.03 ± 49.01** | **1065.27 ± 55.25** | **1204.89 ± 155.30** | **1281.77 ± 59.67** |
| CycleNet | 1088.77 ± 7.04 | 1403.50 ± 11.74 | 1768.24 ± 9.70 | 2079.81 ± 6.78 |
| TimeXer | 1169.36 ± 15.53 | 1485.05 ± 12.38 | 1892.55 ± 22.74 | 2318.89 ± 26.98 |
| DAG | 1022.57 ± 17.33 | 1345.68 ± 55.59 | 1773.77 ± 54.98 | 2131.37 ± 69.66 |
| GCGNet | 982.39 ± 31.75 | 1269.08 ± 66.42 | 1694.58 ± 103.03 | 2083.16 ± 137.28 |
| CrossLinear | 1033.57 ± 18.46 | 1375.12 ± 7.66 | 1831.48 ± 24.14 | 2133.85 ± 18.77 |
| AdaCycle-w/o-RCF | 1234.30 ± 54.02 | 1518.75 ± 30.98 | 1737.83 ± 64.60 | 1945.65 ± 121.61 |
| AdaCycle-w/o-Cluster | 1152.58 ± 72.71 | 1522.28 ± 98.69 | 1881.18 ± 88.44 | 1859.58 ± 294.84 |
| AdaCycle-StaticCycle | 1193.45 ± 16.73 | 1510.69 ± 19.23 | 1778.84 ± 66.64 | 1924.57 ± 99.96 |

AdaCycle-TimeXer has the lowest mean MAE in seven of the eight site/horizon settings; CrossLinear has the lowest mean on Fox at 24 hours. These results describe the two evaluated sites under the input settings above.

The complete [test_metrics.csv](results/test_metrics.csv) contains 1,680 metric rows, including total-load and component-target results, RMSE, MAPE, NMAE, and peak-load MAE. [run_summary.csv](results/run_summary.csv) contains one record for each of the 360 runs. Results are computed over all forecast-origin/lead pairs, so overlapping target hours are counted for each forecast. Total-load errors are calculated after summing cluster predictions, rather than averaging cluster errors.

MAPE excludes zero targets and is expressed as a percentage. NMAE divides MAE by the evaluated target range, without multiplying by 100. `Peak_MAE` uses the evaluated split's 90th percentile; this is separate from the training-derived threshold used in the loss.

## Data and Repository Structure

```text
AdaCycle-TimeXer/
├── adacycle/
│   ├── data/                 # preprocessing and forecasting windows
│   ├── models/               # full model, baselines, and ablations
│   ├── config.py             # fixed experiment settings
│   ├── training.py           # training and checkpoint selection
│   ├── evaluation.py         # test metrics and aggregation
│   ├── study.py              # scheduling, freezing, and provenance
│   ├── interpretability.py   # decomposition and grouped SHAP
│   └── utils.py
├── data/{raw,processed}/
├── results/                  # archived forecasting and interpretation results
├── tests/test_core.py
├── run.py                    # unified command-line interface
├── manifest.json             # input and result provenance
└── requirements.txt
```

The repository includes the prepared Fox/Rat inputs, raw weather and building metadata, all archived forecasting metrics, and one representative interpretation checkpoint. Keep each site's `hourly.csv` and `unreleased_interpolation.npz` together in `data/processed`; both are required to reproduce the recorded inputs.

For preprocessing from the original meter tables, download the [full data archive](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/download/experiments-v1.0.0/AdaCycle-TimeXer_code_data_results.zip) and copy `electricity.csv` and `electricity_cleaned.csv` into `data/raw`. Preprocessing reads the latter. Retain the full building tables when rebuilding clustering. The archive includes an older code version; use the current repository code with those data files. Data attribution and licensing are documented in [DATA_SOURCES.md](DATA_SOURCES.md) and the [BDG2 license](BDG2-UPSTREAM-LICENSE.txt).

## Reproduction

### Installation

The setup below uses Python 3.11 on Linux/macOS, or WSL2 on Windows. Archived experiments used Python 3.12.3 and PyTorch 2.8.0+cu128; dependencies are pinned in `requirements.txt`.

```bash
git clone https://github.com/jingzhe461/AdaCycle-TimeXer.git
cd AdaCycle-TimeXer
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Forecasting experiments

```bash
# Inspect the experiment plan and verify the prepared inputs.
python run.py --stage plan --suite all
python run.py --stage check-data

# Train, freeze, and evaluate the full 360-run study.
python run.py --stage all --suite all --output ./outputs/all --device cuda

# Alternatively, run one site/horizon/seed/model configuration.
python run.py --stage all --sites Fox --horizons 24 --seeds 42 \
  --models AdaCycle-TimeXer --output ./outputs/fox24_seed42 --device cuda
```

Use `--suite comparison` for the full model and five baselines, or `--suite ablations` for the three ablations. CPU execution is supported through `--device cpu`. Newly trained checkpoints, logs, and metrics are written to the selected output directory; archived results remain in `results/`. Use a new output directory after changing code or settings. Apart from the interpretation example below, pretrained checkpoints are not bundled, so evaluating a new run requires training it first.

### Optional data preprocessing

```bash
python run.py prepare-data --raw-root ./data/raw --output ./outputs/rebuilt_processed
```

This reconstructs cleaning, clustering, aggregation, and interpolation corrections. The output directory must be new. The included processed data are sufficient for running the forecasting experiments without repeating preprocessing.

## Interpretability

The manuscript's Fig. 7 uses **Fox, a 24-hour horizon, and training seed 42**. Its [frozen checkpoint](results/interpretability/Fox/H24/seed42/best.pt) and five result tables are included:

| Analysis | Released artifact |
|---|---|
| Calendar base cycle, conditional modulation increment, and residual | [decomposition.csv](results/interpretability/Fox/H24/seed42/decomposition.csv), a continuous 240-hour window |
| Two learned daily cycle prototypes | [cycle_prototypes.csv](results/interpretability/Fox/H24/seed42/cycle_prototypes.csv) |
| Calendar gate alpha and amplitude scale gamma | [cycle_coefficients.csv](results/interpretability/Fox/H24/seed42/cycle_coefficients.csv), 240 hours × 4 clusters |
| Grouped feature contributions and global importance | [grouped_shap.csv](results/interpretability/Fox/H24/seed42/grouped_shap.csv) and [grouped_ranking.csv](results/interpretability/Fox/H24/seed42/grouped_ranking.csv) |

The decomposition satisfies `forecast = calendar base + conditional modulation + residual` in physical load units. Beta participates in cycle modulation but is not separately exported in the coefficient table. The workday/off-day interpretation of the two learned prototypes applies to this representative checkpoint.

Grouped Permutation SHAP explains total-load predictions using 21 feature groups, 12 evenly spaced test origins, and 16 permutations per origin, with coalition batch size 32. Its random seed is fixed at 42 independently of the model training seed. The reference is a real training window at the same starting clock hour, selected at the middle chronological position; it is not a feature-wise median. Interventions act on raw inputs and recompute derived features; future load values are excluded from attribution inputs. The resulting table contains 12 × 24 × 21 = 6,048 contributions.

**Top-10 mean absolute SHAP contributions for this checkpoint (kWh), rounded to two decimals:**

| Feature group | Mean absolute contribution |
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

```bash
# Validate the bundled inputs, checkpoint, and interpretation tables.
python run.py explain --stage verify

# Recompute the representative case from its frozen checkpoint.
python run.py explain --stage compute --output ./outputs/xai_recomputed --device cpu
```

Recomputation performs no training and requires a new output directory. The [interpretability manifest](results/interpretability/manifest.json) indexes 40 completed main-model cases; only the representative case's checkpoint and CSVs are included. Other cases require the matching original checkpoint. Attributions describe the fitted model rather than causal effects, and numerical differences across devices or library versions are possible. Plotting code is not included.

## Acknowledgments

We acknowledge BDG2 and the authors of the comparison models. Implementation sources and licenses are recorded in [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt) and [manifest.json](manifest.json). The README organization takes inspiration from [FA-M2TN](https://github.com/shuhaochen618-svg/FA-M2TN).
