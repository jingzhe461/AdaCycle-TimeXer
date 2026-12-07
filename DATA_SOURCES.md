# Data sources and attribution

## Building Data Genome Project 2 (BDG2)

Original authors: Clayton Miller, Anjukan Kathirgamanathan, Bianca Picchetti,
Pandarasamy Arjunan, June Young Park, Zoltan Nagy, Paul Raftery,
Brodie W. Hobson, Zixiao Shi, and Forrest Meggers.

Miller, C. et al. (2020). The Building Data Genome Project 2, energy meter data
from the ASHRAE Great Energy Predictor III competition. Scientific Data 7, 368.
https://doi.org/10.1038/s41597-020-00712-x

Source repository: https://github.com/buds-lab/building-data-genome-project-2

License: the source repository provides an Attribution-ShareAlike license.
Its original text is preserved verbatim in BDG2-UPSTREAM-LICENSE.txt, retrieved
on 2026-12-06 from:
https://raw.githubusercontent.com/buds-lab/building-data-genome-project-2/master/LICENSE
BDG2 files and BDG2-derived data are distributed subject to those upstream
terms, including attribution and ShareAlike; no replacement software license
is applied to them here.

The current experimental inputs comprise four BDG2 source tables:
`electricity.csv`, `electricity_cleaned.csv`, `weather.csv`, and `metadata.csv`.
The two electricity tables are available in the
[experiments-v1.0.0 Release package](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/tag/experiments-v1.0.0);
weather and building metadata are included in `data/raw/`.
`electricity_cleaned.csv` was cleaned upstream and is used by the project's
preprocessing pipeline. `electricity.csv` preserves the original readings
for traceability. The source tables are unchanged local input copies, not
a mirror of the complete upstream repository or a claim of byte identity
to its latest version. Their SHA256 hashes are recorded in `manifest.json`.

The five files in `data/processed/` are project-derived experimental inputs:
`cleaning_rules.json`, `Fox/hourly.csv`, `Fox/unreleased_interpolation.npz`,
`Rat/hourly.csv`, and `Rat/unreleased_interpolation.npz`. Meter screening,
anomaly repair, imputation, hourly weather joins, cluster assignment, and
aggregation were performed by the AdaCycle-TimeXer project. These files
preserve the values used in the completed Fox/Rat experiments; they are not
original unaltered BDG2 measurements. Their SHA256 hashes are recorded in
`manifest.json`. The archived cleaning rules retain historical metadata
for an unused dataset; its data files are not included or required.

## Redistribution notes

Retain original attribution, license information, and modification notices
when redistributing these datasets. The original data authors retain their
rights; publication here does not imply their endorsement of this project.
