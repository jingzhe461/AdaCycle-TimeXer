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

The bdg2-source.zip package preserves the 18 CSV files in this project's
local BDG2 source collection, including raw meter readings, upstream-cleaned
meter readings, building metadata, and weather. "Source" means the local
input collection; files ending in _cleaned.csv were already cleaned upstream.
Their contents were not changed for this release. This is not a mirror of
the complete upstream repository or a claim of byte identity to its latest version.

Fox and Rat hourly files and clustering/cleaning metadata in
adacycle-processed.zip are project-derived data: meter screening, anomaly
repair, imputation, hourly weather joins, cluster assignment and aggregation
were performed by the AdaCycle-TimeXer project. They are not original
unaltered BDG2 measurements. Existing values are preserved in this release.

## Panama short-term electricity load forecasting

Original contributor: Ernesto Aguilar Madrid.
Aguilar Madrid, E. (2021). Short-term electricity load forecasting (Panama case
study), Mendeley Data, V1. https://doi.org/10.17632/byx7sztj59.1
Original dataset: https://data.mendeley.com/datasets/byx7sztj59/1
Kaggle listing: https://www.kaggle.com/datasets/ernestojaguilar/shortterm-electricity-load-forecasting-panama
License: Creative Commons Attribution 4.0 International (CC BY 4.0).
https://creativecommons.org/licenses/by/4.0/

Related publication: Aguilar Madrid, E.; Antonio, N. (2021). Short-Term
Electricity Load Forecasting with Machine Learning. Information 12(2), 50.
https://doi.org/10.3390/info12020050

panama-source.zip contains this project's unchanged local copy of
continuous dataset.csv (48,048 hourly rows). It is not the complete original
dataset release with all associated spreadsheets and forecasts.
The project-derived Panama.csv is truncated before 2020-03-01 and has a
chronological split column added; its 45,215 rows and split sizes are
recorded in cleaning_rules.json and splits.csv. Panama is included as an
additional dataset retained in the project; the current manuscript focuses
on the BDG2 Fox and Rat sites.

## Redistribution notes

Retain original attribution, license information, and modification notices
when redistributing these datasets. The original data authors retain their
rights; publication here does not imply their endorsement of this project.
No training code, model weights, prediction outputs, or manuscript files are
included in these data packages.
