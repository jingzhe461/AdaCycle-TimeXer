# AdaCycle-TimeXer

Datasets for the AdaCycle-TimeXer energy load forecasting project.

本仓库目前发布原始数据和清洗后的实验数据，重复备份仅保留一份。代码暂未发布。

## Download / 下载

**[Download all data packages from Releases / 进入数据下载页](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/tag/datasets-v1.0.0)**

| Package / 数据包 | Data files / 数据文件数 | Download size / 下载大小 |
| --- | ---: | ---: |
| [bdg2-source.zip](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/download/datasets-v1.0.0/bdg2-source.zip) | 18 | 258.28 MiB |
| [panama-source.zip](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/download/datasets-v1.0.0/panama-source.zip) | 1 | 3.82 MiB |
| [adacycle-processed.zip](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/download/datasets-v1.0.0/adacycle-processed.zip) | 17 | 5.33 MiB |

- **bdg2-source.zip**: 18 original local BDG2 CSV files, including raw and
  upstream-cleaned meter readings, metadata and weather. 原始数据集合包含上游
  已提供的 cleaned 版本，文件内容保持本地原样。
- **panama-source.zip**: the project's original `continuous dataset.csv`
  (48,048 hourly rows). 项目保存的 Panama 原始连续数据。
- **adacycle-processed.zip**: Fox/Rat hourly data, cluster curves/counts,
  interpolation revision arrays, building clusters, cleaning metadata and
  splits, plus the processed Panama dataset. 清洗后的实验输入及相关元数据。

The data are attached to this repository's Release. GitHub's green
**Code → Download ZIP** button downloads the documentation only; use the
links above for the actual datasets. 大文件位于 Releases 附件中，绿色 Code
菜单下载的源码 ZIP 不包含这些数据包。

## Contents and use

Unzip the three packages into the same directory to obtain `bdg2/source/`,
`panama/source/`, and `processed/`. All dataset bytes are preserved from the
local project. No new cleaning, resampling, or training was performed for
this publication.

The current manuscript focuses on **Fox and Rat**. Panama is an additional
dataset retained in the project and is included separately for completeness.

Fox and Rat each contain 17,544 hourly records covering 2016–2017. Their
`hourly.csv` columns include timestamps, weather, total load (`load_kWh`) and
four cluster loads (`C1`–`C4`). Keep each site's `unreleased_interpolation.npz`
alongside `hourly.csv`: these arrays contain rolling-origin interpolation
revisions used by the existing project loader. The hourly CSV alone does not
describe the complete input-processing protocol.

Chronological split sizes:

| Dataset | Train hours | Validation hours | Test hours |
| --- | ---: | ---: | ---: |
| Fox / Rat (each) | 12,240 | 1,752 | 3,552 |
| Panama (processed) | 31,650 | 4,521 | 9,044 |

See `processed/splits.csv` and `processed/cleaning_rules.json` for recorded
boundaries and preprocessing metadata. Dataset availability alone does not
constitute a complete model reproduction package; training code is not part
of this release.

## Integrity / 文件校验

[SHA256SUMS.txt](SHA256SUMS.txt) lists the three ZIP checksums.
[DATA_MANIFEST.csv](DATA_MANIFEST.csv) lists each of the 36 dataset files,
its package, relative path, byte size and SHA-256 checksum.

On macOS/Linux, put `SHA256SUMS.txt` next to the ZIP files and run:

```sh
shasum -a 256 -c SHA256SUMS.txt
```

## Data sources and licenses / 来源与许可

These datasets originate from BDG2 and the Panama electricity-load dataset;
they are not claimed as newly collected data by this repository.
Read [DATA_SOURCES.md](DATA_SOURCES.md) for citations, upstream links,
licenses, and the distinction between source and project-derived data.
The original BDG2 repository license is preserved in
[BDG2-UPSTREAM-LICENSE.txt](BDG2-UPSTREAM-LICENSE.txt). Panama's original
dataset is published under CC BY 4.0. Original licenses and attribution
requirements continue to apply.
