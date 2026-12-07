# AdaCycle-TimeXer

BDG2电力负荷预测的实验代码、数据及已完成结果。包含主模型、五个基线、三个消融、五个训练种子，以及论文第3.7节/Fig.7的可解释性计算与结果。组织方式参考[FA-M2TN](https://github.com/shuhaochen618-svg/FA-M2TN)，数据处理、模型、训练/评估与解释计算按功能分开，通过`run.py`统一调用。仓库共47个文件，其中21个Python文件。

本页直接展示[五种子实验结果](#实验结果)和[可解释性分析及SHAP Top-10结果](#可解释性分析)。

## 获取代码与原始数据

优先下载[当前仓库源码](https://github.com/jingzhe461/AdaCycle-TimeXer)（“Code → Download ZIP”或克隆）。当前版本包含统一入口、全部实验结果、5个处理后输入、天气/建筑原始表，以及论文代表案例的解释结果和冻结权重，可以直接运行模型或校验解释结果。

**[原数据全量Release包 experiments-v1.0.0](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/download/experiments-v1.0.0/AdaCycle-TimeXer_code_data_results.zip)**（约140 MB、38个文件）继续保留，附[SHA256校验文件](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/download/experiments-v1.0.0/AdaCycle-TimeXer_code_data_results.zip.sha256)。这是旧版代码、数据与结果归档，代码仍使用旧的独立脚本入口，未集成本次可解释性模块。需要重建原始数据时，先下载当前源码，再从该Release包取出`data/raw/electricity.csv`与`data/raw/electricity_cleaned.csv`放入当前项目同名目录；这两张电力表超过100 MiB，未直接纳入Git。其余数据已在当前仓库提供，Release中的`data/processed`与当前仓库逐字节一致。不要用旧Release代码覆盖当前源码。

此前的[数据归档版datasets-v1.0.0](https://github.com/jingzhe461/AdaCycle-TimeXer/releases/tag/datasets-v1.0.0)继续保留。[DATA_MANIFEST.csv](DATA_MANIFEST.csv)和[SHA256SUMS.txt](SHA256SUMS.txt)对应该旧版数据归档；本次实验版的输入与结果校验以[manifest.json](manifest.json)为准。数据来源与署名见[DATA_SOURCES.md](DATA_SOURCES.md)，BDG2原始许可见[BDG2-UPSTREAM-LICENSE.txt](BDG2-UPSTREAM-LICENSE.txt)。

## 实验设置

| 项目 | 固定设置 |
| --- | --- |
| 站点 | Fox、Rat |
| 历史窗口 | 168小时 |
| 预测步长 | 24、48、96、168小时 |
| 训练种子 | 42、2024、2025、777、1234 |
| 主实验 | AdaCycle-TimeXer、CycleNet、TimeXer、DAG、GCGNet、CrossLinear，共240项 |
| 消融 | w/o-RCF、w/o-Cluster、StaticCycle，共120项 |
| 主模型和消融选epoch | 验证集峰值加权Huber＋显式L2最小 |
| 五基线选epoch | 验证集总负荷MAE最小 |

## 目录

当前Git仓库共47个文件、21个Python文件。训练、预处理与解释入口合并到`run.py`，可解释性说明并入本页，专项测试并入`tests/test_core.py`；数值算法保留独立模块。两张大电力表从上述旧版Release获取，不计入47个文件。以下省略各包的`__init__.py`、`.gitattributes`及4个既有数据来源、许可与旧版校验文件；数据文件明细见“数据”一节。

```text
AdaCycle-TimeXer/
├── run.py                    # 训练/测试/汇总、prepare-data、explain统一入口
├── adacycle/
│   ├── config.py             # 固定实验协议与模型参数
│   ├── training.py           # 损失、早停、恢复和数值重试
│   ├── evaluation.py         # 冻结权重测试与逐种子汇总
│   ├── study.py              # 并行调度、签名与冻结
│   ├── utils.py              # 批次缓存、文件操作和校验
│   ├── interpretability.py   # 三分量分解、周期系数与分组SHAP计算
│   ├── data/
│   │   ├── dataset.py        # 起报时刻安全的输入窗口
│   │   └── preprocess.py     # 清洗、特征、聚类和聚合
│   └── models/
│       ├── adacycle.py        # 主模型与三个消融
│       ├── baselines.py       # 五个基线的统一适配
│       ├── layers.py          # 共用网络层
│       ├── cyclenet.py
│       ├── timexer.py
│       ├── dag.py
│       ├── gcgnet.py
│       └── crosslinear.py
├── data/
│   ├── raw/                  # 天气/建筑表；两张电力表从Release获取
│   └── processed/            # 正式实验使用的5个处理后文件
├── results/
│   ├── test_metrics.csv      # 1680行完整精度测试指标
│   ├── run_summary.csv       # 360项任务的训练摘要与签名
│   └── interpretability/
│       ├── manifest.json     # 40组解释任务索引、来源与文件哈希
│       └── Fox/H24/seed42/
│           ├── best.pt                   # 论文代表案例原冻结权重，约2 MB
│           ├── decomposition.csv         # 240小时的三分量、预测及实测值
│           ├── cycle_prototypes.csv      # 两条24小时标准化周期原型
│           ├── cycle_coefficients.csv    # 240小时×4簇的alpha、gamma
│           ├── grouped_shap.csv          # 6048行归因及蒙特卡洛标准误
│           └── grouped_ranking.csv       # 21组的平均绝对贡献
├── tests/test_core.py        # 核心实验与可解释性检查
├── manifest.json             # 原始/处理后数据哈希、基线来源与结果核验
├── requirements.txt
├── THIRD_PARTY_LICENSES.txt
├── .gitignore
└── README.md
```

## 安装

支持Linux/macOS，建议Python 3.11或3.12。原实验环境为Python 3.12.3、PyTorch 2.8.0+cu128、NumPy 1.26.4、Pandas 2.2.3、scikit-learn 1.4.2。CUDA构建需适配本机驱动；Windows使用WSL2。训练、评估、预处理与解释计算共用`requirements.txt`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## 运行

只查看计划，或核对已完成实验的输入：

```bash
python run.py --stage plan --suite all
python run.py --stage check-data
```

统一脚本支持完整360项、模型比较240项、消融120项，分别使用独立输出目录：

```bash
python run.py --stage all --suite all --output ./outputs/all --device cuda
python run.py --stage all --suite comparison --output ./outputs/comparison --device cuda
python run.py --stage all --suite ablations --output ./outputs/ablations --device cuda
```

单项训练，再独立测试：

```bash
python run.py --stage train --sites Fox --horizons 24 --seeds 42 \
  --models AdaCycle-TimeXer \
  --output ./outputs/fox24_seed42 --device cuda
python run.py --stage test \
  --output ./outputs/fox24_seed42 --device cuda
```

默认读取包内`data/processed`，无需额外配置数据路径；使用其他数据目录时传入`--data-root`。默认`--workers 1 --threads 2 --cache gpu`；显存充足时可增加worker，缓存不足时可用`--cache off`。已有`study_plan.json`时，省略范围参数会读取原计划。先完成所选计划的全部训练并冻结，再测试；完成标记和文件哈希用于验签、跳过已完成任务及恢复中断训练。

训练与测试保持相同环境、线程数、设备及缓存设置。代码、输入或参数改变后使用新输出目录。本包的模块和签名经过整理，不直接接续旧服务器目录的源码签名。

新运行产物默认写入`outputs/`。测试完成后生成逐种子CSV，也可用`--stage summary`配合同一`--data-root`和`--output`再次导出。`results/`保存随包公布的既有实验结果。

## 数据

旧版Release完整包包含本项目所需的BDG2原始电力、天气、建筑信息及上游清洗电力表，以及正式实验使用的Fox/Rat处理后序列。当前Git仓库直接提供5个处理后文件和原始天气/建筑表，两张电力表需从Release获取。9个数据文件均直接复制自已有数据与实验归档，未重新清洗。正式实验的两份结果CSV保留原始字节；完整指标和训练摘要保存在`results/`。当前版本另提供论文Fox/H24/seed42代表案例的冻结权重与5份解释CSV，未打包其余训练权重或全部逐点预测数组。

```text
data/
├── raw/
│   ├── electricity.csv         # 未经上游清洗的电力表（Release完整包）
│   ├── electricity_cleaned.csv # 预处理实际读取的上游电力表（Release完整包）
│   ├── weather.csv             # 原始天气表
│   └── metadata.csv            # 建筑、电表与站点信息
└── processed/
    ├── cleaning_rules.json     # 已完成清洗的规则、原始输入哈希与记录
    ├── Fox/
    │   ├── hourly.csv          # Fox簇负荷、总负荷与天气小时序列
    │   └── unreleased_interpolation.npz # 起报时刻插值修订
    └── Rat/
        ├── hourly.csv          # Rat簇负荷、总负荷与天气小时序列
        └── unreleased_interpolation.npz # 起报时刻插值修订
```

`electricity_cleaned.csv`虽带有“cleaned”字样，仍是本项目预处理的上游输入，因此放在`data/raw`；`data/processed`才是本项目清洗、聚类与聚合后的正式实验输入。`electricity.csv`保留更原始的电力记录，不替换既定流程所读取的`electricity_cleaned.csv`。

每站点包含从2016-01-01 00:00开始的17,544个连续本地小时，无时区转换。训练/验证/测试长度为12,240/1,752/3,552；验证和测试目标窗完全落在对应划分内，历史可跨入前一划分。

`hourly.csv`以`timestamp`为索引，必要列为`C1,C2,C3,C4,load_kWh,airTemperature,dewTemperature,windSpeed,cloudCoverage,seaLvlPressure`。四簇之和须等于总量，负荷非负且必需值有限。

`unreleased_interpolation.npz`包含`columns`和`delta`，后者形状为`[17544, 3, 列数]`，修正各起报点最近3个历史小时中当时尚不可知的双侧插值，同时覆盖负荷和天气列。该文件是原实验输入的一部分，不能省略或用全零数组替代；方向和索引见`adacycle.data.dataset.Data.batch`与`adacycle.data.preprocess.unresolved_delta`。

训练期拟合标准化、历史统计和峰值阈值；各模型种子沿用同一K=4聚类标签。`manifest.json`的`inputs`字段记录5个正式处理后输入的SHA256，`raw_data`记录4个原始来源文件的SHA256、大小与用途。3个实际预处理输入的哈希也与`data/processed/cleaning_rules.json`中的记录一致。

`cleaning_rules.json`为原实验归档文件，保留了历史Panama数据的记录；本包的Fox/Rat实验与预处理不依赖该数据，因此未加入对应的`continuous dataset.csv`。

### 从原始BDG2重建

先按“获取代码与原始数据”一节将Release的两张电力表加入当前源码的`data/raw`，所需的`electricity_cleaned.csv`、`weather.csv`、`metadata.csv`即已齐全。保留全体建筑供训练期聚类，不要先截取Fox/Rat来重拟合K-means。直接运行模型可使用已有`data/processed`；只有需要重建预处理时才运行下列命令，并输出到新目录：

```bash
python run.py prepare-data --raw-root ./data/raw \
  --output ./outputs/rebuilt_processed --workers 4
```

入口沿用Pandas数值路径：缺失处理、故障电表筛选、滚动STL异常修复、训练期10维行为特征与24小时形状特征、K-means++及起报时刻插值修订。输出必须是新目录。

聚类候选K为2到8，选择约束为K>3；聚类初始化种子为42/2024/2025/2026/777，标签取42。这里的2026仅用于既定聚类诊断，与五个模型训练种子不同。四簇标签表示行为群，不等同于四种纯建筑用途。重建时若上游数据、包版本或序列化元数据改变，应记录输入差异并使用独立结果目录。

## 模型与训练口径

主模型：历史残差patch编码、动态周期分支、天气/日历外生注意力和簇特征融合；预测为未来动态周期与残差之和。D=128、8头、2层、patch24、dropout0.1、条件维32，无新增逐token FFN。

主模型及三个消融：AdamW、LR=5e-4、weight_decay=1e-4、显式L2=1e-4、batch128、最多50轮、patience8、余弦学习率；峰值附加权重0.5。峰值阈值来自各目标训练期90%分位。验证目标按样本加权（含尾批），L2计一次。显式L2与AdamW衰减均保留。

| 基线 | LR | batch | 最大轮数 / patience | 调度 |
| --- | ---: | ---: | --- | --- |
| CycleNet | 5e-3 | 64个多通道起点 | 30 / 5 | cycle_type3，0.8 |
| TimeXer | 1e-4 | 4个目标窗口 | 10 / 3 | type1 |
| DAG | 1e-3 | 64个目标窗口 | 50 / 5 | type3，0.9 |
| GCGNet | 1e-4 | 32个目标窗口 | 50 / 5 | type3，0.9 |
| CrossLinear | 1e-3 | 8个目标窗口 | 10 / 3 | type1 |

基线使用Adam及各自损失/归一化。GCGNet额外保留已完成实验中的工程稳定性规则：梯度上限100、有限梯度范数溢出的FP64回退；仅发生FloatingPointError时从相同seed初态以LR/10重试一次，保存所有失败记录，采用第一个数值正常完成的尝试。这些是本项目干预，不属于上游原生配置。

三个消融：w/o-RCF去掉动态周期；w/o-Cluster改为直接预测总量并移除簇嵌入/融合支路；StaticCycle使用可学习168小时静态周期。

主模型、三个消融、DAG和GCGNet使用目标时刻实测天气（oracle）；TimeXer和CrossLinear使用历史天气/日历，CycleNet使用历史负荷和周期。未来负荷只作训练标签或评估目标。

## 可解释性分析

对应论文第3.7节和Fig.7的解释计算已并入当前工程。代表案例为 **Fox、H=24 h、模型训练种子42**：[案例目录](results/interpretability/Fox/H24/seed42)完整提供原冻结权重[best.pt](results/interpretability/Fox/H24/seed42/best.pt)（约2 MB）及下表的5份CSV，共6个文件。计算代码为[adacycle/interpretability.py](adacycle/interpretability.py)，复用核心模型、数据加载器与5个处理后输入，只读取冻结权重，不重新训练或选择权重。本版保留解释计算与结果，不包含绘图代码。

### 四项分析与结果文件

| 论文分析项 | 计算函数与方法 | 结果CSV |
| --- | --- | --- |
| Fig.7(a)：三分量分解 | `decomposition_window()`、`decomposition_tables()`；分离calendar base、modulation、residual | [decomposition.csv](results/interpretability/Fox/H24/seed42/decomposition.csv)：连续240小时的分量、预测与实测负荷 |
| Fig.7(b)：双周期原型 | `decomposition_tables()`；读取两条已训练的标准化周期原型 | [cycle_prototypes.csv](results/interpretability/Fox/H24/seed42/cycle_prototypes.csv)：两条24小时原型 |
| Fig.7(c)：日历门控与幅值系数 | `decomposition_tables()`；导出每个目标时刻、每簇的alpha和gamma | [cycle_coefficients.csv](results/interpretability/Fox/H24/seed42/cycle_coefficients.csv)：240小时×4簇，共960行 |
| Fig.7(d)：分组SHAP与重要性 | `ForecastAdapter`、`permutation_shap()`、`grouped_shap_tables()`；21组Permutation SHAP | [grouped_shap.csv](results/interpretability/Fox/H24/seed42/grouped_shap.csv)：6048行贡献与标准误；[grouped_ranking.csv](results/interpretability/Fox/H24/seed42/grouped_ranking.csv)：21组平均绝对贡献 |

分解、原型、系数与排序这4份CSV保留原文件字节。`grouped_shap.csv`从原`grouped_and_temporal_SHAP.csv`筛选`scheme=grouped`、`sample_type=uniform`、`reference_quantile=0.5`，保留每个选中字段的原始字符串。来源、变换及哈希见[解释结果manifest](results/interpretability/manifest.json)。

### SHAP Top-10原始结果

下表直接取上述`grouped_ranking.csv`中21组的前10名，按`mean_abs_contribution`降序排列，保留CSV的原始数值精度。每个值为12个测试起点×24个预测步的平均绝对贡献，单位为kWh，仅描述这一代表检查点。

| 排名 | 特征组（原CSV名称） | mean_abs_contribution（kWh） |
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

### 校验与计算

解释入口为`python run.py explain`，提供`verify`、`plan`、`compute`三个阶段，共用已安装的`requirements.txt`依赖：

```bash
# 核对5个处理后输入、论文案例的5份CSV和内置检查点
python run.py explain --stage verify

# 查看全部40组已完成主模型解释任务索引，不启动计算
python run.py explain --stage plan

# 默认Fox/H24/seed42，读取内置best.pt，输出到新目录
python run.py explain --stage compute \
  --output ./outputs/xai_recomputed --device cpu

# 校验新计算的结果及其完成记录
python run.py explain --stage verify --xai-root ./outputs/xai_recomputed
```

新生成的5份CSV位于`outputs/xai_recomputed/Fox/H24/seed42/`，同时保存`numerical_checks.json`与包含文件哈希、方法配置的`complete.json`。已有任务输出目录会被拒绝覆盖。`--data-root`可指定同一版本的处理后输入，`--device`支持`cpu`、`cuda`、`auto`，`--threads`默认2；计算默认使用CPU。

### 数学与数据口径

**三分量分解。** 连续十日窗口只按日历和实测温度选择，不按模型误差挑选。论文案例为2017-08-31 00:00至2017-09-09 23:00，每日00:00起报并拼接前24步。反标准化时，训练均值只分配给calendar base，modulation和residual只乘训练标准差；四簇求和后满足`forecast = base + modulation + residual`。CSV负荷单位为kWh，论文Fig.7(a)使用MWh。

**原型与系数。** 原型保留标准化数值。prototype 0/1的工作日/休息日含义仅用于论文代表检查点，不自动推广到其他检查点。Fig.7(c)按目标时间分别对四簇alpha、gamma取算术平均；日历门控alpha在各簇共享。原`cycle_coefficients.csv`**没有beta列**，beta参与内部调制计算，但未作为独立列导出。

**SHAP参考窗口。** 先筛选与解释起点具有相同钟点的训练起点，再取按时间排列、从0计数的索引`round((N-1)*0.5)`对应的真实窗口。该reference是**同钟点训练起点的中间位置窗口，不是逐特征中位数**。论文中“training-set same-hour medians”的措辞与这一实现存在区别，复核时以此处算法及代码为准。

**分组与采样。** 21个互不重叠的特征组包括7个历史负荷日、5类天气的历史/未来窗口共10组，以及4类日历组。12个均匀测试起点与十日分解展示窗口是两套采样。每个起点使用16次随机排列，排列种子固定为42，和模型训练种子是不同参数；联盟评估批量固定为32。论文案例共有`12 × 24 × 21 = 6048`行归因，每组包含288个预测步，解释目标为四簇物理负荷预测之和。贡献及蒙特卡洛标准误的单位均为kWh；标准误反映排列估计误差，不是五个训练种子的波动。

替换原始输入后，重新计算热特征与历史负荷统计；窗口前EMA状态、簇标识和时间索引保持固定。未来负荷单元不属于解释特征。模型沿用正式实验的实测未来天气，即oracle/known-weather设置；分解与SHAP是对固定模型的诊断，不建立天气或日历对实际用电的因果关系。

### 40组索引与数值复核

原归档已逐项核验**40个冻结检查点、200份对应CSV**，覆盖Fox/Rat×4个步长（24/48/96/168）×5个训练种子（42/2024/2025/777/1234）。[解释结果manifest](results/interpretability/manifest.json)保留全40组的来源和哈希索引；当前仓库只内置论文代表案例的6个文件，其余39组的结果与权重留在原归档。40组均为完整主模型的解释任务，不包含基线或消融解释结果。

其他已完成案例可提供索引中哈希匹配的原`best.pt`重新计算，例如：

```bash
python run.py explain --stage compute \
  --site Rat --horizon 168 --seed 1234 \
  --checkpoint ./checkpoints/Rat/H168/seed1234/best.pt \
  --output ./outputs/xai_rat168_seed1234 --device cuda

python run.py explain --stage verify \
  --site Rat --horizon 168 --seed 1234 \
  --xai-root ./outputs/xai_rat168_seed1234
```

SHAP使用所选horizon的全部预测步；十日分解仍拼接每日起报的前24步。权重和处理后输入须通过原记录的哈希校验。

已完整验证论文案例的12个起点：CPU重算相对原归档SHAP的单条贡献最大绝对差为0.001709 kWh，组平均绝对贡献最大差为0.000138 kWh，Top-10排名一致；分解预测最大差为0.003 kWh，原型值完全相同。不同设备与数值库可能产生轻微浮点差异，随仓库提供的原实验CSV未被重算值替换，原值以文件及其哈希为准。论文未采用的IG、时间分组/峰值SHAP及注意力热图未纳入本版。

## 实验结果

以下为2026年11月已完成的正式测试结果，逐一保留五个种子，不自动平均或挑选最佳种子。**每个单元格为总负荷MAE / RMSE（kWh），仅展示时四舍五入至两位小数，越小越好。** 消融表中的完整模型复用同种子的主实验结果。

- [test_metrics.csv](results/test_metrics.csv)：1680行，保留原始精度、总负荷与各目标的MAE、RMSE、标准化误差、MAPE、NMAE和Peak_MAE。
- [run_summary.csv](results/run_summary.csv)：360行，记录最佳epoch、验证选择指标、实际学习率、数值重试次数、来源与签名。
- [manifest.json](manifest.json)的`results`字段：原实验来源、核验范围和两个结果文件的哈希。

指标按全部起报点与预测步计算，测试窗可重叠。Peak_MAE使用测试段自身的90%分位，MAPE跳过零分母，NMAE以测试目标值极差归一化。w/o-ExoAtt和12月4日新增实验不在发布范围中；论文可解释性计算与代表结果已纳入当前版本，详见上节。本次整理不重跑正式实验；随包指标保持原始记录。

<details>
<summary>种子 42：主实验与三个消融</summary>

### 主实验：主模型与五个基线

| 站点 / 步长 | AdaCycle-TimeXer | CycleNet | TimeXer | DAG | GCGNet | CrossLinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fox / 24h | 313.61 / 501.40 | 383.46 / 640.09 | 409.98 / 643.29 | 324.51 / 516.22 | 347.46 / 533.25 | 313.98 / 478.17 |
| Fox / 48h | 346.36 / 549.49 | 436.99 / 721.48 | 480.69 / 739.80 | 388.19 / 608.90 | 355.54 / 545.50 | 367.83 / 569.01 |
| Fox / 96h | 385.49 / 603.82 | 496.43 / 800.36 | 556.31 / 839.27 | 460.34 / 713.78 | 470.48 / 695.30 | 453.08 / 720.43 |
| Fox / 168h | 430.53 / 648.54 | 541.80 / 848.52 | 593.48 / 854.58 | 505.65 / 796.02 | 482.66 / 725.99 | 500.84 / 790.72 |
| Rat / 24h | 897.36 / 1201.14 | 1085.94 / 1522.37 | 1184.68 / 1608.70 | 1001.89 / 1392.30 | 1018.13 / 1379.12 | 1023.75 / 1399.84 |
| Rat / 48h | 1055.46 / 1411.69 | 1400.48 / 1914.21 | 1480.96 / 2009.40 | 1372.36 / 1844.14 | 1189.18 / 1676.09 | 1378.51 / 1887.86 |
| Rat / 96h | 1153.76 / 1558.54 | 1765.47 / 2352.83 | 1900.34 / 2551.14 | 1758.38 / 2345.37 | 1571.22 / 2112.52 | 1817.55 / 2447.71 |
| Rat / 168h | 1266.81 / 1718.94 | 2078.31 / 2755.78 | 2298.46 / 3071.35 | 2030.32 / 2715.50 | 2163.08 / 2831.29 | 2113.98 / 2855.69 |

### 三个消融

| 站点 / 步长 | AdaCycle-TimeXer | AdaCycle-w/o-RCF | AdaCycle-w/o-Cluster | AdaCycle-StaticCycle |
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
<summary>种子 2024：主实验与三个消融</summary>

### 主实验：主模型与五个基线

| 站点 / 步长 | AdaCycle-TimeXer | CycleNet | TimeXer | DAG | GCGNet | CrossLinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fox / 24h | 314.43 / 495.95 | 377.76 / 634.85 | 401.94 / 625.34 | 325.80 / 520.92 | 331.97 / 527.63 | 313.28 / 477.68 |
| Fox / 48h | 350.35 / 553.78 | 434.57 / 718.86 | 468.02 / 737.02 | 395.65 / 624.23 | 417.23 / 632.90 | 364.86 / 563.97 |
| Fox / 96h | 398.36 / 619.26 | 496.54 / 800.06 | 549.45 / 832.67 | 446.76 / 697.86 | 477.35 / 714.80 | 448.32 / 712.91 |
| Fox / 168h | 451.73 / 659.72 | 540.55 / 845.73 | 593.02 / 857.22 | 516.75 / 802.61 | 489.68 / 746.42 | 502.66 / 789.41 |
| Rat / 24h | 972.47 / 1411.91 | 1092.98 / 1535.15 | 1145.34 / 1571.15 | 1016.41 / 1384.05 | 964.43 / 1318.03 | 1041.80 / 1424.29 |
| Rat / 48h | 1159.62 / 1657.97 | 1406.67 / 1925.97 | 1499.27 / 2052.83 | 1422.20 / 1908.47 | 1243.83 / 1723.93 | 1371.78 / 1887.02 |
| Rat / 96h | 1476.35 / 2019.64 | 1784.64 / 2376.62 | 1886.39 / 2528.09 | 1734.05 / 2295.89 | 1842.88 / 2427.26 | 1868.15 / 2533.45 |
| Rat / 168h | 1197.72 / 1617.39 | 2088.11 / 2768.26 | 2351.04 / 3138.59 | 2215.24 / 2868.20 | 2051.89 / 2735.76 | 2160.54 / 2949.98 |

### 三个消融

| 站点 / 步长 | AdaCycle-TimeXer | AdaCycle-w/o-RCF | AdaCycle-w/o-Cluster | AdaCycle-StaticCycle |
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
<summary>种子 2025：主实验与三个消融</summary>

### 主实验：主模型与五个基线

| 站点 / 步长 | AdaCycle-TimeXer | CycleNet | TimeXer | DAG | GCGNet | CrossLinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fox / 24h | 316.02 / 501.01 | 380.44 / 638.01 | 399.11 / 615.60 | 334.35 / 525.29 | 334.68 / 517.73 | 314.79 / 478.58 |
| Fox / 48h | 363.00 / 581.81 | 434.85 / 718.33 | 479.82 / 743.12 | 373.99 / 590.35 | 382.73 / 582.05 | 366.40 / 566.24 |
| Fox / 96h | 410.66 / 651.96 | 495.69 / 800.00 | 546.83 / 818.52 | 465.98 / 737.00 | 498.59 / 766.10 | 456.13 / 727.07 |
| Fox / 168h | 500.02 / 724.37 | 536.16 / 841.52 | 591.36 / 849.23 | 509.69 / 793.98 | 481.99 / 716.95 | 499.77 / 781.52 |
| Rat / 24h | 846.14 / 1136.35 | 1085.36 / 1522.42 | 1163.11 / 1617.76 | 1041.33 / 1410.59 | 1008.91 / 1369.38 | 1021.24 / 1395.87 |
| Rat / 48h | 1014.79 / 1362.68 | 1398.26 / 1909.65 | 1493.54 / 2042.27 | 1348.68 / 1815.04 | 1246.74 / 1719.35 | 1369.97 / 1872.12 |
| Rat / 96h | 1173.66 / 1589.61 | 1758.88 / 2341.90 | 1869.92 / 2498.31 | 1856.43 / 2401.22 | 1696.92 / 2261.64 | 1816.96 / 2457.15 |
| Rat / 168h | 1285.18 / 1719.18 | 2084.87 / 2769.69 | 2308.44 / 3085.19 | 2173.53 / 2883.02 | 1856.67 / 2476.57 | 2138.89 / 2927.68 |

### 三个消融

| 站点 / 步长 | AdaCycle-TimeXer | AdaCycle-w/o-RCF | AdaCycle-w/o-Cluster | AdaCycle-StaticCycle |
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
<summary>种子 777：主实验与三个消融</summary>

### 主实验：主模型与五个基线

| 站点 / 步长 | AdaCycle-TimeXer | CycleNet | TimeXer | DAG | GCGNet | CrossLinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fox / 24h | 324.06 / 512.90 | 376.78 / 634.14 | 401.83 / 625.68 | 331.78 / 529.78 | 318.42 / 513.41 | 312.53 / 474.74 |
| Fox / 48h | 351.04 / 557.07 | 440.42 / 725.50 | 484.72 / 743.54 | 382.03 / 604.38 | 357.50 / 556.49 | 367.71 / 570.47 |
| Fox / 96h | 394.60 / 621.59 | 494.28 / 797.42 | 558.95 / 839.83 | 460.84 / 727.61 | 474.73 / 703.40 | 448.59 / 714.11 |
| Fox / 168h | 473.56 / 681.94 | 537.89 / 843.30 | 598.22 / 863.33 | 505.16 / 802.79 | 674.25 / 948.04 | 506.84 / 793.89 |
| Rat / 24h | 869.20 / 1173.34 | 1098.69 / 1537.95 | 1175.84 / 1610.04 | 1013.35 / 1377.95 | 979.58 / 1344.83 | 1062.32 / 1433.17 |
| Rat / 48h | 1041.85 / 1398.63 | 1421.73 / 1938.16 | 1467.11 / 1978.92 | 1284.11 / 1752.95 | 1301.24 / 1756.48 | 1368.39 / 1876.93 |
| Rat / 96h | 1135.89 / 1535.24 | 1767.29 / 2353.48 | 1927.91 / 2538.64 | 1799.11 / 2390.88 | 1631.58 / 2196.68 | 1843.91 / 2455.79 |
| Rat / 168h | 1295.16 / 1733.24 | 2076.80 / 2755.80 | 2292.28 / 3037.56 | 2112.62 / 2770.57 | 2150.87 / 2848.19 | 2117.78 / 2883.06 |

### 三个消融

| 站点 / 步长 | AdaCycle-TimeXer | AdaCycle-w/o-RCF | AdaCycle-w/o-Cluster | AdaCycle-StaticCycle |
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
<summary>种子 1234：主实验与三个消融</summary>

### 主实验：主模型与五个基线

| 站点 / 步长 | AdaCycle-TimeXer | CycleNet | TimeXer | DAG | GCGNet | CrossLinear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fox / 24h | 314.26 / 500.43 | 376.82 / 634.15 | 390.69 / 613.39 | 324.86 / 514.86 | 314.29 / 494.03 | 312.09 / 475.62 |
| Fox / 48h | 342.53 / 545.48 | 437.71 / 719.43 | 472.75 / 741.65 | 374.37 / 589.79 | 377.33 / 578.26 | 367.23 / 567.23 |
| Fox / 96h | 402.46 / 638.78 | 497.97 / 802.27 | 551.09 / 829.45 | 454.63 / 708.90 | 451.20 / 686.74 | 448.98 / 719.41 |
| Fox / 168h | 517.26 / 734.76 | 537.37 / 843.23 | 593.62 / 853.56 | 518.31 / 812.37 | 517.10 / 745.94 | 519.54 / 808.82 |
| Rat / 24h | 869.98 / 1169.15 | 1080.89 / 1513.44 | 1177.83 / 1600.58 | 1039.86 / 1412.23 | 940.91 / 1283.24 | 1018.73 / 1396.96 |
| Rat / 48h | 1054.62 / 1410.21 | 1390.38 / 1904.01 | 1484.39 / 2003.08 | 1301.02 / 1747.19 | 1364.43 / 1838.63 | 1386.96 / 1896.68 |
| Rat / 96h | 1084.77 / 1470.32 | 1764.94 / 2353.79 | 1878.18 / 2503.72 | 1720.86 / 2332.23 | 1730.32 / 2350.90 | 1810.84 / 2443.83 |
| Rat / 168h | 1364.00 / 1835.16 | 2070.98 / 2752.26 | 2344.24 / 3146.44 | 2125.17 / 2794.11 | 2193.31 / 2870.92 | 2138.04 / 2879.30 |

### 三个消融

| 站点 / 步长 | AdaCycle-TimeXer | AdaCycle-w/o-RCF | AdaCycle-w/o-Cluster | AdaCycle-StaticCycle |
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

## 来源与整理

代码采用已完成实验的最终配置。协议与固定参数、基线适配、数据清洗与预处理、测试与汇总、批次与文件工具分别合并；每个基线集中为一个模块，共用网络层集中到`models/layers.py`。训练损失、验证早停、数值重试和输入的时间边界属于实验定义，保留完整实现。

目录及README结果展示方式参考[FA-M2TN](https://github.com/shuhaochen618-svg/FA-M2TN)，模型实现来自本项目与下列固定版本基线。完整提交、参数脚本和历史来源哈希集中在`manifest.json`的`baselines`字段；历史哈希用于标识原始来源，整理后的模块路径见上方目录。

| 实现 | 固定提交 | 许可证记录 |
| --- | --- | --- |
| [CycleNet](https://github.com/ACAT-SCUT/CycleNet) | `d807e51fc2dcd143885ee639d97965a7ab0926f4` | Apache-2.0 |
| [TimeXer](https://github.com/thuml/TimeXer) | `76011909357972bd55a27adba2e1be994d81b327` | 历史来源包未提供独立LICENSE |
| [DAG](https://github.com/decisionintelligence/DAG) | `0758990e2c73bb54138ea3e7b11a35cbc5476bcc` | MIT |
| [GCGNet](https://github.com/decisionintelligence/GCGNet) | `4c48c87402ea8a975c14889c6aaf74ecebff222a` | MIT |
| [CrossLinear](https://github.com/mumiao2000/CrossLinear) | `d22366e2f59ced560a02b2b1c7cc673e3c02a13f` | 该固定提交未附LICENSE |

已取得的三份许可证原文与来源标记合并在[THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt)，各实现保留原作者归属。本包没有为混合来源代码另行指定统一许可证。

CycleNet论文：Shengsheng Lin等，*CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns*，NeurIPS 2024。TimeXer论文：Yuxuan Wang等，*TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables*，NeurIPS 2024。
