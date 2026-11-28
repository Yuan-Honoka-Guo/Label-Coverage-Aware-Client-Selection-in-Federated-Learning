# 标签覆盖感知客户端选择：实现与实验复现

本目录包含 CIFAR-10 与 FashionMNIST 的完整联邦训练实现。正式实验为两个数据集、五种客户端划分、两种参与预算、两种可用性、四种选择方法和三个种子，共 **480 次 GPU 训练**。每次 500 轮。

**本次交付已完成**：在独立 Conda 环境 `label-coverage` 和 RTX 4090 上跑完全部 480 次训练，汇总为 160 个配置组。19 项测试、4 次真实数据 GPU 短训练及 960 次纯选择验证均已通过。已核验全部模型与日志，并在两个数据集各恢复一个模型，完整测试集准确率与保存日志完全一致；重新生成汇总的文件内容也完全一致。验收记录见 `results/validation/delivery.json`，简洁结果见 `results/SUMMARY.md`。

本说明中的命令均从本目录执行。目录可单独复制使用；Python 代码只依赖本目录内的模块和 `inputs/`。原始图像在目录外，运行输出全部在 `results/`。实际已完成的实验以 `results/SUMMARY.md`、每次运行的 `complete.json` 和 `results/core.log` 为准，不以预定任务数作为完成数。

## 1. 目录结构

```text
label_coverage_experiment/
  flsim/                   独立 Python 实现
  configs/                 核心网格、完整网格、消融与验证配置
  inputs/{cifar10,fashion_mnist}/
                           固定划分、可用性 trace、reference.json
  tests/                   自动化测试
  environment.yml          独立环境定义
  requirements-lock.txt    本次环境的精确 Python 包版本
  conda-explicit.txt        本次 Linux Conda 包的精确构建与下载地址
  run_core.sh               单实例、支持跳过已完成运行的正式实验入口
  REPRODUCE.md              本文
  results/
    accuracy.csv            所有配置的准确率汇总
    coverage.csv            所有配置的覆盖汇总
    SUMMARY.md              完成情况与预先指定配置的简表
    core_raw_logs.tar.gz    480 次正式运行的原始日志与配置
    core.log                正式批量运行输出
    grid_core.json          展开的 480 次实验配置
    runs/                   正式逐次配置、日志、模型、完成标记
    failed/                 重跑前保存的未完成运行
    validation/             测试记录、纯选择模拟、GPU 短训练
```

默认图像目录为本目录同级的 `datasets/`：

```text
datasets/
  cifar10/cifar-10-batches-py/
  fashion_mnist/*-idx*-ubyte.gz
```

GitHub 版本包含结果汇总、核心网格配置、验收记录和原始日志压缩包。模型权重、验证运行和失败记录保留在本地。原始图像可以重新下载。请保留 `inputs/` 中的固定划分与校验基准。

## 2. 从零创建独立 Conda 环境

需要 Linux、NVIDIA GPU 和支持 CUDA 12.4 的驱动。本次实际使用 RTX 4090、驱动 560.35.05；训练要求 CUDA，禁止自动回退 CPU。仅选择模拟和大部分单元测试可在没有 GPU 时运行。

```bash
conda env create -f environment.yml
conda activate label-coverage
python -m pip install -r requirements-lock.txt
nvidia-smi
python -c "import sys, torch; print(sys.executable); print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

核心版本为 Python 3.11、NumPy 1.26.4、PyTorch 2.6.0+cu124、Matplotlib 3.9.4。`requirements-lock.txt` 使用包名与版本固定依赖，不包含原机器的本地构建路径。`environment.yml` 是跨机器安装入口；`conda-explicit.txt` 固定本次 Linux Conda 二进制构建，可用于相同平台更严格的复现：

```bash
conda create -n label-coverage --file conda-explicit.txt
conda activate label-coverage
python -m pip install -r requirements-lock.txt
```

两套创建方式任选其一，不要在已有同名环境上重复创建。程序默认使用当前可见的第一张 GPU，单卡机器直接运行；多卡机器可在启动前设置 `CUDA_VISIBLE_DEVICES`。

```bash
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

程序同样会设置 CUBLAS 确定性配置，关闭 cuDNN benchmark 与 TF32，并启用 `torch.use_deterministic_algorithms(True)`。不同 GPU、驱动或 PyTorch 构建之间不承诺逐位一致，实际版本写入每次运行配置。

## 3. 下载图像与校验固定输入

```bash
python -m flsim prepare-data
python -m flsim check-inputs
```

`prepare-data` 使用以下官方来源，并先核对官方压缩文件 MD5：

- CIFAR-10 Python archive：<https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz>，MD5 `c58f30108f718f92721af3b95e74349a`。
- FashionMNIST：<https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion>，四个 gzip 的 MD5 定义在 `flsim/data.py`，与原仓库基准一致。

CIFAR-10 较大时从同一官方地址分成八段下载，校验 HTTP Range 与完整文件 MD5 后才解压；未完成的分段保留，重跑可复用。加载时另核对每个 CIFAR 训练/测试 batch 的 MD5，常数与 [torchvision 官方实现](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/datasets/cifar.py) 一致。FashionMNIST 直接读取已校验的 gzip IDX，不需要转换成图片。CIFAR 下标对应五个训练 batch 按编号拼接后的顺序。

指定其他图像目录时，准备与训练命令必须使用相同的参数：

```bash
python -m flsim prepare-data --data-root /absolute/path/to/datasets
python -m flsim run --dataset cifar10 --split rare_h05_seed0 --data-root /absolute/path/to/datasets --results-root results/example
```

`check-inputs` 使用原仓库各自的内容哈希算法核验两个数据集的全部固定划分与 trace，不重新生成文件。训练还会核对源标签顺序、训练/验证集完整隔离，以及每个 client 的实际 histogram 与固定 counts 一致。

## 4. 选择方法、探索与信息约束

每轮从本轮在线集合 `cand` 中无放回选择 `min(K, len(cand))` 个客户端。普通选择器仅接收客户端数、类别数、方法参数与种子；不能获得数据集对象、完整 counts、rare 元数据或未来 trace。

```python
selected = selector.select(t, cand, K)
# 客户端本地训练、等权聚合
selector.observe(t, selected, counts[selected])
```

方法定义：

| 方法 | 规则 |
|---|---|
| random | 在线集合中均匀随机选择 |
| coverage_greedy | 逐个选择增加最多当轮不同标签覆盖的客户端 |
| ours | 按最近连续缺席历史加权，再逐个最大化当轮新增加权标签覆盖 |
| class_balance_oracle | 预先知道全部 histogram，贪心最小化合并样本类别分布到均匀分布的平方距离 |

ours 的精确公式：选择第 t 轮之前，令 `d[c]` 表示截至第 t−1 轮标签 c 连续缺席的轮数，初始全为 0。设置：

```text
w[c] = 1 + min(d[c], W - 1)
gain(client | S) = Σ_c w[c] × 1[c 在该已知 client 中，且尚未被 S 的已知标签覆盖]
```

每次加入最高收益客户端，同一标签每轮只计一次。参与后，用真实合并 histogram 更新历史：出现的标签 `d=0`，未出现的标签 `d+=1`。主实验 W=10，W=1 与 coverage_greedy 完全等价；历史在整个训练期间持续更新，包括热身轮。

coverage_greedy 和 ours 共用以下探索规则：

1. 前 `ceil(N/K)` 轮为热身，优先随机选择在线未知客户端，不足 K 个时从剩余在线客户端随机补齐。热身计入 500 轮。
2. 此后只要有在线未知客户端，每轮随机探索一个，剩余名额按方法选择；全部发现后不再占用名额。
3. 未知客户端的 histogram 在本轮选择结束前不可见，因此该探索名额不贡献预测覆盖。实际参与后才更新知识与历史。
4. 所有并列最高收益使用独立 selector 随机流决胜。无人在线时模型不变，仍记录该轮并增长缺席历史。

oracle 不需要热身或探索。其第一个客户端也按分布均衡程度选择；之后对候选集合的合并原始样本 histogram 归一化，最小化 `Σ_c (p[c] - 1/10)^2`。这是类别平衡的上界式基线，**不是 Fed-CBS 论文的精确复现**；其信息条件优于其他三种方法。

## 5. 模型、训练预算与随机性

| 参数 | 正式实验值 |
|---|---|
| 总客户端数 | 100 |
| 每次训练轮数 | 500 |
| 本地更新 | 每个被选客户端固定 10 个 SGD step |
| Batch size | 50，每步固定数量 |
| 优化器 | SGD，lr=0.01，momentum=0，weight_decay=0 |
| 聚合 | 客户端等权平均，不按样本量加权 |
| 评估 | 每完成 5 轮，在完整 10,000 张测试图像上评估 |
| 输入处理 | float32 / 255，无数据增强 |
| ours | W=10 |

模型结构：`Conv3x3(32)-ReLU-MaxPool2 → Conv3x3(64)-ReLU-MaxPool2 → Conv3x3(128)-ReLU → adaptive average pool 4x4 → FC(2048,128)-ReLU → FC(128,10)`。卷积 padding=1。无 BatchNorm、Dropout。两个数据集仅输入通道不同。

PyTorch CUDA 的标准 adaptive-average-pool backward 不支持严格确定性，所以本实现使用固定分箱平均矩阵和矩阵乘法表达相同池化。已测试其前向输出与标准池化一致。

每次参与从当前全局模型开始，重置本地优化器；本地样本按打乱后的顺序循环取出，耗尽时再打乱，补足所有 batch。即使 client 少于 50 张，也执行同样的步数和 batch 大小。数据全部预加载到 GPU，减少传输与数据加载开销。

默认 `--backend cuda_graph`：将固定的本地更新块捕获为 CUDA Graph，重放前恢复全局模型和替换样本下标。捕获预热仅作用于临时本地模型，真实更新前恢复，因此不计入也不改变训练预算。SGD 无动量、无其他状态，捕获复用等价于每次重建优化器。单元测试验证其与 `--backend eager` 的模型参数逐位一致。

随机性约定：

- `sim_seed` 与划分 seed 一致，为 0、1、2。
- 模型初始化使用该 seed，相同数据集、相同 seed 的所有方法初始模型相同，并保存初始化哈希。
- selector 使用独立 `RandomState([seed, 101])`。
- 每次本地参与使用 `RandomState([seed, 202, t, client_id])`，不受其他方法的随机数消耗影响。
- 数据划分和 trace 完全来自固定输入，不重新采样。所有 NumPy 随机数使用 `RandomState`。

默认参数按交接文档固定，没有根据测试集表现进行调参。后续调参必须使用保留验证集，并使用新的结果根目录，避免混入当前正式配置。

## 6. 测试、短训练与完整核心网格

先运行测试，GPU 可见时 GPU 测试必须执行而非跳过：

```bash
python -m unittest discover -s tests -v
```

GPU 短训练使用两个数据集、random/ours、5 轮、每客户端 1 步、batch 8，仅验证流程，不能作为准确率结果：

```bash
python -m flsim sweep --preset smoke --rounds 5 --local-steps 1 --batch-size 8 --results-root results/validation/gpu
```

纯选择模拟可在没有图像和 PyTorch 时执行，验证四种 trace 的覆盖行为：

```bash
python -m flsim sweep --preset selection --mode selection --results-root results/validation/selection
```

该验证网格包括 960 次纯选择运行，没有模型准确率。其结果与正式训练结果分开存放。

预览正式网格，不进行训练：

```bash
python -m flsim sweep --preset core --dry-run
```

正式核心网格为：

```text
2 datasets
× 5 settings: rare_h20, rare_h05, rare_h02, rare_c1_h10, rare_c1_h05
× 2 K: 3, 5
× 2 availability: always, rare_low
× 4 methods: random, coverage_greedy, ours(W=10), class_balance_oracle
× 3 seeds: 0, 1, 2
= 480 runs × 500 rounds
```

默认先 FashionMNIST 后 CIFAR-10，每个运行顺序执行，使用一张 GPU。前台运行：

```bash
bash run_core.sh
```

后台运行并保存日志：

```bash
mkdir -p results
nohup bash run_core.sh > results/core.log 2>&1 < /dev/null &
echo $! > results/core.pid
tail -f results/core.log
```

脚本检查环境名称和 GPU，并用文件锁防止重复启动同一个默认网格。非交互终端也可指定新环境的绝对 Python 路径：

```bash
LABEL_COVERAGE_PYTHON=/absolute/path/to/envs/label-coverage/bin/python bash run_core.sh
```

中断后重新运行同一命令：配置和源代码哈希一致的完整运行会跳过；未完成运行移入 `results/failed/` 并从头重跑。本阶段只提供运行级恢复，不恢复单个训练的中间轮次。完整但配置/源代码不一致的运行会报错，使用新的 `--results-root` 保存新实验，不静默覆盖。

单独运行一个正式配置：

```bash
python -m flsim run --dataset cifar10 --split rare_h05_seed0 --availability rare_low --k 3 --method ours --window 10 --rounds 500 --results-root results/single_example
```

可选窗口消融（24 次）与完整因子网格（2448 次）默认不执行：

```bash
python -m flsim sweep --preset ablation --results-root results/ablation
python -m flsim sweep --preset full --dry-run
```

## 7. 日志与结果重建

正式运行目录：

```text
results/runs/{dataset}/{setting}_seed{seed}/{availability}/K{K}/{method_variant}/
```

其中 ours 命名为 `ours_W10`，防止不同窗口覆盖。每次运行保存：

- `config.json`：完整参数、实际软件/硬件、固定输入基准哈希、实现源码哈希、开始时间和初始化哈希。
- `rounds.jsonl`：每轮 `t`、在线客户端数、selected、label_samples、n_known。n_known 表示至今实际参与过的客户端数量，包括 oracle 也采用此计数口径。
- `eval.jsonl`：每 5 轮的 `r`、per_class_acc、mean_acc，accuracy 使用 0–1。
- `metrics.json`：单次运行的覆盖与模型指标。
- `model.pt`：最终 state_dict、配置和真实本地训练步数。
- `complete.json`：完整完成标记、轮数、评估次数、步数和耗时。失败则保存 `failure.json`。

从 GitHub 下载的项目可以解压原始日志，在临时目录重建汇总。压缩包包含每次运行的 `rounds.jsonl`、`eval.jsonl`、`config.json`、`metrics.json` 和 `complete.json`。其中 `config.json` 的机器本地数据路径已经替换为文档中的相对路径。

```bash
report_dir=$(mktemp -d)
tar -xzf results/core_raw_logs.tar.gz -C "$report_dir"
python -m flsim report --results-root "$report_dir"
cmp results/SUMMARY.md "$report_dir/SUMMARY.md"
```

在已经完成训练的本地目录也可以直接重建汇总。

```bash
python -m flsim report
```

汇总始终重新读取完整运行的原始日志；未完成的运行不进入汇总。三个种子按相同实验条件分组，正式完成后应有 160 组，每组 3 个 seed。标准差使用样本标准差（ddof=1）；只有一个 seed 时标准差为空。CSV 的数组字段为 JSON 字符串，可通过 `json.loads` 读取。

模型指标：每次训练先取最后 10 次评估，即 r=455..500，分别求 mean、rare、worst accuracy 的时间平均，再跨种子求均值与标准差。worst 是**每个评估点先对类别取最小值再做时间平均**。短训练会注明实际评估次数，不视为正式结果。

覆盖指标：

| 指标 | 定义 |
|---|---|
| presence_rate[c] | 该类在被选客户端中出现的轮次占比 |
| ceiling[c] | 至少一个 holder 在线的轮次占比，仅用于评估 |
| norm_presence[c] | presence_rate / ceiling，零 ceiling 时为 null |
| max_gap / p95_gap | 连续缺席段长度的最大值与 95 分位数，含开头和结尾 |
| labels_per_round | 每轮出现的不同标签数量均值 |
| discovery_round[c] | rare 类首次出现的 0 起始轮次，从未出现记为 T |
| max_client_share | 单个客户端最多选择次数占总选择次数比例 |
| rare_holder_share | 总选择次数中选择 rare holder 的比例 |

无 rare 类、无选择或未定义分母的指标为 JSON null / CSV 空值。`coverage.csv` 还给出先在每个 seed 内汇总再跨 seed 统计的 rare 覆盖指标；逐类别数组保留各类别 ID 的原始含义，不将不同 seed 的 rare 类当成同一类别。

目标轮数默认不设置；需要时在看过 random 参考结果后显式指定，报告阈值以便比较：

```bash
python -m flsim report --target 0.20
```

这只计算 worst accuracy 首次达到给定阈值的已完成轮数，不改变模型训练。未达到时为 null。

默认仅生成 `accuracy.csv`、`coverage.csv` 和简短 `SUMMARY.md`。可选机制图：

```bash
python -m flsim report --results-root results/optional_periodic --mechanism-plots
```

该入口按交接文档使用 r≥100 的评估点绘制缺席时长与 accuracy；只有 periodic 数据才生成周期图，并配对在线阶段末与紧随其后的离线阶段末。核心网格没有 periodic，因此默认不生成周期图。缺少有效点时不生成图。

## 8. 验收与解释边界

- 固定输入的全部内容哈希通过，原仓库数据和基准不变。
- W=1 与 coverage_greedy 在两个数据集四种 trace 上逐轮相同。
- 随机采样出现率和标签数量与超几何理论期望在抽样误差内一致。
- period trace 下 rare 可达率恰为 0.5。
- GPU 上验证固定步数、等权聚合、初始化一致，以及 CUDA Graph / eager 数值一致。
- 正式交付完成时有 480 个完整运行，每个 500 条 round、100 条 eval，汇总 160 组。
- 重建汇总应得到相同字节内容；结果不依赖 metrics.json 的缓存值。

`SUMMARY.md` 只展示预先指定的 rare_h05、K=3、always/rare_low 的结果，完整网格见两份 CSV。不要仅凭短训练或单个 seed 判断优劣。oracle 的信息优势必须随结果一起说明。本实现不预设方法一定提升，也不为获得提升而筛选种子、修改划分或在测试集上调参。
