# 实验结果（合并版）

## 1. 实验范围与统计口径

队友已完成 480 次正式 GPU 训练（160 个配置组）；新增六种 Baseline 已完成 72 次训练（24 个配置组）。截至本次交付，两部分共 552 次训练、184 个配置组；其中预先指定的 `rare_h05`、K=3 对照子集包含 120 次训练、40 个配置组、10 种方法（9 个 Baseline + Ours）。每组 seed 为 0、1、2。**本表不是十种方法完整核心网格的结果。**

统一协议：CIFAR-10 / FashionMNIST，100 clients，500 rounds，每客户端 10 local steps，batch size 50，SGD lr=0.01，无 momentum / weight decay，equal-weight FedAvg，CNN 32–64–128、4×4 pooling、FC 2048→128→10；每 5 轮在完整测试集评估，取最后 10 次评估（455–500 轮）。

准确率为百分比，报告跨 seed 均值 ± 样本标准差（ddof=1）；覆盖指标为跨 seed 均值。Rare Presence 为稀有类出现在选中客户端中的轮次比例；Rare Max Gap 先计算每个稀有类的最长连续缺席段（包括首尾），再对稀有类及 seed 平均。Worst 先在每次评估取最差类别准确率，再对时间和 seed 平均。粗体标注每列的最优均值（按未四舍五入数值比较，精确并列均标注），不表示统计显著。

## 2. rare_h05、K=3：十种方法对比

### CIFAR-10 / always

| Method | Seeds | Mean Acc ↑ (%) | Rare Acc ↑ (%) | Worst Acc ↑ (%) | Labels/Round ↑ | Rare Presence ↑ | Rare Max Gap ↓ (rounds) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 3 | 20.68 ± 1.60 | 2.42 ± 2.50 | 0.00 ± 0.00 | 4.76 | 14.4% | 26.3 |
| Coverage Greedy | 3 | 26.28 ± 0.89 | 5.56 ± 0.53 | 0.00 ± 0.00 | 5.91 | 19.8% | 22.3 |
| Class Balance Oracle | 3 | **27.61 ± 1.81** | 0.00 ± 0.00 | 0.00 ± 0.00 | **6.00** | 0.0% | 500.0 |
| RBCS-F | 3 | 18.25 ± 0.93 | 0.25 ± 0.42 | 0.00 ± 0.00 | 4.69 | 14.5% | 13.5 |
| Size-prop | 3 | 19.94 ± 2.48 | 11.74 ± 5.81 | 0.00 ± 0.00 | 4.91 | 31.6% | 13.3 |
| Fed-CBS | 3 | 24.89 ± 0.38 | 0.21 ± 0.20 | 0.00 ± 0.00 | 5.46 | 12.6% | 35.2 |
| rpow-d | 3 | 18.64 ± 0.24 | 2.19 ± 3.05 | 0.00 ± 0.00 | 4.73 | 10.2% | 94.2 |
| FedEMD | 3 | 14.39 ± 3.82 | **33.15 ± 28.71** | 0.00 ± 0.00 | 3.82 | 26.3% | 170.2 |
| FedBudget | 3 | 19.60 ± 1.73 | 3.61 ± 3.61 | 0.00 ± 0.00 | 4.90 | 21.6% | 30.3 |
| Ours (W=10) | 3 | 24.92 ± 0.24 | 19.90 ± 3.33 | **0.01 ± 0.01** | 5.91 | **49.5%** | **11.7** |

### CIFAR-10 / rare_low

| Method | Seeds | Mean Acc ↑ (%) | Rare Acc ↑ (%) | Worst Acc ↑ (%) | Labels/Round ↑ | Rare Presence ↑ | Rare Max Gap ↓ (rounds) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 3 | 20.56 ± 0.25 | 0.00 ± 0.00 | **0.00 ± 0.00** | 4.71 | 5.6% | 60.0 |
| Coverage Greedy | 3 | 26.58 ± 0.92 | 1.00 ± 0.95 | **0.00 ± 0.00** | 5.91 | 8.3% | 42.8 |
| Class Balance Oracle | 3 | **27.36 ± 1.35** | 0.00 ± 0.00 | **0.00 ± 0.00** | **6.00** | 0.0% | 500.0 |
| RBCS-F | 3 | 21.12 ± 0.32 | 0.21 ± 0.17 | **0.00 ± 0.00** | 4.84 | 13.7% | 22.2 |
| Size-prop | 3 | 20.47 ± 0.20 | 2.96 ± 4.18 | **0.00 ± 0.00** | 4.77 | 12.4% | 34.7 |
| Fed-CBS | 3 | 24.39 ± 0.72 | 0.00 ± 0.01 | **0.00 ± 0.00** | 5.45 | 5.7% | 70.7 |
| rpow-d | 3 | 17.39 ± 0.90 | 0.49 ± 0.77 | **0.00 ± 0.00** | 4.74 | 10.2% | 56.3 |
| FedEMD | 3 | 17.66 ± 1.04 | 0.00 ± 0.00 | **0.00 ± 0.00** | 3.89 | 1.1% | 301.0 |
| FedBudget | 3 | 20.24 ± 0.61 | 1.74 ± 0.97 | **0.00 ± 0.00** | 4.81 | 19.5% | 49.5 |
| Ours (W=10) | 3 | 25.85 ± 0.71 | **9.79 ± 3.04** | **0.00 ± 0.00** | 5.90 | **32.6%** | **14.0** |

### FashionMNIST / always

| Method | Seeds | Mean Acc ↑ (%) | Rare Acc ↑ (%) | Worst Acc ↑ (%) | Labels/Round ↑ | Rare Presence ↑ | Rare Max Gap ↓ (rounds) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 3 | 52.89 ± 3.70 | 19.68 ± 10.09 | 0.89 ± 1.54 | 4.76 | 14.3% | 30.2 |
| Coverage Greedy | 3 | 60.35 ± 2.18 | 38.13 ± 14.02 | 3.95 ± 4.55 | 5.92 | 18.9% | 23.3 |
| Class Balance Oracle | 3 | 52.34 ± 1.86 | 0.00 ± 0.00 | 0.00 ± 0.00 | **6.00** | 0.0% | 500.0 |
| RBCS-F | 3 | 55.41 ± 1.40 | 28.01 ± 14.93 | 1.18 ± 1.26 | 4.84 | 14.7% | 14.5 |
| Size-prop | 3 | 53.95 ± 2.56 | 48.80 ± 3.72 | 0.84 ± 1.01 | 4.88 | 32.7% | 14.7 |
| Fed-CBS | 3 | 56.56 ± 2.79 | 23.02 ± 9.82 | 1.35 ± 1.33 | 5.51 | 12.4% | 47.7 |
| rpow-d | 3 | 53.23 ± 2.96 | 42.03 ± 24.38 | 1.23 ± 1.23 | 4.63 | 18.8% | 88.0 |
| FedEMD | 3 | 25.43 ± 5.17 | 16.65 ± 28.84 | 0.00 ± 0.00 | 3.45 | 12.9% | 236.7 |
| FedBudget | 3 | 51.76 ± 5.45 | 24.38 ± 23.23 | 0.34 ± 0.59 | 4.86 | 17.7% | 41.0 |
| Ours (W=10) | 3 | **65.62 ± 0.94** | **74.62 ± 2.78** | **4.62 ± 1.51** | 5.92 | **48.4%** | **13.7** |

### FashionMNIST / rare_low

| Method | Seeds | Mean Acc ↑ (%) | Rare Acc ↑ (%) | Worst Acc ↑ (%) | Labels/Round ↑ | Rare Presence ↑ | Rare Max Gap ↓ (rounds) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 3 | 50.36 ± 3.15 | 6.47 ± 4.02 | 0.00 ± 0.01 | 4.71 | 5.2% | 71.5 |
| Coverage Greedy | 3 | 55.47 ± 3.36 | 8.09 ± 3.44 | 0.38 ± 0.64 | 5.90 | 8.2% | 47.7 |
| Class Balance Oracle | 3 | 51.68 ± 2.46 | 0.00 ± 0.00 | 0.00 ± 0.00 | **6.00** | 0.0% | 500.0 |
| RBCS-F | 3 | 52.54 ± 1.90 | 25.52 ± 10.59 | 1.03 ± 1.73 | 4.75 | 13.6% | 23.5 |
| Size-prop | 3 | 52.82 ± 3.44 | 26.38 ± 17.15 | 0.79 ± 1.31 | 4.74 | 12.8% | 33.7 |
| Fed-CBS | 3 | 52.85 ± 2.83 | 6.30 ± 5.43 | 0.25 ± 0.42 | 5.50 | 5.1% | 65.5 |
| rpow-d | 3 | 54.08 ± 1.14 | 31.95 ± 14.41 | 0.75 ± 1.25 | 4.46 | 11.6% | 57.8 |
| FedEMD | 3 | 25.23 ± 5.72 | 0.00 ± 0.00 | 0.00 ± 0.00 | 3.59 | 1.3% | 329.5 |
| FedBudget | 3 | 53.33 ± 1.39 | 33.95 ± 12.51 | 0.86 ± 0.83 | 4.85 | 16.7% | 59.3 |
| Ours (W=10) | 3 | **63.54 ± 1.84** | **60.26 ± 12.23** | **4.83 ± 5.13** | 5.89 | **31.6%** | **17.0** |

## 3. Ours 与最强 Baseline 的比较

各环境独立选择每项指标的最强非 Ours 方法，使用未四舍五入均值计算差值；不同指标的最强方法可以不同。pp = percentage points（百分点）。

| 环境 | 指标 | 最强 Baseline | Baseline | Ours | Ours − Baseline |
|---|---|---|---:|---:|---:|
| CIFAR-10 / always | Mean Acc | Class Balance Oracle | 27.61% | 24.92% | -2.68 pp |
| CIFAR-10 / always | Rare Acc | FedEMD | 33.15% | 19.90% | -13.25 pp |
| CIFAR-10 / always | Rare Max Gap | Size-prop | 13.33 | 11.67 | -1.67 rounds |
| CIFAR-10 / rare_low | Mean Acc | Class Balance Oracle | 27.36% | 25.85% | -1.50 pp |
| CIFAR-10 / rare_low | Rare Acc | Size-prop | 2.96% | 9.79% | +6.83 pp |
| CIFAR-10 / rare_low | Rare Max Gap | RBCS-F | 22.17 | 14.00 | -8.17 rounds |
| FashionMNIST / always | Mean Acc | Coverage Greedy | 60.35% | 65.62% | +5.27 pp |
| FashionMNIST / always | Rare Acc | Size-prop | 48.80% | 74.62% | +25.82 pp |
| FashionMNIST / always | Rare Max Gap | RBCS-F | 14.50 | 13.67 | -0.83 rounds |
| FashionMNIST / rare_low | Mean Acc | Coverage Greedy | 55.47% | 63.54% | +8.07 pp |
| FashionMNIST / rare_low | Rare Acc | FedBudget | 33.95% | 60.26% | +26.31 pp |
| FashionMNIST / rare_low | Rare Max Gap | RBCS-F | 23.50 | 17.00 | -6.50 rounds |

## 4. 结果解释（描述性）

- Ours 在 2/4 个环境的 Mean Accuracy 优于全部九种 Baseline。
- Ours 在 3/4 个环境的 Rare Accuracy 优于全部九种 Baseline。
- Ours 在 4/4 个环境的 Rare Presence 优于全部九种 Baseline。
- Ours 在 4/4 个环境的 Rare Max Gap 优于全部九种 Baseline。
- 上表对比的是相同核心配置下的均值，不代表统计显著；仅三个 seed，且队友的逐 seed 原始记录未随本次数据提供，不能据此进行配对显著性检验。
- 标签覆盖与累计 SGD 暴露量不是同一指标。即使 Ours 缩短缺席间隔，也不能仅凭本表将准确率变化归因于时间调度，而排除累计训练量的作用。

## 5. 可比性、信息条件和数据来源

- 四种队友方法来自 `SUMMARY(2).md`、`accuracy.csv`、`coverage.csv`（原 Summary 的 16 行均与 CSV 的展示精度一致）。六种新增方法来自 `mean_std(1).csv` 与 `per_run(1).csv`，72 条唯一运行记录、24 组、每组三个 seed；重新计算全部数值指标的均值、样本标准差和有效记录数，与汇总文件一致（最大绝对误差 < 4e-14），`warnings.txt` 无警告。
- 六种新增方法使用 aligned extended eager 后端，队友使用 CUDA Graph；模型和主要训练超参数一致。用户已报告 Random 和 Coverage Greedy 交叉验证一致；本次未重新检查其逐轮日志或 GPU 参数。新增 CSV 内每个 dataset 的固定输入基准哈希一致，但队友原始运行的基准哈希未提供，未做跨框架逐字节核对。
- Class Balance Oracle、Fed-CBS 和 FedEMD 在选择前使用完整 histogram；Size-prop 与 rpow-d 使用数据量，rpow-d 额外使用历史训练 loss；FedBudget 使用 held-out validation 构造的客户端验证反馈及历史效用、等通信成本；Coverage Greedy 与 Ours 在参与后获知 histogram；Random 与 RBCS-F 不需 histogram。信息条件不完全相等。
- Fed-CBS、RBCS-F、rpow-d、FedEMD、FedBudget 为统一实验协议下的适配实现，非各原论文完整实验复现。FedBudget 的额外验证前向计算不计入固定 SGD 步数；不同 GPU/后端的耗时不直接比较。
- 队友未提供实际 SGD label exposure 的对应汇总，故没有将其填入本次十方法主表；未报告的值不以零代替。
- 完整核心网格后续仍需每种新增方法补齐其他 9 个 split/K 组合（每个数据集 324 次，两个数据集合计 648 次）。十方法全部核心网格目标为 1,200 次训练、400 个配置组。
