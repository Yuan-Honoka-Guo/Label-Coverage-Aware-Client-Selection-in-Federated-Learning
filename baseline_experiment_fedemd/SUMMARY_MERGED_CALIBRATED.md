# 实验结果（FedEMD 校准后合并版）

## 1. 实验范围与统计口径

队友已完成 480 次正式 GPU 训练（160 个配置组）；新增六种方法已完成 72 次有效正式训练（24 个配置组），其中 60 次沿用 Extended 原结果，12 次为校准后的 FedEMD（β=0.0001）。共计 552/1,200 次正式训练、184/400 个配置组。另有旧 β=0.009 的 12 次 FedEMD 训练，仅用于敏感性分析，不计入正式网格。

预先指定的 `rare_h05`、K=3 子集包含 120 次正式训练、40 个配置组、10 种方法（9 个 Baseline + Ours），每组 seed 0、1、2。本表不是完整核心网格结果。

统一协议：CIFAR-10 / FashionMNIST，100 clients，500 rounds，每客户端 10 local steps，batch size 50，SGD lr=0.01，无 momentum / weight decay，equal-weight FedAvg，CNN 32–64–128、4×4 pooling、FC 2048→128→10；每 5 轮在测试集评估，取最后 10 次评估（455–500 轮）。

准确率为百分比，报告跨 seed 均值 ± 样本标准差（ddof=1）；覆盖指标为跨 seed 均值。Rare Presence 为稀有类出现在选中客户端中的轮次比例；Rare Max Gap 先计算每个稀有类的最长连续缺席段（包括首尾），再对稀有类及 seed 平均。Worst 先在每次评估取最差类别准确率，再对时间和 seed 平均。粗体标注每列最优均值（按未四舍五入数值比较，数值并列均标注），不代表统计显著。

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
| FedEMD (β=0.0001) | 3 | 20.56 ± 2.57 | 4.34 ± 4.01 | 0.00 ± 0.00 | 4.80 | 14.7% | 27.7 |
| FedBudget | 3 | 19.60 ± 1.73 | 3.61 ± 3.61 | 0.00 ± 0.00 | 4.90 | 21.6% | 30.3 |
| Ours (W=10) | 3 | 24.92 ± 0.24 | **19.90 ± 3.33** | **0.01 ± 0.01** | 5.91 | **49.5%** | **11.7** |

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
| FedEMD (β=0.0001) | 3 | 19.69 ± 1.12 | 0.15 ± 0.25 | **0.00 ± 0.00** | 4.69 | 5.6% | 81.5 |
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
| FedEMD (β=0.0001) | 3 | 53.82 ± 1.63 | 26.50 ± 11.37 | 1.20 ± 1.89 | 4.80 | 13.6% | 32.8 |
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
| FedEMD (β=0.0001) | 3 | 50.71 ± 1.10 | 9.32 ± 10.60 | 0.04 ± 0.04 | 4.70 | 5.0% | 65.7 |
| FedBudget | 3 | 53.33 ± 1.39 | 33.95 ± 12.51 | 0.86 ± 0.83 | 4.85 | 16.7% | 59.3 |
| Ours (W=10) | 3 | **63.54 ± 1.84** | **60.26 ± 12.23** | **4.83 ± 5.13** | 5.89 | **31.6%** | **17.0** |

## 3. Ours 与最强 Baseline 的比较

每个环境、每项指标独立选择最强非 Ours 方法；使用未四舍五入均值计算差值。pp = percentage points。

| 环境 | 指标 | 最强 Baseline | Baseline | Ours | Ours − Baseline |
|---|---|---|---:|---:|---:|
| CIFAR-10 / always | Mean Acc | Class Balance Oracle | 27.61% | 24.92% | -2.68 pp |
| CIFAR-10 / always | Rare Acc | Size-prop | 11.74% | 19.90% | +8.16 pp |
| CIFAR-10 / always | Rare Presence | Size-prop | 31.60% | 49.50% | +17.90 pp |
| CIFAR-10 / always | Rare Max Gap | Size-prop | 13.33 | 11.67 | -1.67 rounds |
| CIFAR-10 / rare_low | Mean Acc | Class Balance Oracle | 27.36% | 25.85% | -1.50 pp |
| CIFAR-10 / rare_low | Rare Acc | Size-prop | 2.96% | 9.79% | +6.83 pp |
| CIFAR-10 / rare_low | Rare Presence | FedBudget | 19.47% | 32.63% | +13.17 pp |
| CIFAR-10 / rare_low | Rare Max Gap | RBCS-F | 22.17 | 14.00 | -8.17 rounds |
| FashionMNIST / always | Mean Acc | Coverage Greedy | 60.35% | 65.62% | +5.27 pp |
| FashionMNIST / always | Rare Acc | Size-prop | 48.80% | 74.62% | +25.82 pp |
| FashionMNIST / always | Rare Presence | Size-prop | 32.67% | 48.43% | +15.77 pp |
| FashionMNIST / always | Rare Max Gap | RBCS-F | 14.50 | 13.67 | -0.83 rounds |
| FashionMNIST / rare_low | Mean Acc | Coverage Greedy | 55.47% | 63.54% | +8.07 pp |
| FashionMNIST / rare_low | Rare Acc | FedBudget | 33.95% | 60.26% | +26.31 pp |
| FashionMNIST / rare_low | Rare Presence | FedBudget | 16.73% | 31.63% | +14.90 pp |
| FashionMNIST / rare_low | Rare Max Gap | RBCS-F | 23.50 | 17.00 | -6.50 rounds |

## 4. FedEMD 参数校准与敏感性分析

校准采用独立的 selector seeds 1000–1002，对两个数据集、五种划分、K=3/5、两种可用性、三个 split seed、七种 β 共执行 840 次纯选择模拟。目标为稀有类持有者首次抽取概率相对在线均匀选择参考概率的 RMS 偏差（适配原论文校准思想）；不使用测试准确率选择参数。锁定 β=0.0001，在候选值中目标值最低（0.107492，旧 β=0.009 为 6.154701）。β 位于搜索下界，不代表全局最优；小 β 可能导致选择行为近似 Random。

### 4.1 真实训练结果：旧 β=0.009 → 新 β=0.0001

| 环境 | Mean Acc (%) | Rare Acc (%) | Rare Max Gap (rounds) | Rare SGD Share (%) | Labels/Round |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 / always | 14.39 ± 3.82 → 20.56 ± 2.57 | 33.15 ± 28.71 → 4.34 ± 4.01 | 170.17 → 27.67 | 32.73 → 8.36 | 3.82 → 4.80 |
| CIFAR-10 / rare_low | 17.66 ± 1.04 → 19.69 ± 1.12 | 0.00 ± 0.00 → 0.15 ± 0.25 | 301.00 → 81.50 | 0.62 → 3.12 | 3.89 → 4.69 |
| FashionMNIST / always | 25.43 ± 5.17 → 53.82 ± 1.63 | 16.65 ± 28.84 → 26.50 ± 11.37 | 236.67 → 32.83 | 15.01 → 7.85 | 3.45 → 4.80 |
| FashionMNIST / rare_low | 25.23 ± 5.72 → 50.71 ± 1.10 | 0.00 ± 0.00 → 9.32 ± 10.60 | 329.50 → 65.67 | 0.72 → 2.79 | 3.59 → 4.70 |

整体准确率四个环境均提升，最长断档四个环境均缩短。always 下稀有类准确率标准差明显下降；rare_low 下旧版准确率恒为零，新版部分 seed 学会稀有类，故标准差增加。CIFAR-10 always 的 Rare Accuracy 均值下降，说明校准并非所有指标都改善。仍不能认定原论文 FedEMD 的所有实现均存在该问题。

### 4.2 校准后的逐 Seed 稀有类结果

| 环境 | Seed | Rare Acc (%) | Rare SGD Share (%) | Rare Max Gap (rounds) |
|---|---:|---:|---:|---:|
| CIFAR-10 / always | 0 | 8.56 | 8.96 | 28.0 |
| CIFAR-10 / always | 1 | 3.88 | 8.55 | 24.0 |
| CIFAR-10 / always | 2 | 0.58 | 7.56 | 31.0 |
| CIFAR-10 / rare_low | 0 | 0.44 | 3.14 | 109.0 |
| CIFAR-10 / rare_low | 1 | 0.00 | 2.87 | 86.0 |
| CIFAR-10 / rare_low | 2 | 0.00 | 3.36 | 49.5 |
| FashionMNIST / always | 0 | 20.37 | 7.60 | 33.0 |
| FashionMNIST / always | 1 | 19.52 | 8.16 | 32.5 |
| FashionMNIST / always | 2 | 39.62 | 7.79 | 33.0 |
| FashionMNIST / rare_low | 0 | 4.66 | 2.98 | 63.5 |
| FashionMNIST / rare_low | 1 | 1.85 | 2.64 | 80.0 |
| FashionMNIST / rare_low | 2 | 21.45 | 2.74 | 53.5 |

## 5. 结果解释（描述性）

- Ours 在 2/4 个环境的 Mean Accuracy、4/4 个环境的 Rare Accuracy、4/4 个环境的 Rare Presence、4/4 个环境的 Rare Max Gap 优于全部九种正式 Baseline。
- 仅三个 seed，上述均值排序不代表统计显著；未获得队友逐 seed 原始记录，未进行配对显著性检验。
- 标签覆盖与累计 SGD 暴露量不同，不能仅凭本表将准确率收益归因于时间调度。
- FedEMD 使用原评分公式、categorical unit ground cost、C×TV 归一化及累计原始 histogram，β 校准是统一协议适配，非原作者完整实现复现。

## 6. 可比性与数据来源

- 队友四种方法来自 `SUMMARY(2).md` 对应的 `accuracy.csv` / `coverage.csv`，使用未舍入 CSV 结果；六种新增方法来自 `mean_std(2).csv` / `per_run(2).csv`。原 `mean_std(1).csv` / `per_run(1).csv` 只用于新旧参数对比。
- 72 条唯一记录、24 组、每组三个 seed；全部 12 个数值指标的均值、样本标准差和有效记录数与汇总一致（最大绝对误差 < 1.5e-14）。其他五种方法的 60 条记录除本地路径外完全一致。
- 新 FedEMD 的源码 Hash 与 `beta_lock.json` 一致；两个 dataset 的 reference Hash 与锁定文件一致。校准 CSV 的 SHA256 与锁定文件一致。当前未提供新版 warnings.txt 或逐轮日志，未直接验证 GPU 运行日志。
- 新增方法使用 eager 后端，队友使用 CUDA Graph；模型及主要训练超参数对齐。用户此前确认 Random 和 Coverage Greedy 交叉验证一致，队友的原始运行 Hash 未重新核对。
- Class Balance Oracle、Fed-CBS、FedEMD 在选择前使用完整 histogram；Size-prop 与 rpow-d 使用数据量，rpow-d 额外使用历史训练 loss；FedBudget 使用 held-out validation 构造的验证反馈及历史效用、等通信成本；Coverage Greedy 与 Ours 在参与后获知 histogram；Random 与 RBCS-F 不需 histogram。信息条件不完全相等。
- Fed-CBS、RBCS-F、rpow-d、FedEMD、FedBudget 为统一协议下的适配实现。FedBudget 额外验证前向计算不计入 SGD 步数；不直接比较跨硬件/后端耗时。
- 队友未提供实际 SGD label exposure 汇总，未将其填入十方法主表。
- 后续六种方法还需 648 次正式训练（每个 dataset 324 次）；旧 FedEMD 12 次不计入最终 1,200 次正式训练。

校准记录：`beta_lock.json`、`beta_trials.csv`、`beta_ranking.csv`。
