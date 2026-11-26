# 交接文档：Label-Coverage-Aware Client Selection

本文档交给接手实现模拟器和评估的 agent。读完应能在不询问的情况下开始写代码。

- **已完成**：数据集的静态划分（27 个）和四档可用性 trace，均已固定并带校验。
- **待实现**：联邦训练模拟器、日志和评估。
- **约定**：标注"已定"的内容不要改；标注"建议"的是默认值，可调但要在报告里说明；"待定"见第 5 节。

---

## 1. 实验设计与理由

### 1.1 研究问题

联邦学习每轮只能选一部分 client。当某些 label 只被少数 client 持有时，随机采样会让这些 label 连续多轮缺席（label starvation），模型会遗忘它们。

**问题**：如果 server 在选择 client 时记录最近若干轮各 label 的出现情况，并优先选能补上缺席 label 的 client，能否提升 rare-class 和 worst-class 的表现？

两个 contribution：

1. **Coverage-aware**：选择时考虑 label 是否缺失（Label Coverage Deficiency），而不只是数量偏斜（Label Distribution Skew）。
2. **History-aware**：用一个长度为 W 的窗口记录近期 label 出现情况。

### 1.2 已定的设定

| 项 | 取值 | 理由 |
|---|---|---|
| 数据集 | 仅 CIFAR-10 | 课程项目范围；CIFAR-100 明确不做 |
| Client 总数 N | 100 | N 太小时选择空间退化，starvation 不会出现 |
| 每轮预算 K | 3、4、5 | 让单轮名额不足以覆盖全部 10 个 label |
| 每 client 类数 | 2 类和 1 类 | 极端病态划分；1 类时单轮最多覆盖 K 个 label |
| "稀有"的定义 | holder 少（h 个 client 持有） | 研究对象是 coverage，不是 skew |
| 各类全局样本量 | 全部相同（4,500） | 见 1.3 |
| Server 的信息 | client 被选中并参与后才上报其 label histogram | 比事先知道分布的假设更弱、更现实 |
| 数据 | 静态，不随轮次变化 | 数据漂移是另一个研究问题 |
| 随机种子 | 划分种子 0、1、2，全部固定 | 所有人必须得到相同结果 |

### 1.3 为什么各类全局样本量相同

"稀有"有两种：holder 少（时间上断档）和样本少（数量上被稀释）。如果两者同时出现，方法的提升无法归因：可能是补上了断档，也可能只是让稀有类训练量变多，后者普通的 rebalancing 就能做到。

所以划分里每个类都是 4,500 张，只改变集中程度。例如 rare class 的 4,500 张集中在 5 个 client（每个 900 张），common class 分散在约 24 个 client（每个约 190 张）。随机采样下各类每轮**期望**样本数相同，差别只在时间分布。此时任何提升只能来自 coverage。

副作用是 rare holder 的本地数据更多（见 2.3），因此训练必须用**固定 local step 数**和**等权聚合**（见 3.2）。

### 1.4 划分与对照

| 划分 | 作用 |
|---|---|
| `rare_h20`、`rare_c1_h10` | 对照组：所有类 holder 数相同，没有 rare class |
| `rare_h10/05/02`、`rare_c1_h05/02` | 主实验：2 个 rare class，各只有 h 个 holder |
| `iid` | Sanity check，所有方法应持平 |
| `dir_a0.1` | 文献标准 benchmark，作为负对照（见 1.6） |

### 1.5 要比较的方法

| 名称 | 定义 | 信息 |
|---|---|---|
| `random` | 从在线 client 中均匀随机选 K 个 | 无 |
| `coverage_greedy` | 无记忆：每轮贪心选，使当轮覆盖的不同 label 数最多 | 参与后上报的 histogram |
| `ours`（W=5/10/20） | 有记忆：优先补最近 W 轮里缺席的 label | 同上 |
| `class_balance_oracle` | Fed-CBS 风格：使选中集合合并后的类别分布最均衡 | **训练前已知全部 histogram** |

理由：

- `coverage_greedy` 等价于 W=1，是证明"history 有贡献"的必要对照。没有它，无法区分提升来自 coverage 还是来自 history。
- `class_balance_oracle` 拥有更多信息，是上界式 baseline，报告中必须注明信息不对等。
- `ours` 的具体打分规则尚未最终确定（见第 5 节），模拟器只需提供 3.3 的接口。

### 1.6 预期结果（用于检查实现是否合理）

以下是由划分直接算出的数字，实现后日志应能复现。

**随机采样下 rare class 的单轮出现率**（始终在线；2 类和 1 类划分相同）：

| h | K=3 | K=4 | K=5 |
|---|---|---|---|
| 20 | 49% | 60% | 68% |
| 10 | 27% | 35% | 42% |
| 5 | 14% | 19% | 23% |
| 2 | 6% | 8% | 10% |

**随机采样每轮覆盖的 label 数（期望）与上限**（对照组）：

| | K=3 | K=4 | K=5 |
|---|---|---|---|
| 每 client 2 类 | 4.9 / 6 | 6.0 / 8 | 6.8 / 10 |
| 每 client 1 类 | 2.7 / 3 | 3.5 / 4 | 4.2 / 5 |

由此得到的预期：

- **预算越紧，随机采样在"覆盖数量"上越接近上限**（1 类、K=3 时已达 91%）。所以方法的优势不会体现在每轮覆盖的 label 总数上。
- **优势应来自两处**：rare class 的出现率（随机 14%，公平轮转应得 30%–60%），以及断档长度的长尾。
- **最可能大赢**：`rare_h05`、`rare_h02`、`rare_c1_h05`、`rare_c1_h02` 配小 K，看 rare-class 和 worst-class accuracy。
- **对照组预期提升有限**，指标应看最长断档和 per-class accuracy 的波动。
- **`dir_a0.1` 不属于预算不足的场景**：每个类约 50 个 holder，随机每轮已覆盖 8.7–9.7 个 label。方法在这里不应明显优于随机。

### 1.7 实验网格

完整因子：9 种划分 × K∈{3,4,5} × 4 档可用性 × 方法 × 3 个 seed。

**建议的核心子集**（先跑这些）：

- 划分：`rare_h20`、`rare_h05`、`rare_h02`、`rare_c1_h10`、`rare_c1_h05`
- K：3 和 5
- 可用性：`always` 和 `rare_low`
- 方法：`random`、`coverage_greedy`、`ours`（W=10）、`class_balance_oracle`
- Seed：0、1、2

W 的 ablation（W∈{1,5,10,20}）只在 `rare_h05`、K=3、`always` 上做即可。

---

## 2. 数据集静态划分

### 2.1 概览

- 训练集 50,000 张。先分层留出**验证集** 5,000 张（每类 500），所有划分共用。
- 剩余 45,000 张（每类 4,500）分给 100 个 client。
- **测试集**是原始 `test_batch`（10,000 张，每类 1,000），不做任何划分。
- 共 27 个划分 = 9 种设置 × 3 个 seed。

### 2.2 文件

```
splits/
  rare_h{20,10,05,02}_seed{0,1,2}.npz      每 client 2 类
  rare_c1_h{10,05,02}_seed{0,1,2}.npz      每 client 1 类
  iid_seed{0,1,2}.npz
  dir_a0.1_seed{0,1,2}.npz
  avail/
    random30_seed{0,1,2}.npy               "随机在线" trace，同一 seed 的划分共用
    rare_low_<划分名>.npy                   "稀有 holder 更少在线" trace，仅 rare 划分有
  val_indices.npy                          验证集下标（与各 npz 内的相同）
  summary.txt                              每个划分的 holder 数、样本数、缺席概率
  meta.json                                生成参数
```

每个 `.npz` 的内容：

| 键 | 形状 | 含义 |
|---|---|---|
| `indices` | (总样本数,) | 所有 client 的训练下标，按 client 顺序拼接 |
| `ptr` | (101,) | client i 的下标是 `indices[ptr[i]:ptr[i+1]]` |
| `counts` | (100, 10) | 每个 client 的 label histogram |
| `rare_classes` | (2,) 或 (0,) | rare class 的类别编号 |
| `rare_of_client` | (100,) | 该 client 持有的 rare class，没有则为 -1 |
| `val_indices` | (5000,) | 验证集下标 |
| `avail_periodic` | (500, 100) bool | 周期性可用性 trace（见 3.4） |
| `avail_group` | (100,) | 周期 trace 中 client 所属的组（0 或 1） |

**下标约定**：下标是 `data_batch_1` 到 `data_batch_5` 按顺序拼接后的位置（0–49999），与 torchvision `CIFAR10(train=True)` 的顺序一致。

### 2.3 Rare-holder 划分的结构

构造规则：

- 每个 seed 抽 2 个 rare class，同一 seed 下所有设置共用。
- 每个 rare class 恰好有 h 个 holder；一个 client 最多持有一个 rare class。
- Common class 均匀分摊剩余名额。
- 每个类的 4,500 张在它的 holder 之间平分。

各 seed 的 rare class（CIFAR-10 编号：0 airplane、1 automobile、2 bird、3 cat、4 deer、5 dog、6 frog、7 horse、8 ship、9 truck）：

| Seed | Rare classes |
|---|---|
| 0 | 3、7（cat、horse） |
| 1 | 2、9（bird、truck） |
| 2 | 5、7（dog、horse） |

各设置的规模（seed 0，其他 seed 相差不超过几张）：

| 划分 | Rare class 每 holder | Common class holder 数 | Common class 每 holder | Rare holder 数据量 | 其他 client 数据量 |
|---|---|---|---|---|---|
| `rare_h20`（对照） | 225 | 20 | 225 | 450 | 450 |
| `rare_h10` | 450 | 22–23 | 195–204 | 645–655 | 390–410 |
| `rare_h05` | 900 | 23–24 | 187–195 | 1,087–1,096 | 374–392 |
| `rare_h02` | 2,250 | 24–25 | 180–187 | 2,430–2,437 | 360–376 |
| `rare_c1_h10`（对照） | 450 | 10 | 450 | 450 | 450 |
| `rare_c1_h05` | 900 | 11–12 | 375–409 | 900 | 375–410 |
| `rare_c1_h02` | 2,250 | 12 | 375 | 2,250 | 375 |

辅助划分：`iid` 每个 client 450 张、10 个类齐全；`dir_a0.1` 的 client 大小从十几张到约 2,000 张不等。

### 2.4 可复现性（已定，不要绕过）

- 所有随机数来自 numpy 的 `RandomState`，其随机流不随 numpy 版本变化。不要换成 `default_rng`。
- `split_checksums.json` 记录了 27 个划分、24 份可用性 trace 和训练标签的内容哈希。`make_splits.py` 每次运行都会比对，不一致即报错退出。
- 已在两台机器上验证结果一致（aarch64 + numpy 2.2.6，x86_64 + numpy 2.5.3）。
- **不要手动修改 `split_checksums.json`，不要改默认参数后覆盖 `splits/`。**

---

## 3. 时序设计与理由（模拟器与评估的实现规格）

### 3.1 每轮流程

轮次 `t` 从 0 开始，共 `T = 500` 轮。记"已完成轮数"为 `r = t + 1`。

```
for t in range(T):
    cand = np.flatnonzero(avail[t])            # 本轮在线的 client
    S = selector.select(t, cand, K)            # 不重复，|S| = min(K, len(cand))
    本地训练 S 中每个 client，聚合得到新全局模型
    selector.observe(t, S, counts[S])          # 被选 client 上报 histogram
    记录本轮日志                                # 见 3.6
    if (t + 1) % 5 == 0: 在测试集上评估          # 见 3.7
```

### 3.2 训练设置中与时序相关的两条（已定）

| 规则 | 理由 |
|---|---|
| 每个被选 client 每轮跑**固定的 local step 数**，不按 epoch | Rare holder 的数据量是其他 client 的 2–6 倍，按 epoch 会让它们的更新步数成倍增加 |
| 聚合用**等权平均**，不按样本数加权 | 同上；否则 client 大小会混进 coverage 的效应里 |

模型结构、优化器、学习率、local step 数、batch size 尚未确定，建议默认值见第 5 节。

### 3.3 Selector 接口与信息约束

```python
class Selector:
    def select(self, t, cand, K) -> np.ndarray: ...   # 返回 cand 的子集
    def observe(self, t, selected, hists) -> None: ... # hists 形状 (len(selected), 10)
```

**信息约束（必须在代码结构上保证，不能只靠自觉）**：

- Selector 只能通过 `observe` 获得 histogram。不要把 `counts` 整个传给它。
- Selector 不能读取 `rare_classes`、`rare_of_client`、`avail_group`，也不能读取 `avail` 的未来行。
- 唯一例外是 `class_balance_oracle`，它在构造时拿到完整的 `counts`。

**热身（建议，参照 HiCS-FL 的做法）**：需要 histogram 的方法在前 `ceil(N / K)` 轮（K=5 时 20 轮，K=3 时 34 轮）优先从"在线且从未被选过"的 client 中随机抽，不足 K 个时用在线的已见 client 随机补足。

- 理由：server 一开始对谁持有什么一无所知，必须先探索。
- **热身轮数计入总轮数 T**，否则与 `random` 的对比不公平。
- 在非"始终在线"的 trace 下，热身结束时仍会有没见过的 client，后续探索由方法自己负责。

### 3.4 可用性 trace

`avail` 是形状 (T, 100) 的布尔矩阵，`avail[t, i]` 为真表示 client i 在第 t 轮可被选。数据是静态的，时序只体现在这里。

| 模式 | 现实场景 | 规则 |
|---|---|---|
| `always` | 跨机构：少数专科医院持有罕见病数据，随时可连 | 全部在线 |
| `random30` | 手机端：只有充电、空闲、连 Wi-Fi 时才可参与 | 每轮每个 client 独立以 30% 概率在线 |
| `periodic` | 时区：稀有类集中在某个地区 | 两组各 50 个 client，10 轮一换；rare holder 全在组 0 |
| `rare_low` | 偏远诊所、野外传感器：稀有数据在连接差的设备上 | Rare holder 以 15% 概率在线，其他 45% |

**四档都已预先生成并纳入校验，统一用 `load_availability` 读取，不要自己生成：**

```python
from make_splits import load_availability

avail = load_availability("splits/rare_h05_seed0.npz", "rare_low")   # (500, 100) bool
# mode: "always" | "random30" | "periodic" | "rare_low"
```

各模式的精确定义：

- `periodic`：组 0 在 `t % 20` 为 0–9 时在线，组 1 在 10–19 时在线。所有 rare holder 都在组 0，所以 rare label 在每个周期的后 10 轮不可达。
- `random30`：只依赖 seed，同一 seed 的所有划分用同一份，便于跨划分比较。
- `rare_low`：底层的随机数只依赖 seed，各划分只是按自己的 rare holder 套用不同的在线概率。

**各模式检验的内容**：

- `always`：纯粹的选择能力；预算紧时轮转是否规律。
- `random30`、`rare_low`：rare holder 偶然在线时要不要抓住。这取决于该 label 已缺席多久，是 history 最直接起作用的地方。
- `periodic`：断档是强制的，任何方法都无法避免。看的是 rare holder 回来后恢复多快。

**自检值**（读取后断言 `avail.sum()` 等于下表）：

| Seed | `random30`（任意划分） | `rare_low`（`rare_h05_seed{s}`） | `periodic` | `always` |
|---|---|---|---|---|
| 0 | 14746 | 20967 | 25000 | 50000 |
| 1 | 14972 | 20862 | 25000 | 50000 |
| 2 | 14920 | 20947 | 25000 | 50000 |

注意：

- `rare_low` 只对有 rare class 的划分有意义；对 `iid` 和 `dir_a0.1` 调用会报错。
- 在对照组（`rare_h20`、`rare_c1_h10`）中，"rare holder"指持有那两个被标记类别的 client，它们同样以 15% 在线。
- 这些 trace 下每轮在线数最少为 13，始终大于 K；但代码仍要处理 `len(cand) < K` 的情况。
- Trace 长 500 轮。训练轮数少于 500 时取前 T 行。

**Rare label 可达率的上限**（至少一个 holder 在线的轮次占比，任何方法都超不过）：

| h | `always` | `random30` | `periodic` | `rare_low` |
|---|---|---|---|---|
| 20 | 100% | 约 100% | 50% | 96% |
| 10 | 100% | 97% | 50% | 80% |
| 5 | 100% | 83% | 50% | 56% |
| 2 | 100% | 51% | 50% | 28% |

以上是理论值；评估时用实际 trace 计算（见 3.7 的 `ceiling`）。

**不做**：client 永久加入或退出、数据随时间变化。

### 3.5 公平性规则（已定）

- 同一配置下所有方法使用**同一份** `avail` 矩阵。
- 模拟器种子 `sim_seed`（模型初始化、batch 顺序、selector 内部随机）取与划分相同的 seed（0、1、2）。同一配置下所有方法的模型初始化相同。
- 每个配置跑 3 个 seed，报告均值和波动范围。

### 3.6 日志格式

每次运行一个目录：`runs/{split}/{avail}/K{K}/{method}/`（split 名里已含 seed）。

`config.json`：划分名、K、可用性模式、方法名及其参数（如 W）、`sim_seed`、全部训练超参。

`rounds.jsonl`，每轮一行：

| 字段 | 含义 |
|---|---|
| `t` | 轮次（从 0 开始） |
| `n_available` | 本轮在线 client 数 |
| `selected` | 被选 client 的编号列表 |
| `label_samples` | 长度 10：被选 client 的 histogram 之和 |
| `n_known` | Server 至今见过的不同 client 数 |

`eval.jsonl`，每次评估一行：`r`（已完成轮数）、`per_class_acc`（长度 10）、`mean_acc`。

这些日志不依赖模型，成本几乎为零，**所有运行都必须记录**。

### 3.7 评估指标的精确定义

记 `present[t, c] = label_samples[t][c] > 0`；`reachable[t, c]` = 第 t 轮是否有至少一个持有 c 的 client 在线（用完整的 `counts` 和 `avail` 计算，仅用于评估）。

**覆盖指标（由 `rounds.jsonl` 计算）**

| 指标 | 定义 |
|---|---|
| `presence_rate[c]` | `present[:, c]` 的均值 |
| `ceiling[c]` | `reachable[:, c]` 的均值 |
| `norm_presence[c]` | `presence_rate[c] / ceiling[c]`。跨可用性模式比较时用它 |
| `max_gap[c]`、`p95_gap[c]` | c 连续缺席的轮数段的最大值和 95 分位数（含结尾未闭合的段） |
| `labels_per_round` | 每轮 `present[t]` 中为真的个数，取均值 |
| `discovery_round[c]` | 仅 rare class：第一次选中其 holder 的轮次；从未选中记为 T |
| `max_client_share` | 被选次数最多的 client 占总选择次数的比例 |
| `rare_holder_share` | 所有选择中落在 rare holder 上的比例 |

`max_client_share` 和 `rare_holder_share` 的理由：h=2 时方法可能反复选同两个 client，这会过拟合它们的本地数据，需要监控。

**模型指标（由 `eval.jsonl` 计算）**

- 评估时机：`r % 5 == 0`，共 100 次，在完整测试集上算 per-class accuracy。
- `rare_acc` = rare class 的 accuracy 均值；`worst_acc` = 10 个类里的最小值；`mean_acc`。
- **最终结果** = 最后 10 次评估（r = 455 到 500）的平均。理由：per-class accuracy 会随 label 出现与否震荡，单点不可靠。
- `rounds_to_target` = `worst_acc` 首次达到目标值的 r（目标值待定，见第 5 节）。

**两张机制图（必须产出）**

1. **Accuracy 对缺席轮数**。对每次评估 r 和每个类 c，计算 `staleness` = 到第 r-1 轮为止 c 已连续缺席的轮数（第 r-1 轮出现则为 0）。按 0、1–2、3–5、6–10、11–20、>20 分箱，画各箱的平均 accuracy。
   - 只用 r ≥ 100 的评估点，避免训练早期整体 accuracy 偏低造成的混淆。
   - 理由：曲线若随缺席轮数下降，就直接证明"断档导致遗忘"，这是整个方法的前提。
2. **周期锯齿**（仅 `periodic`）。`r % 20 == 10` 是 rare holder 在线阶段的末尾，`r % 20 == 0` 是离线阶段的末尾。遗忘幅度 = 在线阶段末的 `rare_acc` 减去紧随其后的离线阶段末的 `rare_acc`，对 r ≥ 100 的周期取平均。评估间隔 5 轮正好对齐半周期。

### 3.8 实现后的自检清单

- [ ] `random` + `always` 下，rare class 的 `presence_rate` 与 1.6 的表格相符（3 个 seed 平均后误差在几个百分点内）。
- [ ] `random` + `always` 下，对照组的 `labels_per_round` 与 1.6 相符。
- [ ] `load_availability` 返回矩阵的 `sum()` 与 3.4 的自检值完全相等。
- [ ] `iid` 划分上所有方法的最终 `mean_acc` 基本持平。
- [ ] `periodic` 下所有方法的 rare `ceiling` 恰为 0.5。
- [ ] Selector 的代码里没有对 `rare_classes`、`rare_of_client`、`avail_group` 的任何引用。

---

## 4. 现有仓库使用说明

### 4.1 目录

```
make_splits.py          生成脚本，也提供 load_split 和 load_availability
split_checksums.json    27 个划分和 24 份 trace 的内容哈希（团队基准，勿手改）
splits/                 已生成的划分和可用性 trace，直接使用
HANDOFF.md              本文档
.gitignore              排除数据集、缓存
cifar-10-batches-py/    CIFAR-10 原始数据（不入库，需自行放置）
```

### 4.2 环境与数据

- Python 3.8 及以上，只依赖 numpy。
- 数据集：从 https://www.cs.toronto.edu/~kriz/cifar.html 下载"CIFAR-10 python version"，解压后把 `cifar-10-batches-py/` 放在仓库根目录。

### 4.3 使用划分（常规做法）

直接读 `splits/`，不需要重新生成：

```python
import numpy as np
from make_splits import load_split

clients, z = load_split("splits/rare_h05_seed0.npz")
clients[i]              # client i 的训练下标
z["counts"]             # (100, 10) histogram
z["val_indices"]        # 验证集下标

from make_splits import load_availability
avail = load_availability("splits/rare_h05_seed0.npz", "rare_low")   # (500, 100) bool
```

配合 torchvision：

```python
from torch.utils.data import Subset
from torchvision.datasets import CIFAR10

train = CIFAR10(root=".", train=True)     # root 下需有 cifar-10-batches-py/
test = CIFAR10(root=".", train=False)
client_sets = [Subset(train, idx.tolist()) for idx in clients]
val_set = Subset(train, z["val_indices"].tolist())
```

### 4.4 重新生成并校验

```
python make_splits.py
```

不带任何参数。成功时最后一行是：

```
OK: all 27 splits and 24 availability traces are identical to the team reference.
```

如果出现 `ERROR: these differ from the team reference`，说明生成结果与团队基准不同，**不要使用**。常见原因是改了参数或数据集拷贝不一致。

重新生成后 git 可能显示 `.npz` 文件有改动，这是压缩包内的时间戳变了，内容相同（校验通过即可），不需要提交。

### 4.5 新增划分（需全组同意）

- 用非默认参数运行时，新名字的划分会被报告为"不在基准中"，不会自动记录。
- 全组同意后加 `--update-reference`。该选项只新增条目，不会覆盖已有条目。
- 已有的 27 个划分和 24 份 trace 的名字、种子、内容都不能变。

### 4.6 不要做的事

- 不要把 `RandomState` 换成 `default_rng`。
- 不要手动编辑 `split_checksums.json` 或 `splits/` 下的文件。
- 不要在测试集上调超参，用验证集。
- 不要让 selector 接触 3.3 列出的受限信息。

---

## 5. 待定事项

| 事项 | 建议默认值 | 说明 |
|---|---|---|
| 模型 | 小型 CNN（3 个卷积层 + 2 个全连接层） | 与 HiCS-FL 的 CIFAR-10 设置同量级 |
| 优化器与学习率 | SGD，lr 0.01，无 momentum | 在验证集上调 |
| Local step 数与 batch size | 每轮 10 步，batch 50 | 1 类 client 的本地更新只含一个类，步数不宜多 |
| `ours` 的打分规则 | 未定 | 模拟器只需保证 3.3 的接口 |
| 窗口长度 W | 主实验 10，ablation {1, 5, 10, 20} | W=1 即 `coverage_greedy` |
| `rounds_to_target` 的目标值 | 跑完 `random` 后再定 | 取 `random` 最终 `worst_acc` 附近的值 |
| 是否加入"holder 少且样本也少"的划分 | 暂不做 | 更接近现实，但无法单独归因 |

相关工作：Fed-CBS（ICML 2023）、HiCS-FL（NeurIPS 2024）、Disentangling FL Heterogeneity: Skew versus Scarcity（AISTATS 2026）。周期可用性的做法参照 Power-of-Choice（Cho et al., 2020）附录中的交替分组实验。

---

## 6. FashionMNIST 数据与客户端划分

本节补充 FashionMNIST 的数据准备与使用方式。第 1–5 节中的数据规模、数值自检表及根目录脚本指向原 CIFAR-10 实现；使用 FashionMNIST 时，以本节及 `fashion_mnist/` 下的元数据、校验基准为准。

**已完成**：27 个固定划分（9 种设置 × seed 0、1、2）、24 份可用性文件、数据加载接口和独立的内容哈希基准。原始图像单独下载，提交的划分只保存索引。联邦训练模拟器和训练评估尚未实现。

### 6.1 数据规模与目录

| 子集 | 图像数 | 每类图像数 |
|---|---:|---:|
| 客户端训练池 | 54,000 | 5,400 |
| 公共验证集 | 6,000 | 600 |
| 原始测试集 | 10,000 | 1,000 |

- 从官方 60,000 张训练图像中分层留出 10% 作为验证集，所有 27 个配置共用。
- 剩余 54,000 张分给 100 个 client；各配置是同一训练池的不同划分，不应合并使用。
- 索引对应官方训练 IDX 文件的原始顺序（`0..59999`）。
- 图像为 28×28 单通道灰度图，无需导出 JPG/PNG；测试集保持完整。

```text
fashion_mnist/
  raw/                       原始数据，已加入 .gitignore
  download_data.py           下载并校验官方 gzip 文件
  make_splits.py             生成、校验以及加载接口
  example_load.py            IDX 读取和 CNN batch 示例
  test_splits.py             数据、接口和复现测试
  split_checksums.json       FashionMNIST 独立校验基准
  splits/
    rare_h{20,10,05,02}_seed{0,1,2}.npz
    rare_c1_h{10,05,02}_seed{0,1,2}.npz
    iid_seed{0,1,2}.npz
    dir_a0.1_seed{0,1,2}.npz
    val_indices.npy
    meta.json                类别名称、参数、种子与来源
    summary.txt              holder 数、样本数、缺席概率及实际可达率
    avail/
      random30_seed{0,1,2}.npy
      rare_low_<划分名>.npy
```

### 6.2 环境、下载与校验

Python ≥3.8，仅依赖 NumPy。以下命令均在仓库根目录运行：

```bash
python -m pip install numpy
python -m fashion_mnist.download_data
python -m fashion_mnist.make_splits --check-only
python -m fashion_mnist.example_load
python -m unittest fashion_mnist.test_splits -v
```

下载脚本把四个官方 gzip 文件保存到 `fashion_mnist/raw/` 并校验官方 MD5。加载器可直接读取 gzip；存在对应的解压 IDX 文件时，优先读取解压文件。`--check-only` 会校验源数据、在内存中重生成预期划分，并检查已保存的数组、元数据与统计摘要，不修改文件。

训练和源数据校验需要下载图像；仅使用已提交的划分和可用性文件时，无需下载图像。

使用已有数据目录，或重新生成默认划分：

```bash
python -m fashion_mnist.make_splits --data-dir /path/to/FashionMNIST --check-only
python -m fashion_mnist.make_splits
```

重新生成时，先比对已有基准，匹配后才写入输出文件。**不要手动修改 `fashion_mnist/split_checksums.json`。** `--init-reference` 只用于创建新的独立基准，已有基准不能覆盖。

默认验证集为每类 600 张。如果尝试其他验证集规模，必须同时使用独立的 `--out-dir`、`--reference` 路径及 `--init-reference`，不要覆盖当前实验基准。

### 6.3 与 CIFAR-10 一致的加载接口

仓库根目录已有的加载器可直接读取两个数据集，只需切换划分路径：

```python
from make_splits import load_split, load_availability
from fashion_mnist.make_splits import load_data

path = "fashion_mnist/splits/rare_h05_seed0.npz"
clients, z = load_split(path)  # client 索引列表，以及打开的 numpy NpzFile
with z:
    counts = z["counts"]
    val_indices = z["val_indices"]
avail = load_availability(path, "rare_low")  # (500, 100)，bool

images, labels = load_data()  # uint8：(60000, 28, 28)、(60000,)
test_images, test_labels = load_data(train=False)
client_0_images = images[clients[0]]
client_0_labels = labels[clients[0]]
validation_images = images[val_indices]
validation_labels = labels[val_indices]
```

`fashion_mnist.make_splits` 同样提供 `load_split(path)` 和 `load_availability(path, mode)`，参数与返回类型一致。返回的 `NpzFile` 读完后应关闭。

NPZ 的键与 CIFAR-10 相同：`indices`、`ptr`、`counts`、`rare_classes`、`rare_of_client`、`val_indices`、`avail_periodic`、`avail_group`。其中 `indices` 长度为 54,000，`val_indices` 长度为 6,000；其他数组形状沿用第 2.2 节。

CNN batch 的准备方式见 `example_load.py`：像素转为 float32 并除以 255，添加通道维度得到 `[batch, 1, 28, 28]`，标签转为 int64。

### 6.4 划分设置与实现差异

| 类型 | 设置 |
|---|---|
| 每 client 2 类 | `rare_h20`、`rare_h10`、`rare_h05`、`rare_h02` |
| 每 client 1 类 | `rare_c1_h10`、`rare_c1_h05`、`rare_c1_h02` |
| 辅助划分 | `iid`、`dir_a0.1` |

Rare 划分中，每个 rare class 恰好有 h 个 holder，一个 client 最多持有一个 rare class；common class 的 holder 数相差不超过 1。每类的 5,400 张在其 holder 之间平分，余数造成的差异至多 1 张。

| Seed | Rare class ID | FashionMNIST 类别 |
|---|---|---|
| 0 | 3、7 | Dress（连衣裙）、Sneaker（运动鞋） |
| 1 | 2、9 | Pullover（套头衫）、Ankle boot（短靴） |
| 2 | 5、7 | Sandal（凉鞋）、Sneaker（运动鞋） |

FashionMNIST 使用独立的划分实现，保证文件格式和加载接口兼容，不要求与 CIFAR-10 使用完全相同的随机结果。具体差异：

- **IID**：FashionMNIST 每个 client 恰好 540 张、每类 54 张；CIFAR-10 原实现把全局样本打乱后等分，client 内各类数量允许波动。
- **Rare 与 Dirichlet**：holder 构造、随机数调用顺序和种子流独立；所有随机数使用 `RandomState`，具体种子定义记录于 `meta.json`。Dirichlet 的 alpha 为 0.1，整份分配重试直到每个 client 至少有 10 张样本。
- **可用性**：在线概率和周期规则与第 3.4 节相同，具体客户端身份与 trace 不同，应使用本节的数值自检表。

### 6.5 可用性 trace 与自检值

支持 `always`、`random30`、`periodic`、`rare_low` 四种模式，每种 500 轮。其中 `rare_low` 不适用于 IID 和 Dirichlet，调用时会抛出 `ValueError`。

- `always`：全部在线，由加载器返回全 True，其内容哈希纳入基准。
- `random30`：每个 client 每轮独立以 30% 概率在线，同 seed 的划分共用文件。
- `periodic`：两组各 50 个，交替在线 10 轮；rare holder 全在组 0，因此 rare class 可达率恰好为 0.5。
- `rare_low`：rare holder 在线概率 15%，其余为 45%；同 seed 使用相同的底层均匀随机数。

以下为 FashionMNIST 的 `avail.sum()`：

| Seed | `random30` | `rare_low`（`rare_h05`） | `periodic` | `always` |
|---|---:|---:|---:|---:|
| 0 | 15016 | 21059 | 25000 | 50000 |
| 1 | 14728 | 20932 | 25000 | 50000 |
| 2 | 14966 | 21069 | 25000 | 50000 |

完整的实际可达率、每轮最少在线数及各 K 的理论缺席概率见 `fashion_mnist/splits/summary.txt`。训练少于 500 轮时取前 T 行，同一配置下所有方法必须使用同一份 trace。

### 6.6 测试与后续训练约束

已通过测试：样本覆盖、训练/验证隔离、类别与 holder 数、可用性规则、与根目录加载器的兼容性、确定性重生成、损坏文件检测及基准覆盖保护。FashionMNIST 尚未独立完成跨机器/跨 NumPy 版本验证，不沿用 CIFAR-10 的两机验证结论。

后续训练继续遵循第 3 节：固定 local step 数、client 等权聚合、相同配置共用 trace 和初始化种子。非 oracle selector 只在 client 参与后通过 `observe` 获得 histogram；不得提前访问完整 `counts`、rare 元数据或未来在线状态。

使用验证集调参，完整测试集评估。模型输入应适配单通道 28×28；当前数据准备不代表已完成联邦训练或获得实验结果。
