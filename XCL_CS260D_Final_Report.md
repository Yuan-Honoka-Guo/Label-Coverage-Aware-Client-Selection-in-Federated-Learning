# History-Aware Label Coverage for Client Selection in Federated Learning

Di He, Yuan Guo, Zhexiang Li, Chenglong Xia, and Yuyang Yuan  
CS260D · Final Project Report

## Abstract

A class can account for one tenth of the training data and still disappear from federated training for dozens of rounds. This happens when its examples reside on a few clients and the server can invite only a small cohort. We study a client selector that remembers how long each label has been absent and gives overdue labels priority when filling the next cohort. Across 1,200 runs on CIFAR-10 and FashionMNIST, adding label history to the same greedy coverage rule raised rare-class test accuracy by 5.94 and 22.89 percentage points (pp), respectively. Rare-label presence rose from 33.05% to 45.79% of rounds. A frequency-matched control revealed a difference between the datasets. On CIFAR-10, selecting the same clients at approximately the same frequencies recovered most of the rare-class gain over random sampling. On FashionMNIST, scheduling those clients by label recency preserved a further 10.03 pp of rare-class accuracy. The benefit was greatest when a round had too few slots to cover every label. On two-label CIFAR-10 splits, repeatedly favoring the same rare-label holders sometimes reduced overall accuracy.

## 1. Introduction

Consider a class distributed across five of 100 clients. With three clients sampled uniformly per round, the probability that any holder participates is only about 14.4%, even when everyone is online. In our CIFAR-10 runs, the longest absence for such a class averaged 26.3 rounds. When its holders were online less often, that gap grew to 60.0 rounds. During these stretches the server continued to update the classifier using examples of other classes.

A server that knows the class distribution on every client can still make this problem worse. On the same five-holder split, a class-balance oracle selected six distinct labels per round, the maximum possible with three two-label clients. Yet across both datasets and both availability settings it missed the designated rare labels for all 500 rounds. On always-online CIFAR-10 it achieved 27.61% overall accuracy, the highest among the ten selectors in this setting, and 0.00% accuracy on the rare classes. A count of distinct labels per round hides which labels repeatedly lose a place.

We ask whether the server can use the time since each label last appeared to choose among clients at a fixed participation budget. We evaluate three outcomes separately. Does the policy shorten absences? Does it improve the corresponding classes' accuracy? How much of that improvement can be recovered simply by inviting their holders more often? The third question matters because the same scheduling decision changes both the interval between visits and the amount of local training a class receives.

## 2. Related work

Zeng et al. [1] distinguish scarcity of label holders from skew in label proportions at the federation level. We study a temporal consequence of holder scarcity. Even with equal global class sizes, the sequence of selected cohorts can concentrate updates for one class in a few rounds. Fed-CBS [2] scores the class balance of a proposed cohort, while coverage-based methods such as CatFedAvg [3] seek to include more classes in a round. When several cohorts cover the same number of classes, the identities of labels missed in previous rounds can change which cohort is preferable.

Other selectors do remember earlier rounds. RBCS-F [4] maintains a participation deficit for each client, and FedBudget [5] uses client-level feedback to allocate participation. This can bring idle devices back into training, but a class with two holders still has far fewer opportunities to appear than one with twenty. FedEMD [6] uses cumulative label exposure. Two schedules can have the same cumulative exposure even if one spreads a class's updates throughout training and the other delivers them all near the beginning. We compare with each family and with loss-guided selection [7]. Coverage Greedy supplies the closest control because a single parameter removes label history from our selector.

## 3. Problem formulation and method

At round $t$, the server selects up to $K$ available clients. Let $L_i$ be the labels held by client $i$ and $C_t$ the union of the selected clients' labels. We call a label **present** when it belongs to $C_t$. Its presence rate is the fraction of rounds in which it appears. Its maximum gap is its longest consecutive absence, including an absence at the start or end of training. Presence measures the opportunity to train on a class. The examples actually drawn by local SGD determine its training exposure.

For each label $c$, the server keeps an age $A_c$, initialized to zero. If $c$ appeared in the preceding round, its age resets to zero. Otherwise its age increases by one. The weight for the next round is

$$
w_c = 1 + \min(A_c, W-1).
$$

Starting with the labels $C$ already covered by the current choices, the server greedily adds the available, previously observed client with the largest gain

$$
g(i\mid C) = \sum_{c\in L_i\setminus C} w_c.
$$

It adds that client's labels to $C$ before filling the next slot and breaks ties at random. Thus a second holder adds no gain for a label already covered in the round. For example, if two candidates each offer two new labels, one can win because it holds a label absent for six rounds. At $W=10$ that label alone contributes seven units of gain.

Clients report their histograms after first participating. A warm-up gives priority to unseen clients (34 rounds at $K=3$), followed by one exploration slot while unseen clients remain available. The selector receives neither designated rare-label identities nor future availability. With $W=1$, all label weights equal one. Under the shared exploration and tie-breaking rules, implementation checks confirmed that this setting and Coverage Greedy chose the same clients round by round.

## 4. Experimental design

We partition CIFAR-10 and FashionMNIST across 100 clients. Every class contributes 4,500 training images on CIFAR-10 or 5,400 on FashionMNIST. In the five core partitions, two-label clients have $h\in\{2,5,20\}$ holders per designated label, and one-label clients have $h\in\{5,10\}$. The two-label $h=20$ and one-label $h=10$ partitions are controls with equal holder counts across classes. We retain the two designated labels when aggregating core metrics so the same outcome is measured in all five partitions.

Each partition uses $K\in\{3,5\}$ with either all clients online or reduced availability for designated-label holders (0.15 per round versus 0.45 for other clients). The resulting 20 configurations per dataset, three seeds, two datasets and ten selectors give 1,200 core runs. In each of 500 rounds, participating clients train a small CNN for ten SGD steps, with batch size 50 and learning rate 0.01. The server averages their models equally. This setup prevents a holder with a larger local dataset from receiving more steps or a larger aggregation weight merely because of its size.

We evaluate every five rounds and average test accuracy over the final ten evaluations (rounds 455–500). Rare-class accuracy averages accuracy on the two designated classes. For paired comparisons we average the three seeds within each configuration, compute the difference between selectors, and bootstrap the paired configurations. Accuracy comparisons use 20 pairs per dataset, and pooled coverage comparisons use 40. The intervals below describe individual comparisons across this grid.

## 5. Results

**Table 1. Core comparisons.** Accuracy and presence are percentages. Presence and maximum gap are averaged across designated labels and runs on both datasets. Each gap is measured in rounds.

| Selector | CIFAR-10 mean | CIFAR-10 rare | FashionMNIST mean | FashionMNIST rare | Presence | Max gap |
|---|---:|---:|---:|---:|---:|---:|
| Random | 17.32 | 3.68 | 50.06 | 23.84 | 19.89 | 40.85 |
| Size-proportional | 17.25 | 6.11 | 52.03 | 38.72 | 29.50 | 19.87 |
| Coverage Greedy | 21.99 | 7.78 | 56.41 | 39.49 | 33.05 | 25.15 |
| Class-balance oracle | 22.05 | 5.30 | 53.32 | 23.04 | 20.48 | 219.58 |
| RBCS-F (fairness queue) | 17.27 | 6.50 | 52.07 | 35.01 | 27.34 | 14.02 |
| Fed-CBS | 20.77 | 5.64 | 54.08 | 33.24 | 26.85 | 34.58 |
| rpow-d | 16.60 | 5.89 | 49.70 | 38.82 | 25.22 | 50.42 |
| FedEMD | 17.41 | 3.92 | 50.15 | 26.62 | 20.09 | 37.48 |
| FedBudget | 17.53 | 6.77 | 51.20 | 39.80 | 29.71 | 38.26 |
| **Label recency ($W=10$)** | **22.27** | **13.71** | **61.61** | **62.38** | **45.79** | **10.72** |

### 5.1 What does label history add?

Relative to Coverage Greedy, recency improved rare-class accuracy in 18 of 20 configurations on each dataset. The paired gain was 5.94 pp on CIFAR-10 (95% interval 3.63 to 8.40) and 22.89 pp on FashionMNIST (15.31 to 30.72). The mean-accuracy results differed. FashionMNIST gained 5.20 pp (3.69 to 6.66), while CIFAR-10 gained 0.28 pp (−0.33 to 0.93). All eight CIFAR-10 mean-accuracy losses occurred on two-label partitions. Across the eight one-label configurations, mean accuracy improved each time.

Client fairness also reduced long absences. RBCS-F had the shortest gaps among the nine baselines, at 14.02 rounds. Tracking label age shortened that figure by another 3.30 rounds (2.42 to 4.19). This comparison shows why the unit of fairness matters when clients hold different labels. A stronger claim about the worst-performing class remains unresolved. On CIFAR-10, even the recency selector averaged only 0.55% worst-class accuracy in the four-method core analysis, leaving little room to distinguish methods near zero.

### 5.2 How much of the gain comes from timing?

We randomized the rounds in which clients participated while targeting each client's selection count from its corresponding recency run. This comparison covers the three scarce-holder partitions, both budgets, both availability settings and three seeds, giving 12 paired configurations per dataset. Table 2 uses this subset throughout.

**Table 2. Rare-class accuracy under frequency matching.** The last column gives the paired recency gain in percentage points with its 95% bootstrap interval.

| Dataset | Random | Frequency-matched random | Label recency | Recency gain over matched control |
|---|---:|---:|---:|---:|
| CIFAR-10 | 0.99% | 10.50% | 11.58% | +1.08 [−0.98, 3.23] |
| FashionMNIST | 11.63% | 50.04% | 60.08% | +10.03 [8.38, 11.68] |

On CIFAR-10, changing which clients were invited recovered most of the improvement over random sampling. Recency raised rare-label presence by a further 6.10 pp, yet its rare-accuracy advantage over frequency matching was uncertain. On FashionMNIST, recency improved rare accuracy in all 12 pairs. The mean longest gap fell from 18.06 to 14.46 rounds. This is evidence that the schedule matters beyond invitations alone. Realized rare-holder shares still differed by about half a percentage point on each dataset, and randomizing invitation times also changes cohort composition and local minibatches. The residual difference therefore cannot be attributed entirely to gap length.

### 5.3 What happens during an absence, and when do gains disappear?

Across 480 core runs from four selectors, we grouped class-level test evaluations from round 100 onward by time since the label last appeared. Under recency on FashionMNIST, rare-class accuracy averaged 75.9% in rounds when the class was present, 41.0% after one or two absent rounds, and 12.8% after three to five. These groups contain 4,541, 4,160 and 804 class-evaluation observations, respectively. The corresponding CIFAR-10 accuracies were 23.1%, 2.0% and 0.0% to one decimal place. These are repeated observations within runs. They show how closely performance tracked recent coverage, while leaving open how much of the decline an additional absent round caused.

A periodic trace forced rare-label holders offline for ten of every twenty rounds. Across 18 runs, FashionMNIST rare accuracy fell by an average of 50.9 pp from the end of the online phase to the end of the offline phase under recency, versus 37.4 pp under Coverage Greedy. Regular access helped the classifier recover when a holder was available, but the learned accuracy proved fragile during a forced outage.

The participation budget determines whether there is a scheduling decision to make at all. With five holders per designated label, two labels per client and all clients online, raising $K$ from 3 to 5 to 10 reduced the rare-accuracy advantage over Coverage Greedy from 14.3 to 8.8 to −0.1 pp on CIFAR-10 and from 36.5 to 10.7 to −0.1 pp on FashionMNIST. At $K=10$, both selectors already reached about 99% presence. Increasing the number of holders had a similar effect. With $K=3$ on FashionMNIST, the advantage fell from 60.9 pp at two holders to 5.0 pp at twenty. On the IID and Dirichlet(0.1) controls at $K=3$, mean accuracy matched Coverage Greedy to the reported precision on both datasets.

## 6. Limitations and future work

**When should an overdue label get priority?** Replay of the two- and five-holder, always-online splits at $K=3$ found that multiple clients tied for the best unweighted coverage in 96–100% of greedy choices. Both selectors covered about 5.91 labels per round, but the age rule assigned 31–33% of client slots to rare-label holders, who made up only 4–10% of clients. Each designated class received about 14% of SGD exposure against a uniform share of 10%. The least-trained common class received 7.6–8.0%. This offers a concrete explanation for the CIFAR-10 losses. Raising $W$ from 10 to 20 reproduced the same choices in all 120 core recency runs.

A more selective rule would leave ties random until a label has missed a specified number of rounds. In the two-holder replay, waiting until the age exceeded two rounds reduced rare-holder participation from 30.7% to 22.6%, while a threshold of five reduced it to 13.1%. The number of distinct labels per round stayed near 5.9. A second candidate boosts labels whose exponentially averaged presence falls below a target. Replay establishes that these rules change the schedule. Their trained-model accuracy remains unverified here. The decisive comparison is whether either rule recovers common-class accuracy on the two-label CIFAR-10 splits while retaining the rare-class gain.

**How much does order alone matter?** A stricter control would replay whole cohorts on always-online traces, permuting their order while reusing each cohort's local minibatches. That design preserves client counts, co-participants and sampled label totals. It would directly test whether spacing the same rare-class updates differently improves retention. Reporting classwise accuracy at fixed gap lengths alongside the mean of the two lowest class accuracies would also show whether improvements extend beyond the two designated labels when the single worst class is at the floor.

**How broadly do the comparisons transfer?** The experiments use three seeds, a small CNN, static partitions and equal-weight aggregation. The class-balance oracle, Fed-CBS and FedEMD receive upfront label histograms. Several published selectors were adapted to the fixed client-count budget. The two training backends were cross-checked on Random and Coverage Greedy. A common-runner comparison would strengthen small margins, especially on CIFAR-10. For claims across all baselines, the presentation proposed paired signed-rank tests with Holm correction. The results reported here use per-comparison bootstrap intervals. Broader testing should include settings where few clients hold a label *and* those clients have few examples, since our design deliberately fixes the global class totals.

## 7. Conclusion

The clearest benefit of label history arose when several cohorts covered equally many classes, but some choices would leave the same class waiting again. Remembering the last appearance helped the server break those ties and reduced the average maximum gap from 25.15 to 10.72 rounds relative to Coverage Greedy. On FashionMNIST, regular scheduling retained an accuracy advantage after matching invitation frequencies. On CIFAR-10, matching frequencies recovered most of the rare-class benefit, and repeatedly inviting a few holders sometimes cost mean accuracy. These findings motivate a threshold for intervening in a tie, with performance judged on both the labels brought back and those displaced.

## 8. Contributions

**Chenglong Xia — baseline design, implementation, experiments and writing.** I designed the comparison between fairness to clients and coverage of labels. I implemented or adapted eight selectors for the shared participation budget. These were Random, Size-proportional, Coverage Greedy, the fairness-queue variant of RBCS-F, Fed-CBS, rpow-d, FedEMD and FedBudget. I logged local SGD exposure and loss and ran the baseline experiments. Those measurements let us distinguish selecting a holder from actually training on its rare label. I prepared the experiments slide and notes and wrote the baseline methods and comparative analysis. 


## References

1. W. Zeng et al. “Disentangling Federated Learning Heterogeneity: A Dual-Perspective Analysis of Quantifying Skew Versus Scarcity.” AISTATS, 2026.
2. J. Zhang et al. “Fed-CBS: A Heterogeneity-Aware Client Sampling Mechanism for Federated Learning via Class-Imbalance Reduction.” ICML, 2023.
3. D. Sarkar et al. “CatFedAvg: Optimising Communication-Efficiency and Classification Accuracy in Federated Learning.” arXiv:2011.07229, 2020.
4. T. Huang et al. “An Efficiency-Boosting Client Selection Scheme for Federated Learning with Fairness Guarantee.” IEEE Transactions on Parallel and Distributed Systems, 2021.
5. J. Song et al. “FedBudget: A Budget-Aware Federated Learning Method for Communication-Constrained Distributed Data Mining.” Applied Sciences, 2026.
6. J. Huang et al. “Is Shapley Value Fair? Improving Client Selection for Mavericks in Federated Learning.” arXiv:2106.10734, 2021.
7. Y. J. Cho, J. Wang and G. Joshi. “Towards Understanding Biased Client Selection in Federated Learning.” AISTATS, 2022.
