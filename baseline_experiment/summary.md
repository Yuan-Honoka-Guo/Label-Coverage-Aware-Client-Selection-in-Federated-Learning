# Baseline Reproduction — Experimental Summary

## 1. Experimental Setup

We completed 720 federated learning training runs for six client selection baselines:

- Random
- RBCS-F (fairness-only variant)
- Coverage Greedy
- Size-Proportional Sampling
- Fed-CBS (equal-weight QCID)
- Power-of-Choice (rpow-d)

The experiments cover the following configurations:

| Parameter | Setting |
|---|---|
| Datasets | CIFAR-10, FashionMNIST |
| Number of clients | 100 |
| Clients per round | 3, 5 |
| Data partitions | rare_h20, rare_h05, rare_h02, rare_c1_h10, rare_c1_h05 |
| Availability | always, rare_low |
| Random seeds | 0, 1, 2 |
| Communication rounds | 500 |
| Local steps | 10 |
| Batch size | 50 |
| Optimizer | SGD without momentum |
| Learning rate | 0.01 |
| Aggregation | Equal-weight FedAvg |
| Evaluation interval | Every 5 rounds |

All baselines use the same lightweight CNN with three convolutional layers (32, 64, and 64 channels) and two fully connected layers (256 → 128 → 10).

The model contains approximately 90K trainable parameters. Final accuracy metrics are averaged over the last ten evaluations, followed by aggregation across three seeds.

The complete experimental grid contains 720 runs and 240 method-configuration groups. All groups contain three valid seeds, and no duplicate runs or missing metric values were found in the exported CSV files.

## 2. Overall Results

The following tables report descriptive averages across the 20 core configurations and three seeds for each method and dataset. Configuration-specific mean and standard deviation values are available in the accompanying CSV files.

### CIFAR-10

| Method | Mean Acc (%) ↑ | Rare Acc (%) ↑ | Rare Max Gap ↓ | Labels/Round ↑ |
|---|---:|---:|---:|---:|
| Random | 14.54 | 3.98 | 39.52 | 4.74 |
| RBCS-F | 14.63 | 5.14 | 13.68 | 4.76 |
| Coverage Greedy | 17.72 | 4.89 | 30.94 | 6.06 |
| Size-prop | 14.53 | 4.93 | 20.48 | 4.81 |
| Fed-CBS | 16.66 | 4.51 | 34.03 | 5.69 |
| rpow-d | 13.86 | 4.37 | 70.03 | 4.74 |

### FashionMNIST

| Method | Mean Acc (%) ↑ | Rare Acc (%) ↑ | Rare Max Gap ↓ | Labels/Round ↑ |
|---|---:|---:|---:|---:|
| Random | 39.62 | 14.22 | 40.27 | 4.73 |
| RBCS-F | 40.87 | 24.42 | 14.87 | 4.74 |
| Coverage Greedy | 47.13 | 27.58 | 33.39 | 6.06 |
| Size-prop | 40.51 | 25.48 | 22.63 | 4.81 |
| Fed-CBS | 44.67 | 20.70 | 33.12 | 5.74 |
| rpow-d | 39.45 | 26.79 | 36.35 | 4.63 |

## 3. Key Findings

### Coverage Greedy is a strong baseline for overall performance.

Coverage Greedy achieves the highest mean accuracy in 37 out of 40 experimental configurations and the highest average number of covered labels per round in all 40 configurations.

However, maximizing immediate label coverage does not necessarily prevent rare-label starvation.

For example, on FashionMNIST with rare_h02, K=3, and rare_low availability, Coverage Greedy achieves 51.24% mean accuracy but only 0.50% rare-class accuracy. Its average rare-label maximum absence gap reaches 184.83 rounds.

This provides motivation for explicitly tracking temporal label coverage rather than optimizing only per-round coverage.

### RBCS-F reduces temporal gaps through client-level fairness.

RBCS-F achieves or ties for the shortest rare-label maximum gap in 29 out of 40 configurations.

Its maximum client selection share is close to the uniform participation reference of 1%.

Nevertheless, shorter absence gaps do not consistently translate into higher rare-class accuracy. The results suggest that client participation regularity alone is insufficient to address all label-level training imbalances.

### Size-prop substantially increases rare-label training exposure.

In the FashionMNIST rare_h05, K=3, always configuration, the rare-label SGD exposure is:

| Method | Rare SGD Share |
|---|---:|
| Random | 7.91% |
| RBCS-F | 8.23% |
| Size-prop | 19.46% |

The corresponding rare-class accuracies are 15.52%, 11.31%, and 31.53%, respectively.

This illustrates the objective-weight confound: equal global class sizes do not imply equal effective training exposure when clients execute fixed local steps and are aggregated equally.

Size-prop is therefore an important control for distinguishing increased rare-label training exposure from improved temporal scheduling.

### Fed-CBS improves overall coverage and accuracy but may neglect extremely rare labels.

Fed-CBS achieves the second-highest aggregate mean accuracy on both datasets.

However, under severe holder scarcity, minimizing class-distribution imbalance may favor clients with more balanced local distributions rather than rare holders.

For example, on FashionMNIST with rare_h02, K=3, and always availability, Fed-CBS achieves a rare-label presence rate of 4.17%, compared with 5.40% for Random.

### Power-of-Choice is sensitive to the downstream model and random seed.

The rpow-d baseline shows substantially different behavior across CIFAR-10 and FashionMNIST.

Historical local loss is not necessarily a reliable indicator of rare-label absence. In several configurations, rpow-d exhibits long rare-label absence gaps or high across-seed variance.

## 4. Worst-Class Accuracy and Training Limitations

A major limitation is the low downstream classification accuracy under extreme non-IID partitions.

- CIFAR-10: 351 of 360 runs have a final worst-class accuracy of zero.
- FashionMNIST: 240 of 360 runs have a final worst-class accuracy of zero.
- Single-label CIFAR-10 configurations achieve approximately 11–12% average overall accuracy, close to the 10% chance level.

The worst-class metric is defined as the average of the minimum per-class accuracy at each of the final ten evaluations. It is not equivalent to the minimum of the ten-evaluation average per-class accuracies.

Possible explanations include severe client drift, low participation rates, limited training rounds, imbalanced effective SGD exposure, and the downstream CNN and optimization configuration.

These results do not independently establish which factor is responsible. In particular, a larger downstream model is not guaranteed to solve the problem.

The substantial floor effect makes worst-class accuracy less discriminative than rare-class accuracy and temporal coverage metrics in the current experiments.

## 5. Implications for Our Proposed Method

The baseline results motivate evaluating the proposed method against three distinct mechanisms:

1. Coverage Greedy: whether label-level temporal memory improves upon immediate label coverage.
2. RBCS-F: whether label-level memory improves upon client-level participation fairness.
3. Size-prop and frequency-matched random: whether gains arise from better scheduling rather than simply increasing rare-label training exposure.

The proposed method should be evaluated using rare-label presence, normalized presence, maximum and P95 absence gaps, actual SGD label exposure, and downstream classification accuracy.

Selection-based metrics provide evidence independent of the downstream architecture for selectors that do not depend on model feedback. Power-of-Choice is an exception because its client selection depends on historical training loss.

## 6. Reproduction Notes and Artifacts

- `per_run.csv`: all 720 individual training results.
- `mean_std.csv`: configuration-specific mean and sample standard deviation across three seeds.
- `config.json`: experiment configuration and method-specific parameters.
- `rounds.jsonl`: client selection and label coverage records.
- `eval.jsonl`: downstream evaluation records.
- `exposure_backfill.json`: reconstructed SGD exposure for the 180 legacy runs.
- The remaining 540 runs record actual SGD exposure directly.

RBCS-F is implemented as a fairness-only virtual-queue variant. Fed-CBS uses equal-weight QCID to match the shared fixed-step, equal-weight training protocol and receives label histograms before client selection. Power-of-Choice uses historical local loss with a candidate pool of size 10.

These are baseline adaptations under a shared experimental protocol rather than complete reproductions of every original paper's experimental settings.

The comparisons above are descriptive. Statistical significance, the proposed method's performance, and causal claims regarding catastrophic forgetting require further analysis by the team.