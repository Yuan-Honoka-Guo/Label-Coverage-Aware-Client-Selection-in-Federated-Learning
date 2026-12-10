# Table I — Accuracy (%) and rare-label coverage

20 configurations per dataset; three seeds per configuration; 40 configurations per method for pooled coverage. Accuracy is the mean of the final 10 evaluations. Bold = best at full precision.

| Method | CIFAR-10 mean | CIFAR-10 rare | FMNIST mean | FMNIST rare | Presence (%) | Max gap (rounds) |
|---|---:|---:|---:|---:|---:|---:|
| Random | 17.32 | 3.68 | 50.06 | 23.84 | 19.89 | 40.85 |
| Class-balance oracle | 22.05 | 5.30 | 53.32 | 23.04 | 20.48 | 219.58 |
| Coverage greedy | 21.99 | 7.78 | 56.41 | 39.49 | 33.05 | 25.15 |
| RBCS-F | 17.27 | 6.50 | 52.07 | 35.01 | 27.34 | 14.02 |
| Size-prop | 17.25 | 6.11 | 52.03 | 38.72 | 29.50 | 19.87 |
| Fed-CBS | 20.77 | 5.64 | 54.08 | 33.24 | 26.85 | 34.58 |
| rpow-d | 16.60 | 5.89 | 49.70 | 38.82 | 25.22 | 50.42 |
| FedEMD | 17.41 | 3.92 | 50.15 | 26.62 | 20.09 | 37.48 |
| FedBudget | 17.53 | 6.77 | 51.20 | 39.80 | 29.71 | 38.26 |
| Ours (W=10) | **22.27** | **13.71** | **61.61** | **62.38** | **45.79** | **10.72** |

## Ours versus strongest baseline (per metric)

| Metric | Strongest baseline | Baseline | Ours | Improvement (pp or rounds saved) |
|---|---|---:|---:|---:|
| cifar10_mean_pct | Class-balance oracle | 22.05 | 22.27 | +0.22 |
| cifar10_rare_pct | Coverage greedy | 7.78 | 13.71 | +5.94 |
| fmnist_mean_pct | Coverage greedy | 56.41 | 61.61 | +5.20 |
| fmnist_rare_pct | FedBudget | 39.80 | 62.38 | +22.59 |
| presence_pct | Coverage greedy | 33.05 | 45.79 | +12.74 |
| max_gap_rounds | RBCS-F | 14.02 | 10.72 | +3.30 |

Positive means better for Ours. A negative value is a disadvantage. These are descriptive comparisons, not statistical significance tests. FedEMD uses calibrated beta=0.0001. Baselines and team use different runner backends; raw-log and cross-team input checks are outside this script.
