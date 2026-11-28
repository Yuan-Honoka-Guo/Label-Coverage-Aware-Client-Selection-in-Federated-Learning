**Label-Coverage-Aware Client Selection in Federated Learning**


*Research Question*
In federated learning, only a subset of clients can participate in each training round. Under non-IID data, this partial participation may cause some labels—especially rare labels—to be repeatedly missing from training.


We ask: Can client selection explicitly account for label coverage across training rounds to prevent label starvation and improve rare-class and worst-class performance? More specifically, we study whether prioritizing clients that contain labels that have been underrepresented or missing in recent rounds can outperform random sampling and class-balance-based client selection under the same participation budget.

The CIFAR-10 and FashionMNIST experiments cover 480 training runs. See the [results summary](label_coverage_experiment/results/SUMMARY.md), [raw logs](label_coverage_experiment/results/core_raw_logs.tar.gz), and [reproduction guide](label_coverage_experiment/REPRODUCE.md).

*Key contributions*:


LCD-aware client selection: Move beyond the traditional focus on Label Distribution Skew (LDS) by explicitly considering label coverage deficiency during client selection.
History-aware label coverage: Maintain an observation window over recent training rounds to track label exposure and prioritize clients containing labels that have been repeatedly underrepresented or missing.

*Related Work*


Fed-CBS: A Heterogeneity-Aware Client Sampling Mechanism for Federated Learning via Class-Imbalance Reduction (ICML2023)
Heterogeneity-Guided Client Sampling: Towards Fast and Efficient Non-IID Federated Learning (Neurips 2024)
Disentangling Federated Learning Heterogeneity: A Dual-Perspective Analysis of Quantifying Skew Versus Scarcity (AISTATS 2026)


*Teamwork*


[Yuan Guo]: CIFAR-10 & Experiment Design
[Dee He]: FashionMNIST & Experiment Design
[Zhexiang Li]: Literature Review
[Chenglong]: Baseline Paper Reproduction
[Yuyang]: Method & Main Experiment
