# Baseline Experiments

Six client-selection baselines for the CS260D group project. The shared data, fixed partitions, and availability traces remain at the parent repository root.

- [Reproduction instructions](reproduce.md)
- [Experimental summary](baseline_comparison/summary.md)
- [Per-run results](baseline_comparison/per_run.csv)
- [Across-seed results](baseline_comparison/mean_std.csv)
- [Validation warnings](baseline_comparison/warnings.txt)

The core grid contains 720 GPU runs: 360 per dataset, six methods, five splits, two client budgets, two availability modes, and three seeds. The original CIFAR-10 selection-only directory contains 180 runs for the three original selectors, not the full E0 grid. Selection-only cannot faithfully execute rpow-d, which requires model feedback.

The baselines are adaptations under a common training protocol: RBCS-F is fairness-only, Fed-CBS uses equal-weight QCID and oracle histograms, and rpow-d uses a size-weighted candidate pool of 10 and historical local losses. This folder does not implement Ours or frequency-matched random.

Raw training logs and any legacy exposure sidecars should be retained. If they are too large for ordinary Git, publish an archive separately and record its URL and checksum here. Do not silently omit raw logs.
