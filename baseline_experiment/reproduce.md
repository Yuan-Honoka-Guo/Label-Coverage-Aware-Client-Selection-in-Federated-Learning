# Reproduce the six baseline experiments

## 1. Scope and fixed protocol

Run the six baselines only: `random`, `rbcs_f`, `coverage_greedy`, `size_prop`, `fed_cbs`, `rpow_d`. These are adaptations to the common experiment, not full reproductions of the original papers. No Ours, frequency-matched random, or optional auxiliary experiments are required to reproduce this result set.

| Parameter | Value |
|---|---|
| Datasets | CIFAR-10, FashionMNIST |
| Clients / classes | 100 / 10 |
| Splits | rare_h20, rare_h05, rare_h02, rare_c1_h10, rare_c1_h05 |
| Clients per round | 3, 5 |
| Availability | always, rare_low |
| Seeds | 0, 1, 2 |
| Rounds | 500 |
| Local steps / batch size | 10 / 50 |
| Optimizer / LR | SGD without momentum / 0.01 |
| Aggregation | Equal client weight FedAvg |
| Model | Conv 32/64/64, ReLU, max pooling, adaptive average pool 2x2, FC 256/128/10 |
| Evaluation | Full test set every 5 rounds; last 10 evaluations averaged |
| Input | uint8 pixels converted to float / 255; no augmentation |

The expected core grid is 2 x 5 x 2 x 2 x 3 x 6 = 720 GPU runs (360 per dataset, 240 groups of three seeds).

Method-specific settings: RBCS-F virtual queue target K/100; coverage greedy warm-up ceil(100/K), unknown gain 0.5, uniform tie-breaking; Size-prop size-weighted sampling without replacement; Fed-CBS equal-weight QCID, oracle histograms, first-client exploration lambda=10, beta_m=m and floor=1e-20; rpow-d candidate pool d=10, size-weighted sampling, initial loss infinity and uniform ties. `fed_cbs_sample` is optional and is not in the published six-method grid.

## 2. Environment

The original machine was Windows with an NVIDIA RTX 3080, Python 3.12 in Anaconda. The portable environment below is a starter, not a verified lock of the historical environment. Obtain the actual `requirements-lock.txt` and `environment-details.txt` from the original environment if available. Review the lock for machine-local paths or credentials before committing.

From the repository root, Windows Anaconda Prompt:

```cmd
conda env create -f baseline_experiment/environment.yml
conda activate cs260d-baselines
```

Install PyTorch using the official installation selector at https://pytorch.org/get-started/locally/ for your OS and compatible CUDA wheel. For closest reproduction use the original torch version/build and package versions from the recorded lock, not an arbitrary latest wheel. The exact CUDA wheel index depends on that build. Install the remaining dependencies if needed:

```cmd
python -m pip install -r baseline_experiment/requirements.txt
python -m pip check
nvidia-smi
python -c "import sys,torch,numpy,matplotlib; print(sys.version); print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); print(numpy.__version__,matplotlib.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

CUDA should be available for GPU reproduction. CPU mode is useful only for smoke tests. Even with fixed seeds and deterministic cuDNN settings, exact bitwise agreement across devices or PyTorch/CUDA/NumPy versions is not guaranteed.

## 3. Prepare shared data (from repository root)

Use the team's checked-in `splits/` and `fashion_mnist/splits/` unchanged, including all availability traces. Do not create new partitions or update reference checksums for this reproduction.

Download the official CIFAR-10 Python archive from https://www.cs.toronto.edu/~kriz/cifar.html and extract the folder `cifar-10-batches-py/` into the repository root (not into `baseline_experiment/`). It must contain `data_batch_1` through `data_batch_5` and `test_batch`. Only use trusted official pickle data.

```cmd
python -m fashion_mnist.download_data
python -m fashion_mnist.make_splits --check-only
```

The official FashionMNIST raw files live at `fashion_mnist/raw/`. See the root `HANDOFF.md` for CIFAR-10 checksum/partition validation. Raw images are local only; do not commit them. If split data is missing, recover the team's exact checked-in versions rather than generating substitutes.

## 4. Run tests and smoke test

All remaining commands are executed **inside `baseline_experiment/`**:

```cmd
cd baseline_experiment
python -m unittest discover -s tests -p "test_baseline*.py" -v
python run_baselines.py --dataset cifar10 --split rare_h05 --seed 0 --avail always --K 3 --method all --device cuda --rounds 5 --output-root runs_smoke_repro
```

Repeat the smoke test with `--dataset fashion_mnist` if desired. Smoke outputs must not be mixed with the published 500-round results. Rerun into a fresh output directory if a smoke result already exists.

## 5. Reproduce the complete GPU grid

The following commands write to fresh local directories, preserving the published logs. The dry-run prints 360 jobs for each dataset.

```cmd
python run_experiments.py --stage e1 --dataset cifar10 --methods all --output-root runs_repro_cifar10 --dry-run
python run_experiments.py --stage e1 --dataset fashion_mnist --methods all --output-root runs_repro_fashion_mnist --dry-run
python run_experiments.py --stage e1 --dataset cifar10 --methods all --device cuda --output-root runs_repro_cifar10
python run_experiments.py --stage e1 --dataset fashion_mnist --methods all --device cuda --output-root runs_repro_fashion_mnist
```

FashionMNIST output contains the additional `fashion_mnist/` directory. The runner can skip existing complete and configuration-matched jobs, but does not resume incomplete training from checkpoints. Archive incomplete run folders manually before restarting; never delete the published originals. The new runs use V2 direct exposure logging; 180 historical CIFAR-10 runs used V1 and have reconstructed exposure sidecars.

Single configuration example (use a fresh output root if it already exists):

```cmd
python run_baselines.py --dataset cifar10 --split rare_h05 --seed 0 --avail always --K 3 --method fed_cbs --device cuda --output-root runs_repro_cifar10
```

## 6. Reproduce the archived selection-only results (optional)

The original CIFAR-10 selection-only archive contains the three original methods on the five core splits, K=3/5, two availability modes and three seeds: 180 runs, not the full E0 grid. This command recreates that matrix without training:

```cmd
python run_experiments.py --stage e0 --dataset cifar10 --methods old --splits rare_h20 rare_h05 rare_h02 rare_c1_h10 rare_c1_h05 --budgets 3 5 --avails always rare_low --seeds 0 1 2 --output-root runs_repro_selection
```

To run the expanded E0 matrix separately (optional):

```cmd
python run_experiments.py --stage e0 --dataset both --methods all --output-root runs_repro_selection --dry-run
```

This lists 3,060 jobs, including the five model-independent selectors. rpow-d is excluded because it requires real training losses. Use a distinct output root for the full sweep if needed. Selection-only reports coverage but not accuracy or observed SGD exposure.

## 7. Legacy exposure and CSV aggregation

The original results are in `runs_cifar10/` and `runs_fashion_mnist/`. Preserve their `config.json`, `rounds.jsonl`, `eval.jsonl`, `summary.json`, and any `exposure_backfill.json`. Existing sidecars are already part of the historical result set. Only reconstruct missing legacy sidecars if the original V1 trainer, ordered split indices, labels, and NumPy permutation behavior are confirmed unchanged:

```cmd
python backfill_exposure.py --runs-root runs_cifar10 --confirm-v1
```

This does not rerun GPU training. It refuses differing existing sidecars. V2 runs directly log exposure and do not need backfill. Historical local losses cannot be reconstructed exactly without training.

Rebuild the CSV exports from published results without changing published summary files:

```cmd
python compare_baselines.py --roots runs_cifar10 runs_fashion_mnist --out baseline_comparison_repro
```

Or aggregate newly reproduced runs:

```cmd
python compare_baselines.py --roots runs_repro_cifar10 runs_repro_fashion_mnist --out baseline_comparison_repro
```

Expected: 720 runs and 240 groups, with seeds 0/1/2 per group. Use `warnings.txt` to investigate discrepancies. The original `per_run.csv` paths use Windows separators; rerunning aggregation creates paths native to the current OS. All proportions are stored as fractions, and `_std` is the across-seed sample standard deviation. Published results may differ slightly from a rerun across hardware/software versions. No GPU rerun is needed merely to regenerate CSVs.

## 8. Artifacts and limitations

- `baseline_comparison/summary.md`: interpretation; `per_run.csv` and `mean_std.csv`: published tables.
- `runs_cifar10/`, `runs_fashion_mnist/`: 720 training runs; `runs_cifar10_selection/`: 180 selection-only runs.
- `split_diagnostics.csv`: optional diagnostics of the shared partitions.
- Existing V1 exposure is reconstructed, not observed during the original SGD steps.
- `final_worst_acc` averages the minimum per-class accuracy at each final evaluation; severe floor effects limit discrimination. A larger model is not guaranteed to fix this.
- This document intentionally excludes additional group experiments.
