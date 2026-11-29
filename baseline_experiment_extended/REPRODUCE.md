# Extended aligned baselines: reproduction guide

This is a new experiment directory, not an in-place upgrade. Extract `baseline_experiment_extended/` beside `label_coverage_experiment/` and the existing `baseline_experiment_aligned/`. Never overwrite old code or outputs. The target methods are RBCS-F, size-prop, Fed-CBS, rpow-d, FedEMD and FedBudget. `--methods target` selects exactly these six; `all` includes Random and Coverage Greedy as well. The two shared methods are retained for optional cross-checking only. Both hosts must use the same Git commit, input reference files and official raw images. Do not launch two processes into the same output root on the same machine.

## Environment and data
Reuse your already validated aligned GPU environment if available. Otherwise, on NVIDIA machines with a driver supporting CUDA 12.4:

```sh
conda env create -f environment.yml
conda activate fl-baselines-extended
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -c "import torch,numpy,matplotlib; print(torch.__version__,torch.version.cuda,numpy.__version__,matplotlib.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python -m pip freeze > requirements-local.txt
nvidia-smi > environment-local.txt
```

The proposed versions match the teammate's documented core environment; record actual versions on each host. Do not blindly install a Linux conda-explicit lock on Windows. Different GPU/driver/builds may not be bitwise identical. Actual versions are also recorded in each config.

The sibling `label_coverage_experiment/flsim/data.py` and complete `inputs/{cifar10,fashion_mnist}` including `reference.json`, split NPZs, validation indices and availability NPYs must be committed. No new partitions. Reuses original raw images in repo root `cifar-10-batches-py/` and `fashion_mnist/raw/`, or the teammate's `datasets/` layout. To download missing FashionMNIST data, from the sibling teammate directory run `python -m flsim prepare-data --datasets fashion_mnist`; similarly use `cifar10` on the other host. Do not commit raw image datasets. Run from this extended directory:

```sh
python -m unittest discover -s tests -v
python -c "from aligned_inputs import team_data; print(team_data().validate_inputs('fashion_mnist'))"
```

Change the dataset argument for CIFAR-10. If both datasets are assigned to one host, validate both. Tests use synthetic CPU inputs plus teammate source, not a substitute for real GPU smoke testing.

## GPU smoke (six methods per dataset)
```sh
python run_experiments.py --stage e1 --dataset cifar10 --methods target --splits rare_h05 --budgets 3 --avails always --seeds 0 --rounds 5 --device cuda --output-root runs_extended_smoke_cifar10
python run_experiments.py --stage e1 --dataset fashion_mnist --methods target --splits rare_h05 --budgets 3 --avails always --seeds 0 --rounds 5 --device cuda --output-root runs_extended_smoke_fashion_mnist
```

## Focus grid (72 full-length runs, 36 per dataset)
```sh
python run_experiments.py --stage e1 --dataset cifar10 --methods target --splits rare_h05 --budgets 3 --avails always rare_low --seeds 0 1 2 --device cuda --output-root runs_extended_cifar10
python run_experiments.py --stage e1 --dataset fashion_mnist --methods target --splits rare_h05 --budgets 3 --avails always rare_low --seeds 0 1 2 --device cuda --output-root runs_extended_fashion_mnist
python check_results.py --dataset both --focus
python compare_baselines.py --roots runs_extended_cifar10 runs_extended_fashion_mnist --out baseline_comparison_extended_focus
```

## Full core grid (720 runs, 360 per dataset)
```sh
python run_experiments.py --stage e1 --dataset both --methods target --dry-run
python run_experiments.py --stage e1 --dataset cifar10 --methods target --device cuda --output-root runs_extended_cifar10
python run_experiments.py --stage e1 --dataset fashion_mnist --methods target --device cuda --output-root runs_extended_fashion_mnist
```

Each dataset uses 5 splits (`rare_h20`, `rare_h05`, `rare_h02`, `rare_c1_h10`, `rare_c1_h05`), K=3/5, availability always/rare_low, seeds 0/1/2, 6 selectors. Same 357K CNN, deterministic eager SGD, 500 rounds, 10 local steps, batch 50, lr .01, equal client FedAvg, test every 5 rounds, last ten evaluations averaged. Use the same output root in focus and full runs; completed jobs are skipped only when configuration/source/reference and log lengths match. Incomplete directories must be archived OUTSIDE the result roots before restarting; no in-place overwrite. Changing source or parameters requires a new output root. The convenience .cmd (Windows Anaconda Prompt) and .sh (Linux Bash) scripts implement the full commands, one dataset each. Never use `--methods all` for this target grid.

## Two-machine handoff and result merge
Commit this entire code directory (except ignored generated artifacts), and ensure sibling teammate code and verified input files are in the shared commit. Tell your teammate the commit hash (`git rev-parse HEAD`), Python/PyTorch/NumPy versions, assigned dataset and commands. Run separate output roots, not a shared network directory. After completion:

```sh
python check_results.py --dataset cifar10 --zip exports/cifar10_results.zip
python check_results.py --dataset fashion_mnist --zip exports/fashion_mnist_results.zip
```

Each host only executes its own dataset command. The verifier requires all 360 formal runs with matching source/input hashes and log lengths, validates exposure counts and rejects duplicates. `--focus` exports/checks only the 36 focus runs if needed. The zip contains raw JSONL logs, config and summary files, optional plots, and a manifest. No model checkpoints or images. Transfer result archives using group storage / GitHub Releases, not Git history. On the collecting host, save the other host's zip in `exports/`, extract to a **fresh** staging folder:

```sh
python -m zipfile -e exports/fashion_mnist_results.zip received_fashion
python check_results.py --dataset both --roots runs_extended_cifar10 received_fashion/runs_extended_fashion_mnist
python compare_baselines.py --roots runs_extended_cifar10 received_fashion/runs_extended_fashion_mnist --out baseline_comparison_extended
```

Expected 720 valid runs, 240 groups with three seeds and no warnings. If focus completed on both hosts before splitting full runs, collect only the final dataset export, not duplicate focus exports. Never mix old aligned or small-CNN outputs into this directory. Archive is immutable (`--zip` refuses an existing filename). The check is a structural/protocol validation, not a cryptographic proof of all runtime computations. Compare summaries against teammate's existing four methods after checking fixed input hashes and report protocol. Do not compare wall time across hardware.

## Method provenance and explicit adaptations
- Existing RBCS-F fairness-only, size-prop, equal-weight Fed-CBS, and rpow-d(d=10) logic retained. Random/coverage greedy not rerun by target. Existing four methods are rerun in new version for consistent hashes; old completed logs are retained.
- FedEMD: Huang et al., PAKDD 2023, https://doi.org/10.1007/978-3-031-33377-4_21, Algorithm 1 and Eqs. 5–8. Uses upfront full label histograms; accumulates raw selected-client histogram counts. Probability distributions are normalized to unit mass; labels are categorical, with unit transport cost between distinct labels, so W1=0.5*L1 (total variation). Multiply by C (mean-class probability normalization; equivalent to scaling to a common mean client mass and dividing by mean class count on balanced global splits). Use beta=.009 (within paper's reported FMNIST range), fixed on both datasets, no test tuning; t=completed communication rounds, first scores are global distances. Published equations leave implementation choices about unequal mass, ground metric, initialization and time scale; these are explicit project adaptations, not author-code equivalence. Stable Gumbel top-k implements softmax weighted sampling without replacement among online clients. With globally balanced data, equally skewed clients may have equal global distance, so rarity of holders does not itself guarantee a higher score. No rolling window; no actual SGD exposure used in its history.
- FedBudget: Song et al., Applied Sciences 2026, https://doi.org/10.3390/app16157728, Sections 3.3–3.6. Utility = .7 positive loss improvement + .3 positive accuracy improvement; EMA .6 old + .4 reward. U=1+lambda_u*min(u/(median positive u+eps),2); S=1/(1+lambda_s*population std of recent rewards); F=1+lambda_f*min(age/5,1); priority=U*S*F/((1+eps)*sqrt(1+selections)). Every client cost=1, budget=K; one unseen online slot then rank known, fill remaining unseen if needed. lambda_u=1, lambda_s=1, lambda_f=.5, window=5, eps=1e-8 are explicit project defaults, not verified author defaults. Use 50 deterministic class-matched held-out validation examples for each client, sampled with replacement from the shared non-training validation pool (probe RNG [seed,303,cid]); same probe before/after, probes may overlap across clients, no test data or changes to SGD partition. Accuracy replaces task-specific metric. This simulates local validation feedback, not a claim of real decentralized validation ownership. Extra forward-only evaluation does not increase SGD steps; logged feedback updates only selected clients. Preserve equal-weight FedAvg rather than paper's sample-weighted aggregation. Cost equalization means this is a fixed-K scheduling comparison, not evaluation of paper's heterogeneous communication-efficiency claim. Neither FedBudget nor rpow-d can run selection-only without training feedback.
