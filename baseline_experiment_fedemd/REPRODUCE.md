# FedEMD calibration and final experiments

## 1. Protect the original experiments

Keep `baseline_experiment_extended/` unchanged, including the six old FedEMD runs per dataset (beta=0.009). Use the same validated conda environment as before. This folder is a sibling, not an overwrite. Trainer, selector, and input loader files are unchanged; only the runner exposes beta. The original 60 focus runs for the other five methods remain valid. All code here is an adapted FedEMD, not a verified exact author implementation.

## 2. Calibration (CPU only)

From this directory:

```cmd
python -m unittest discover -s tests -v
python calibrate_fedemd.py
```

Requires the complete teammate fixed inputs for both datasets (`label_coverage_experiment/inputs/` with reference JSON, NPZ and NPY). No raw images, model training or test accuracy are used. Checksums are validated. 840 simulations = 2 datasets × 5 splits × 2 K × 2 availability × 3 split seeds × 7 betas; each 500 rounds. Candidate betas: 0.0001, 0.0009, 0.0018, 0.0036, 0.008, 0.009, 0.01. Independent selector RNG seeds 1000,1001,1002 avoid selecting beta on the final training selector random streams; fixed split/trace seeds are reused. This is calibration on the experimental design, not a held-out generalization study.

The paper (https://link.springer.com/chapter/10.1007/978-3-031-33377-4_21, section 5.1) suggests preliminary simulations to bring Maverick mean selection probability near 1/N. Our explicit adaptation: for each rare holder, sum its first-draw softmax probability over rounds and divide by the corresponding sum of uniform-over-online-clients probabilities; subtract 1. Compute mean squared relative deviation across reachable rare holders, then equally average across all 120 configurations, take square root. Choose the single beta minimizing this objective, ties choose smaller beta. The availability-adjusted reference avoids penalizing clients for being offline. This is a first-draw probability, not the marginal inclusion probability under sampling K without replacement. Gap, coverage, and expected SGD exposure are diagnostics only, not objectives. The rule is chosen before seeing the full calibration results; no test metrics are consulted. It may prefer a near-random regime, and cannot establish accuracy or exact reproduction of the author's distance normalization.

Outputs: `calibration/beta_trials.csv`, `beta_ranking.csv`, `beta_lock.json`. Review ranking and diagnostics with team; do not hand-edit lock. All three should be retained and shared. The workflow verifies grid, selected beta, source hash, reference hashes and trial CSV checksum. Re-running into an existing calibration directory is refused; archive first if needed.

## 3. Twelve focus runs only

```cmd
python workflow.py focus --dataset both --dry-run
python workflow.py focus --dataset both
```

6 runs per dataset, rare_h05, K=3, always/rare_low, seeds 0,1,2, 500 rounds. Uses locked beta automatically; outputs `runs_fedemd_cifar10/` and `runs_fedemd_fashion_mnist/`, not the old roots. Optional split between machines with `--dataset cifar10` or `--dataset fashion_mnist`. Same beta lock and source commit on both. Official image datasets required as in original Extended workflow.

## 4. Update Summary before full runs

```cmd
python collect_results.py --dataset both --focus
```

Expected 72 validated runs, 24 groups, zero warnings. Exact expected paths include only old five methods and new FedEMD. The original beta=0.009 logs are not scanned. Old and new source digests remain separate; common trainer/loader/selectors checked. To also regenerate the 10-method focus summary, pass the original teammate 16-row summary path (NOT the old merged summary):

```cmd
python collect_results.py --dataset both --focus --team-summary "PATH_TO_TEAM_SUMMARY.md"
```

Outputs in `baseline_comparison_calibrated_focus/`. The merged Markdown includes only the updated table, not old interpretation. Review results before scaling. No accuracy-based beta re-tuning; if protocol changes, record a new calibration and preserve results separately.

## 5. Full grid only after focus review

```cmd
python workflow.py full --dataset both --dry-run
python workflow.py full --dataset both
```

Or separate hosts: `python workflow.py full --dataset cifar10` and `python workflow.py full --dataset fashion_mnist`. Each dataset first requires 36 valid focus runs locally (30 old five + 6 new FedEMD). Uses original runner for the five methods (300 jobs) and calibrated runner for FedEMD (60 jobs); complete runs skipped. 360 per dataset, 324 additional per dataset once the focus runs are ready. Full total 720 baseline runs plus teammate 480. No alteration to previous old-beta result directories.

## 6. Share and validate

Commit this folder's source and explicitly force-add the three calibration files (ignored by default); do not commit raw logs. On each computer use the same commit and both input reference files, even if only training one dataset. If teammate already has previous focus logs, don't overwrite. To send 36 validated focus runs or 360 full runs for one dataset (both source versions):

```cmd
python collect_results.py --dataset fashion_mnist --focus --zip exports/fashion_focus.zip
python collect_results.py --dataset fashion_mnist --zip exports/fashion_full.zip
```

Archive paths start with `baseline_experiment_extended/` or `baseline_experiment_fedemd/`. Extract at repository root in a clean working copy or staging directory; inspect before copying, never blindly overwrite existing results. Then run `python collect_results.py --dataset both` in this folder with both datasets' raw results at their expected paths. Expected 720 validated runs, 240 groups. Full team summary beyond focus also needs teammate full CSVs. CSV aggregates record both source hashes and exact beta. Validation checks configuration, expected path and rounds, selection size and exposure totals; it is not a cryptographic proof of training correctness. No GPU training or real full calibration has been run in the delivery environment.
