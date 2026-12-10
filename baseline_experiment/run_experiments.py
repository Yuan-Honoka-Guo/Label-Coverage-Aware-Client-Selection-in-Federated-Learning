"""Cross-platform batch runner (Anaconda Prompt, Linux, macOS)."""

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

from run_baselines import EXTRA_METHODS, METHODS, MODES, SETTINGS, method_params

ROOT = Path(__file__).resolve().parent
CORE = ("rare_h05", "rare_h02", "rare_h20", "rare_c1_h05", "rare_c1_h10")
NEW = ("size_prop", "fed_cbs", "rpow_d")
OLD = ("random", "rbcs_f", "coverage_greedy")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset", choices=["cifar10", "fashion_mnist", "both"], default="both"
    )
    p.add_argument("--stage", choices=["e0", "pilot", "e1", "periodic"], required=True)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=[*METHODS, *EXTRA_METHODS, "new", "old", "all"],
        default=["new"],
    )
    p.add_argument("--budgets", nargs="+", type=int, choices=[3, 4, 5])
    p.add_argument("--seeds", nargs="+", type=int, choices=[0, 1, 2])
    p.add_argument("--splits", nargs="+", choices=SETTINGS)
    p.add_argument("--avails", nargs="+", choices=MODES)
    p.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    p.add_argument("--rounds", type=int, default=500)
    p.add_argument("--local-steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-set", choices=["test", "val"], default="test")
    p.add_argument("--rpow-d", type=int, default=10)
    p.add_argument("--cbs-lambda", type=float, default=10.0)
    p.add_argument("--cbs-floor", type=float, default=1e-20)
    p.add_argument("--target", type=float)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    selection = a.stage == "e0"
    datasets = ["cifar10", "fashion_mnist"] if a.dataset == "both" else [a.dataset]
    ms = list(
        dict.fromkeys(
            m
            for x in a.methods
            for m in (
                NEW
                if x == "new"
                else OLD
                if x == "old"
                else tuple(METHODS)
                if x == "all"
                else [x]
            )
        )
    )
    if selection and "rpow_d" in ms:
        print("Skipping rpow_d in E0: real local loss required.")
        ms.remove("rpow_d")
    if not ms:
        p.error("no runnable methods")
    splits = a.splits or (
        SETTINGS
        if selection
        else ("rare_h05", "rare_c1_h05")
        if a.stage == "pilot"
        else ("rare_h05",)
        if a.stage == "periodic"
        else CORE
    )
    budgets = a.budgets or (
        [3, 4, 5] if selection else [3, 5] if a.stage == "e1" else [3]
    )
    seeds = a.seeds or ([0] if a.stage == "pilot" else [0, 1, 2])
    modes = a.avails or (
        MODES
        if selection
        else ["periodic"]
        if a.stage == "periodic"
        else ["always"]
        if a.stage == "pilot"
        else ["always", "rare_low"]
    )
    root = (
        a.output_root
        or ROOT
        / (
            "runs_selection"
            if selection
            else "runs"
            if a.rounds == 500
            else "runs_smoke"
        )
    ).resolve()
    jobs = [
        x
        for x in itertools.product(datasets, seeds, splits, budgets, modes, ms)
        if not (x[4] == "rare_low" and x[2] in ("iid", "dir_a0.1"))
    ]
    print(f"{len(jobs)} jobs | output: {root}", flush=True)
    if a.dry_run:
        for job in jobs:
            print(*job)
        return
    for j, (dataset, seed, split, K, avail, method) in enumerate(jobs, 1):
        base = root if dataset == "cifar10" else root / dataset
        if not selection and a.eval_set == "val":
            base = base / "validation"
        dest = base / f"{split}_seed{seed}" / avail / f"K{K}" / method
        expected = dict(
            dataset=dataset,
            split=f"{split}_seed{seed}",
            K=K,
            avail=avail,
            method=method,
            sim_seed=seed,
            rounds=a.rounds,
            selection_only=selection,
            local_steps=a.local_steps,
            batch_size=a.batch_size,
            lr=a.lr,
            eval_every=a.eval_every,
            eval_set=a.eval_set,
        )
        a.K = K
        expected["method_params"] = method_params(method, a, 100)
        if dest.exists():
            if not all(
                (dest / x).is_file()
                for x in ("summary.json", "config.json", "rounds.jsonl", "eval.jsonl")
            ):
                raise RuntimeError(f"Incomplete directory; archive manually: {dest}")
            json.loads((dest / "summary.json").read_text(encoding="utf-8"))
            cfg = json.loads((dest / "config.json").read_text(encoding="utf-8"))
            diff = {k: (cfg.get(k), v) for k, v in expected.items() if cfg.get(k) != v}
            if diff:
                raise RuntimeError(
                    f"Existing config mismatch at {dest}: {diff}. Use a new output root."
                )
            with (dest / "rounds.jsonl").open(encoding="utf-8") as f:
                rows = [json.loads(l) for l in f]
            with (dest / "eval.jsonl").open(encoding="utf-8") as f:
                ev = [json.loads(l) for l in f]
            if [r["t"] for r in rows] != list(range(a.rounds)) or [
                r["r"] for r in ev
            ] != (
                []
                if selection
                else list(range(a.eval_every, a.rounds + 1, a.eval_every))
            ):
                raise RuntimeError(f"Incomplete logs: {dest}")
            print(f"[{j}/{len(jobs)}] skip completed {dest}", flush=True)
            continue
        cmd = [
            sys.executable,
            str(ROOT / "run_baselines.py"),
            "--dataset",
            dataset,
            "--split",
            split,
            "--seed",
            str(seed),
            "--K",
            str(K),
            "--avail",
            avail,
            "--method",
            method,
            "--output-root",
            str(root),
            "--rounds",
            str(a.rounds),
            "--local-steps",
            str(a.local_steps),
            "--batch-size",
            str(a.batch_size),
            "--lr",
            str(a.lr),
            "--eval-every",
            str(a.eval_every),
            "--eval-set",
            a.eval_set,
            "--rpow-d",
            str(a.rpow_d),
            "--cbs-lambda",
            str(a.cbs_lambda),
            "--cbs-floor",
            str(a.cbs_floor),
        ]
        if selection:
            cmd += ["--selection-only"]
        else:
            cmd += ["--device", a.device]
        if a.target is not None:
            cmd += ["--target", str(a.target)]
        print(f"[{j}/{len(jobs)}] run {dest}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    print("All jobs completed or skipped.")


if __name__ == "__main__":
    main()
