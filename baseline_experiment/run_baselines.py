"""Standalone runner for the six baselines. Run from the team's repository root."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from methods import METHODS, make_selector

EXPERIMENT_ROOT = Path(__file__).resolve().parent
ROOT = EXPERIMENT_ROOT.parent
import sys
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
SETTINGS = (
    "rare_h20",
    "rare_h10",
    "rare_h05",
    "rare_h02",
    "rare_c1_h10",
    "rare_c1_h05",
    "rare_c1_h02",
    "iid",
    "dir_a0.1",
)
MODES = ("always", "random30", "periodic", "rare_low")
EXTRA_METHODS = ("fed_cbs_sample",)


def selector_kwargs(method, counts, args):
    if method in ("size_prop", "rpow_d"):
        kw = {"client_sizes": counts.sum(1)}
        if method == "rpow_d":
            kw["d"] = getattr(args, "rpow_d", 10)
        return kw
    if method in ("fed_cbs", "fed_cbs_sample"):
        return {
            "histograms": counts,
            "weighting": "sample" if method.endswith("_sample") else "equal",
            "exploration": getattr(args, "cbs_lambda", 10.0),
            "floor": getattr(args, "cbs_floor", 1e-20),
        }
    return {}


def method_params(method, args, n):
    if method == "rbcs_f":
        return {"beta": args.K / n, "variant": "fairness_only"}
    if method == "coverage_greedy":
        return {
            "warmup_rounds": math.ceil(n / args.K),
            "unknown_gain": 0.5,
            "random_tie_break": True,
        }
    if method in ("size_prop", "rpow_d"):
        out = {"sampling": "size_weighted_without_replacement"}
        if method == "rpow_d":
            out.update(
                d=getattr(args, "rpow_d", 10),
                initial_loss="infinity",
                tie_break="uniform_clients",
            )
        return out
    if method in ("fed_cbs", "fed_cbs_sample"):
        return {
            "weighting": "sample" if method.endswith("_sample") else "equal",
            "beta_schedule": "m",
            "lambda": getattr(args, "cbs_lambda", 10.0),
            "floor": getattr(args, "cbs_floor", 1e-20),
            "information": "oracle_histograms",
            "sampler": "sequential_random",
        }
    return {}


def sustained_target(evals, target):
    # Earliest endpoint of a 10-evaluation mean that remains >= target until final eval.
    if target is None or len(evals) < 10:
        return None
    a = np.array([min(v["per_class_acc"]) for v in evals])
    smooth = np.convolve(a, np.ones(10) / 10, mode="valid")
    good = np.logical_and.accumulate((smooth >= target)[::-1])[::-1]
    return int(evals[int(np.flatnonzero(good)[0]) + 9]["r"]) if good.any() else None


def exposure_summary(actual, expected):
    def shares(x):
        total = float(x.sum())
        return (x / total).tolist() if total else None

    return {
        "sgd_label_counts": actual.tolist() if actual is not None else None,
        "sgd_label_share": shares(actual) if actual is not None else None,
        "expected_sgd_label_counts": expected.tolist(),
        "expected_sgd_label_share": shares(expected),
    }


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def line(file, obj):
    file.write(json.dumps(obj, allow_nan=False) + "\n")
    file.flush()


def gaps(p):
    # Include leading and trailing gaps; if always present, return zero.
    edges = np.flatnonzero(np.diff(np.r_[False, ~p, False].astype(int)))
    return edges[1::2] - edges[::2]


def mean_or_none(xs):
    return float(np.mean(xs)) if len(xs) else None


def coverage_summary(present, reachable, picks, rare, rare_of):
    T, C = present.shape
    rates, ceilings = present.mean(0), reachable.mean(0)
    total = picks.sum()
    gs = [gaps(present[:, c]) for c in range(C)]
    return dict(
        presence_rate=rates.tolist(),
        ceiling=ceilings.tolist(),
        norm_presence=[float(p / c) if c else None for p, c in zip(rates, ceilings)],
        max_gap=[int(g.max()) if g.size else 0 for g in gs],
        p95_gap=[float(np.percentile(g, 95)) if g.size else 0.0 for g in gs],
        labels_per_round=float(present.sum(1).mean()),
        discovery_round={
            str(c): int(np.flatnonzero(present[:, c])[0]) if present[:, c].any() else T
            for c in rare
        },
        max_client_share=float(picks.max() / total) if total else None,
        rare_holder_share=float(picks[rare_of >= 0].sum() / total) if total else None,
        client_selection_counts=picks.tolist(),
        rare_presence_rate=mean_or_none(rates[rare]),
        rare_max_gap=mean_or_none(
            [int(gs[c].max()) if gs[c].size else 0 for c in rare]
        ),
    )


def model_summary(evals, present, rare, mode, target):
    if not evals:
        return {}
    last = evals[-10:]
    acc = np.array([v["per_class_acc"] for v in last])
    out = dict(
        final_mean_acc=float(acc.mean()),
        final_worst_acc=float(acc.min(1).mean()),
        final_rare_acc=float(acc[:, rare].mean()) if rare.size else None,
        final_per_class_acc=acc.mean(0).tolist(),
        final_eval_count=len(last),
        rounds_to_target=next(
            (v["r"] for v in evals if min(v["per_class_acc"]) >= target), None
        )
        if target is not None
        else None,
    )
    out["rounds_to_target_first"] = out.pop("rounds_to_target")
    out["rounds_to_target"] = sustained_target(evals, target)
    staleness = np.zeros_like(present, dtype=int)
    age = np.zeros(present.shape[1], dtype=int)
    for t, p in enumerate(present):
        age = np.where(p, 0, age + 1)
        staleness[t] = age
    bins = [[] for _ in range(6)]
    for v in evals:
        if v["r"] >= 100:
            for age, a in zip(staleness[v["r"] - 1], v["per_class_acc"]):
                bins[np.searchsorted([0, 2, 5, 10, 20], age, side="left")].append(a)
    out["staleness_bins"] = [
        dict(label=l, count=len(b), mean_acc=mean_or_none(b))
        for l, b in zip(["0", "1-2", "3-5", "6-10", "11-20", ">20"], bins)
    ]
    if mode == "periodic" and rare.size:
        by_r = {
            v["r"]: float(np.mean(np.array(v["per_class_acc"])[rare])) for v in evals
        }
        pairs = [
            by_r[r] - by_r[r + 10]
            for r in sorted(by_r)
            if r >= 100 and r % 20 == 10 and r + 10 in by_r
        ]
        out["periodic_forgetting"] = mean_or_none(pairs)
        out["periodic_pair_count"] = len(pairs)
    return out


def plot_mechanisms(out, summary, evals, rare, mode):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = summary["staleness_bins"]
    if any(b["count"] for b in bins):
        fig, ax = plt.subplots()
        ax.bar(
            [b["label"] for b in bins],
            [b["mean_acc"] if b["count"] else np.nan for b in bins],
        )
        ax.set(
            xlabel="Consecutive absent rounds",
            ylabel="Mean class accuracy",
            ylim=(0, 1),
        )
        fig.tight_layout()
        fig.savefig(out / "accuracy_vs_staleness.png", dpi=150)
        plt.close(fig)
    if mode == "periodic" and rare.size:
        fig, ax = plt.subplots()
        ax.plot(
            [v["r"] for v in evals],
            [np.mean(np.array(v["per_class_acc"])[rare]) for v in evals],
        )
        ax.set(xlabel="Completed rounds", ylabel="Rare-class accuracy", ylim=(0, 1))
        fig.tight_layout()
        fig.savefig(out / "periodic_rare_accuracy.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["cifar10", "fashion_mnist"], default="cifar10")
    p.add_argument("--split", choices=SETTINGS, default="rare_h05")
    p.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--avail", choices=MODES, default="always")
    p.add_argument("--K", type=int, choices=[3, 4, 5], default=3)
    p.add_argument(
        "--method", choices=list(METHODS) + list(EXTRA_METHODS) + ["all"], default="all"
    )
    p.add_argument("--rounds", type=int, default=500)
    p.add_argument(
        "--selection-only",
        action="store_true",
        help="No GPU or raw images; coverage metrics only",
    )
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--local-steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-set", choices=["test", "val"], default="test")
    p.add_argument(
        "--target",
        type=float,
        default=None,
        help="Optional fixed worst accuracy target in [0,1]",
    )
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument(
        "--rpow-d", type=int, default=10, help="Power-of-Choice candidate pool size"
    )
    p.add_argument("--cbs-lambda", type=float, default=10.0)
    p.add_argument("--cbs-floor", type=float, default=1e-20)
    args = p.parse_args()
    if args.selection_only and args.method == "rpow_d":
        p.error("rpow_d requires real training loss; no selection-only")
    if not args.K <= args.rpow_d <= 100:
        p.error("rpow-d must be between K and 100")
    if (
        not math.isfinite(args.cbs_lambda)
        or args.cbs_lambda < 0
        or not 0 < args.cbs_floor <= 1
    ):
        p.error("invalid Fed-CBS parameters")
    if (
        not 1 <= args.rounds <= 500
        or min(args.local_steps, args.batch_size, args.eval_every) <= 0
        or not math.isfinite(args.lr)
        or args.lr <= 0
        or (args.target is not None and not 0 <= args.target <= 1)
    ):
        p.error("invalid rounds or training hyperparameters")
    if args.avail == "rare_low" and args.split in ("iid", "dir_a0.1"):
        p.error("rare_low is undefined for iid/Dirichlet")
    # Existing team loaders, not regenerated traces or partitions.
    from make_splits import load_availability, load_split

    split_name = f"{args.split}_seed{args.seed}"
    base = ROOT if args.dataset == "cifar10" else ROOT / "fashion_mnist"
    path = base / "splits" / f"{split_name}.npz"
    clients, z = load_split(str(path))
    with z:
        counts = z["counts"]
        rare = z["rare_classes"]
        rare_of = z["rare_of_client"]
        val = z["val_indices"]
    avail = load_availability(str(path), args.avail)[: args.rounds]
    if (
        counts.shape != (100, 10)
        or avail.shape != (args.rounds, 100)
        or avail.dtype != np.bool_
    ):
        raise ValueError("Unexpected team split or trace shape")
    root = args.output_root or EXPERIMENT_ROOT / (
        "runs_selection" if args.selection_only else "runs"
    )
    if args.dataset != "cifar10":
        root = root / args.dataset
    if args.eval_set == "val" and not args.selection_only:
        root = root / "validation"
    methods = list(METHODS) if args.method == "all" else [args.method]
    if args.selection_only:
        methods = [m for m in methods if m != "rpow_d"]
    for method in methods:
        dest = root / split_name / args.avail / f"K{args.K}" / method
        if dest.exists():
            raise FileExistsError(
                f"Output exists: {dest}. Use a new --output-root to avoid overwriting."
            )
    data = None
    if not args.selection_only:
        from baseline_training import load_images

        data = load_images(args.dataset, ROOT, clients, counts, val, args.eval_set)
    for method in methods:
        run(args, method, split_name, root, clients, counts, rare, rare_of, avail, data)


def run(args, method, split_name, root, clients, counts, rare, rare_of, avail, data):
    n, c = counts.shape
    if args.selection_only and method == "rpow_d":
        raise ValueError("rpow_d requires training")
    selector = make_selector(
        "fed_cbs" if method == "fed_cbs_sample" else method,
        n,
        c,
        args.seed,
        **selector_kwargs(method, counts, args),
    )
    trainer = None
    if not args.selection_only:
        from baseline_training import Trainer

        trainer = Trainer(data, clients, args)
    out = root / split_name / args.avail / f"K{args.K}" / method
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(
        dataset=args.dataset,
        split=split_name,
        K=args.K,
        avail=args.avail,
        method=method,
        sim_seed=args.seed,
        rounds=args.rounds,
        selection_only=args.selection_only,
        local_steps=args.local_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_every=args.eval_every,
        eval_set=args.eval_set,
        target=args.target,
        device=str(trainer.device) if trainer else None,
        model="CNN 3 conv / 2 linear" if trainer else None,
        optimizer="SGD no momentum",
        aggregation="equal client weight",
        method_params=method_params(method, args, n),
        log_schema=2,
        numpy_version=np.__version__,
        batch_sampling="RandomState([seed,t,cid,77]); shuffled cycles v1",
    )
    dump(out / "config.json", cfg)
    present = np.zeros((args.rounds, c), dtype=bool)
    seen = np.zeros(n, dtype=bool)
    picks = np.zeros(n, dtype=int)
    evals = []
    start = time.monotonic()
    actual_total = np.zeros(c, dtype=np.int64) if trainer else None
    expected_total = np.zeros(c, dtype=float)
    with (
        (out / "rounds.jsonl").open("w", encoding="utf-8") as rf,
        (out / "eval.jsonl").open("w", encoding="utf-8") as ef,
    ):
        for t in range(args.rounds):
            cand = np.flatnonzero(avail[t])
            selected = selector.select(t, cand, args.K)
            if (
                len(selected) != min(args.K, len(cand))
                or len(np.unique(selected)) != len(selected)
                or not np.isin(selected, cand).all()
            ):
                raise RuntimeError("Selector contract violation")
            actual, losses = trainer.round(t, selected) if trainer else (None, None)
            if method == "rpow_d":
                selector.observe_losses(
                    selected, [losses[int(cid)] for cid in selected]
                )
            expected = (
                (counts[selected] / counts[selected].sum(1, keepdims=True)).sum(0)
                * args.local_steps
                * args.batch_size
            )
            expected_total += expected
            if trainer:
                if actual.sum() != len(selected) * args.local_steps * args.batch_size:
                    raise RuntimeError("SGD exposure mismatch")
                actual_total += actual
            # Ordinary selectors only observe selected histograms; Fed-CBS explicitly receives oracle histograms.
            hists = counts[selected].copy()
            selector.observe(t, selected, hists)
            samples = hists.sum(0)
            present[t] = samples > 0
            seen[selected] = True
            picks[selected] += 1
            line(
                rf,
                dict(
                    t=t,
                    n_available=len(cand),
                    selected=selected.tolist(),
                    label_samples=samples.tolist(),
                    n_known=int(seen.sum()),
                    sgd_label_counts=actual.tolist() if trainer else None,
                    expected_sgd_label_counts=expected.tolist(),
                    local_mean_losses=[losses[int(cid)] for cid in selected]
                    if trainer
                    else None,
                ),
            )
            if trainer and (t + 1) % args.eval_every == 0:
                acc = trainer.evaluate()
                v = dict(
                    r=t + 1, per_class_acc=acc.tolist(), mean_acc=float(acc.mean())
                )
                evals.append(v)
                line(ef, v)
            if (t + 1) % 50 == 0 or t + 1 == args.rounds:
                print(
                    f"{method}: {t + 1}/{args.rounds} rounds, {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    reachable = avail.astype(int) @ (counts > 0).astype(int) > 0
    summary = coverage_summary(present, reachable, picks, rare, rare_of)
    summary.update(model_summary(evals, present, rare, args.avail, args.target))
    summary["wall_seconds"] = time.monotonic() - start
    summary.update(exposure_summary(actual_total, expected_total))
    if evals:
        plot_mechanisms(out, summary, evals, rare, args.avail)
    temp = out / "summary.tmp"
    dump(temp, summary)
    temp.replace(out / "summary.json")
    print(
        f"Completed: {out} | rare_presence={summary['rare_presence_rate']} | final_mean_acc={summary.get('final_mean_acc')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
