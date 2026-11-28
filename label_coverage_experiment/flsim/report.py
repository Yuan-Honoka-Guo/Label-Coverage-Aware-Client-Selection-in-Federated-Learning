"""Small, reproducible summaries rebuilt from raw JSONL logs."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import load_availability, load_split, validate_inputs
from .metrics import coverage_metrics, mechanism_metrics, model_metrics
from .runner import read_jsonl, write_json


def _mean_std(values):
    values = [value for value in values if value is not None]
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else None


def _csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def _read_completed_logs(folder):
    """Validate report inputs independently of the saved model weights."""
    try:
        config = json.loads((folder / "config.json").read_text())["parameters"]
        marker = json.loads((folder / "complete.json").read_text())
        rounds = read_jsonl(folder / "rounds.jsonl")
        evaluations = read_jsonl(folder / "eval.jsonl")
        if marker["rounds"] != config["rounds"]:
            return None
        if [row["t"] for row in rounds] != list(range(config["rounds"])):
            return None
        expected_evaluations = []
        if config["mode"] == "train":
            every = config.get("eval_every", 5)
            expected_evaluations = list(range(every, config["rounds"] + 1, every))
        if [row["r"] for row in evaluations] != expected_evaluations:
            return None
        return config, rounds, evaluations
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _mechanism_plot(folder, destination, rows, evaluations, rare, periodic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = mechanism_metrics(rows, evaluations, rare, periodic)
    if not sum(metrics["bin_count"]):
        return
    destination.mkdir(parents=True, exist_ok=True)
    name = "_".join(folder.parts[-5:])
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(metrics["staleness_bins"], [np.nan if v is None else v for v in metrics["bin_acc"]], "o-")
    ax.set(xlabel="Consecutive absent rounds", ylabel="Class accuracy", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(destination / (name + "_staleness.png"), dpi=150)
    plt.close(fig)
    if periodic and len(rare):
        eligible = [row for row in evaluations if row["r"] >= 100]
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot([row["r"] for row in eligible],
                [np.asarray(row["per_class_acc"])[rare].mean() for row in eligible])
        ax.set(xlabel="Completed rounds", ylabel="Rare accuracy", ylim=(0, 1))
        fig.tight_layout()
        fig.savefig(destination / (name + "_periodic.png"), dpi=150)
        plt.close(fig)
    write_json(destination / (name + ".json"), metrics)


def generate_report(results_root, target=None, mechanism_plots=False):
    root = Path(results_root)
    groups = defaultdict(list)
    completed = 0
    validated = set()
    for path in sorted((root / "runs").rglob("config.json")):
        folder = path.parent
        logs = _read_completed_logs(folder)
        if logs is None:
            continue
        config, rows, evaluations = logs
        if config["dataset"] not in validated:
            validate_inputs(config["dataset"])
            validated.add(config["dataset"])
        _, arrays = load_split(config["dataset"], config["split"])
        avail = load_availability(config["dataset"], config["split"], config["availability"])
        rare = arrays["rare_classes"]
        cov = coverage_metrics(rows, arrays["counts"], avail, rare)
        mod = model_metrics(evaluations, rare, target)
        # Scalar rare metrics are reduced within each seed before cross-seed averaging.
        cov["rare_presence"] = float(np.mean(np.asarray(cov["presence_rate"])[rare])) if len(rare) else None
        cov["rare_ceiling"] = float(np.mean(np.asarray(cov["ceiling"])[rare])) if len(rare) else None
        normalized = [cov["norm_presence"][c] for c in rare if cov["norm_presence"][c] is not None]
        cov["rare_norm_presence"] = float(np.mean(normalized)) if normalized else None
        cov["rare_max_gap"] = float(np.mean(np.asarray(cov["max_gap"])[rare])) if len(rare) else None
        cov["rare_discovery_round"] = float(np.mean(list(cov["discovery_round"].values()))) if len(rare) else None
        key = (config["dataset"], config["split"].rsplit("_seed", 1)[0], config["availability"],
               config["k"], config["method"], config["window"], config["rounds"], config["local_steps"],
               config["batch_size"], config["lr"], config["mode"], config.get("backend", "eager"))
        groups[key].append((config["sim_seed"], cov, mod))
        completed += 1
        if mechanism_plots:
            _mechanism_plot(folder, root / "figures", rows, evaluations, rare, config["availability"] == "periodic")
    accuracy, coverage = [], []
    keys = ("dataset", "setting", "availability", "k", "method", "window", "rounds",
            "local_steps", "batch_size", "lr", "mode", "backend")
    for key, entries in sorted(groups.items()):
        seeds = [entry[0] for entry in entries]
        if len(seeds) != len(set(seeds)):
            raise ValueError("Duplicate seed in report group")
        base = dict(zip(keys, key), seeds=sorted(seeds), n_seeds=len(seeds))
        acc = dict(base, target_accuracy=target)
        for name in ("mean_acc", "rare_acc", "worst_acc", "rounds_to_target", "n_final_evals"):
            acc[name + "_mean"], acc[name + "_std"] = _mean_std([item[2][name] for item in entries])
        accuracy.append(acc)
        covrow = dict(base)
        for name in ("labels_per_round", "rare_presence", "rare_ceiling", "rare_norm_presence",
                     "rare_max_gap", "rare_discovery_round", "max_client_share", "rare_holder_share"):
            covrow[name + "_mean"], covrow[name + "_std"] = _mean_std([item[1][name] for item in entries])
        for name in ("presence_rate", "ceiling", "norm_presence", "max_gap", "p95_gap"):
            stats = [_mean_std([item[1][name][c] for item in entries]) for c in range(10)]
            covrow[name + "_mean"] = [value[0] for value in stats]
            covrow[name + "_std"] = [value[1] for value in stats]
        coverage.append(covrow)
    root.mkdir(parents=True, exist_ok=True)
    _csv(root / "accuracy.csv", accuracy)
    _csv(root / "coverage.csv", coverage)
    lines = ["# 实验结果", "", f"已完成 {completed} 次运行，汇总为 {len(groups)} 个配置组。",
             "正式核心网格应有 480 次运行、160 个配置组，每组 3 个 seed。", "",
             "准确率取每次运行最后 10 次评估的平均，表中给出跨 seed 均值 ± 样本标准差（%）。",
             "覆盖指标为跨 seed 均值。稀有类出现率是该类被选到的轮次占比，最长断档先按每个稀有类计算，再对稀有类和 seed 取平均。",
             "不足 500 轮或不足 3 个 seed 的组不能作为完整正式结果。", "",
             "完整结果见 accuracy.csv 和 coverage.csv；逐轮原始记录位于 runs/。", "",
             "以下仅展示预先指定的 rare_h05、K=3，未根据结果挑选配置。", "",
             "| 数据集 | 可用性 | 方法 | seeds | Mean | Rare | Worst | 每轮平均覆盖类别数 | 稀有类出现率 | 稀有类最长断档（轮） |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(row, name):
        mean, std = row[name + "_mean"], row[name + "_std"]
        if mean is None:
            return "—"
        return f"{mean * 100:.2f} ± {std * 100:.2f}" if std is not None else f"{mean * 100:.2f}"
    def fmt_coverage(value, format_spec):
        return "—" if value is None else format(value, format_spec)

    for row, covrow in zip(accuracy, coverage, strict=True):
        if row["setting"] == "rare_h05" and row["k"] == 3 and row["mode"] == "train":
            method = row["method"] + (f" W={row['window']}" if row["method"] == "ours" else "")
            lines.append(f"| {row['dataset']} | {row['availability']} | {method} | {row['n_seeds']} | "
                         f"{fmt(row, 'mean_acc')} | {fmt(row, 'rare_acc')} | {fmt(row, 'worst_acc')} | "
                         f"{fmt_coverage(covrow['labels_per_round_mean'], '.2f')} | "
                         f"{fmt_coverage(covrow['rare_presence_mean'], '.1%')} | "
                         f"{fmt_coverage(covrow['rare_max_gap_mean'], '.1f')} |")
    lines += ["", "class_balance_oracle 提前知道完整 histogram，其他方法仅在参与后获知，信息条件不相等。",
              "仅选择模拟没有模型准确率；未定义指标在 JSON 中为 null、CSV 中为空。", ""]
    (root / "SUMMARY.md").write_text("\n".join(lines))
    print(f"Report: {completed} runs, {len(groups)} groups -> {root}", flush=True)
    return {"completed_runs": completed, "groups": len(groups)}
