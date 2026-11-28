"""Single-run orchestration and restartable sequential grids."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time

import numpy as np

from .data import ROOT, load_availability, load_images, load_split, validate_inputs, verify_partition
from .metrics import coverage_metrics, model_metrics
from .selectors import make_selector


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def source_hash():
    digest = hashlib.sha256()
    for name in ("selectors.py", "training.py", "data.py", "runner.py", "metrics.py"):
        digest.update(name.encode())
        digest.update((ROOT / "flsim" / name).read_bytes())
    return digest.hexdigest()


def make_config(dataset, split, availability, k, method, window=10, rounds=500,
                local_steps=10, batch_size=50, lr=.01, mode="train", eval_batch_size=500, backend="cuda_graph"):
    if dataset not in ("cifar10", "fashion_mnist"):
        raise ValueError("Unknown dataset")
    if not 1 <= rounds <= 500 or k < 1 or local_steps < 1 or batch_size < 1 or window < 1:
        raise ValueError("Invalid rounds, K, local steps, batch size, or window")
    if eval_batch_size < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid learning rate or evaluation batch size")
    return dict(dataset=dataset, split=split, availability=availability, k=k, method=method,
                window=window if method == "ours" else 1, rounds=rounds,
                sim_seed=int(split.rsplit("_seed", 1)[1]), local_steps=local_steps,
                batch_size=batch_size, lr=lr, mode=mode, eval_batch_size=eval_batch_size,
                eval_every=5, optimizer="SGD", momentum=0, weight_decay=0,
                aggregation="equal_client_weight", preprocessing="float32_div255",
                augmentation=False, model="cnn_32_64_128_fc128", device="cuda:0" if mode == "train" else None,
                deterministic=True, backend=backend)


def run_folder(results_root, config):
    variant = config["method"]
    if variant == "ours":
        variant += "_W%d" % config["window"]
    if config["mode"] == "selection":
        variant += "_selection"
    return (Path(results_root) / "runs" / config["dataset"] / config["split"] /
            config["availability"] / ("K%d" % config["k"]) / variant)


def runtime_info(mode):
    info = {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()}
    if mode == "train":
        from .training import setup_cuda
        import torch
        setup_cuda(0)
        info.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0),
                    driver=subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                        text=True).strip())
    return info


def is_complete(folder, config=None):
    try:
        saved = json.loads((folder / "config.json").read_text())
        marker = json.loads((folder / "complete.json").read_text())
        if config is not None and saved["parameters"] != config:
            return False
        rows = read_jsonl(folder / "rounds.jsonl")
        evaluations = read_jsonl(folder / "eval.jsonl")
        expected = saved["parameters"]
        if len(rows) != expected["rounds"] or [row["t"] for row in rows] != list(range(len(rows))):
            return False
        if expected["mode"] == "train":
            if [row["r"] for row in evaluations] != list(range(5, expected["rounds"] + 1, 5)):
                return False
            if not (folder / "model.pt").is_file():
                return False
        return marker["rounds"] == len(rows)
    except (OSError, ValueError, KeyError, TypeError):
        return False


class ExperimentRunner:
    def __init__(self, results_root, data_root):
        self.results_root, self.data_root = Path(results_root), Path(data_root)
        self.trainer = None
        self.dataset = None
        self.images = None
        self.references = {}
        self.runtime = {}

    def run(self, config, skip_completed=False, restart_incomplete=False):
        folder = run_folder(self.results_root, config)
        complete = is_complete(folder)
        digest = source_hash()
        if config["dataset"] not in self.references:
            self.references[config["dataset"]] = validate_inputs(config["dataset"])
        if complete:
            saved = json.loads((folder / "config.json").read_text())
            if skip_completed and saved["parameters"] == config and saved["source_sha256"] == digest:
                print("SKIP", folder.relative_to(self.results_root), flush=True)
                return "skipped"
            raise FileExistsError("Completed run exists; use matching --skip-completed or a new results root: " + str(folder))
        if folder.exists():
            if not restart_incomplete:
                raise FileExistsError("Incomplete or different run exists; use --restart-incomplete: " + str(folder))
            destination = self.results_root / "failed" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + folder.name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(folder), str(destination))
        if config["mode"] not in self.runtime:
            self.runtime[config["mode"]] = runtime_info(config["mode"])
        clients, arrays = load_split(config["dataset"], config["split"])
        avail = load_availability(config["dataset"], config["split"], config["availability"])[:config["rounds"]]
        if config["mode"] == "train":
            from .training import Trainer
            if self.dataset != config["dataset"]:
                self.trainer = None
                self.images = load_images(config["dataset"], self.data_root)
                self.trainer = Trainer(*self.images, config)
                self.dataset = config["dataset"]
            else:
                self.trainer.reset(config)
            verify_partition(clients, arrays, self.images[1])
        counts = arrays["counts"]
        kwargs = {"oracle_counts": counts} if config["method"] == "class_balance_oracle" else {}
        selector = make_selector(config["method"], *counts.shape, config["sim_seed"],
                                 config["k"], config["window"], **kwargs)
        metadata = {"parameters": config, "runtime": self.runtime[config["mode"]],
                    "source_sha256": digest, "reference_sha256": self.references[config["dataset"]],
                    "data_root": str(self.data_root.resolve()), "started_utc": datetime.now(timezone.utc).isoformat()}
        if config["mode"] == "train":
            metadata["initial_state_sha256"] = self.trainer.initial_state_hash
        folder.mkdir(parents=True)
        write_json(folder / "config.json", metadata)
        started = time.monotonic()
        rows, evaluations = [], []
        seen = np.zeros(len(clients), dtype=bool)
        try:
            with (folder / "rounds.jsonl").open("w", buffering=1) as rounds_log, (folder / "eval.jsonl").open("w", buffering=1) as eval_log:
                for t in range(config["rounds"]):
                    candidates = np.flatnonzero(avail[t])
                    selected = selector.select(t, candidates, config["k"])
                    if len(selected) != min(len(candidates), config["k"]) or len(np.unique(selected)) != len(selected) or not np.isin(selected, candidates).all():
                        raise ValueError("Selector violated participation budget or availability")
                    if config["mode"] == "train":
                        self.trainer.train_round(t, selected, clients)
                    selector.observe(t, selected, counts[selected])
                    seen[selected] = True
                    row = {"t": t, "n_available": len(candidates), "selected": selected.tolist(),
                           "label_samples": counts[selected].sum(axis=0).tolist(), "n_known": int(seen.sum())}
                    rows.append(row)
                    rounds_log.write(json.dumps(row, allow_nan=False) + "\n")
                    if config["mode"] == "train" and (t + 1) % 5 == 0:
                        evaluation = {"r": t + 1, **self.trainer.evaluate()}
                        evaluations.append(evaluation)
                        eval_log.write(json.dumps(evaluation, allow_nan=False) + "\n")
                    if config["mode"] == "train" and (t + 1) % 100 == 0:
                        print("ROUND", config["dataset"], config["split"], config["availability"],
                              config["k"], config["method"], t + 1,
                              "elapsed=%.1fs" % (time.monotonic() - started), flush=True)
            metrics = {"coverage": coverage_metrics(rows, counts, avail, arrays["rare_classes"]),
                       "model": model_metrics(evaluations, arrays["rare_classes"])}
            write_json(folder / "metrics.json", metrics)
            if config["mode"] == "train":
                self.trainer.save(folder / "model.pt")
            write_json(folder / "complete.json", {"rounds": len(rows), "evaluations": len(evaluations),
                       "elapsed_seconds": time.monotonic() - started,
                       "optimizer_steps": self.trainer.optimizer_steps if config["mode"] == "train" else 0})
            print("DONE", folder.relative_to(self.results_root),
                  "elapsed=%.1fs" % (time.monotonic() - started), metrics["model"], flush=True)
            return "completed"
        except BaseException as error:
            write_json(folder / "failure.json", {"error": repr(error), "last_completed_round": len(rows)})
            raise


def grid_configs(preset, **overrides):
    import itertools
    grid = json.loads((ROOT / "configs" / (preset + ".json")).read_text())
    for dataset, setting, availability, k, method, seed, window in itertools.product(
            grid["datasets"], grid["settings"], grid["availability"], grid["k"],
            grid["methods"], grid["seeds"], grid.get("windows", [10])):
        if availability == "rare_low" and not setting.startswith("rare_"):
            continue
        # Windows are an ours-only factor; do not duplicate other baselines.
        if method != "ours" and window != grid.get("windows", [10])[0]:
            continue
        yield make_config(dataset, setting + "_seed%d" % seed, availability, k, method,
                          window=window, **overrides)
