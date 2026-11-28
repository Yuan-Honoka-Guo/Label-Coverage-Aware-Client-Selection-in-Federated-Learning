"""Metrics from logged participation; training is not needed here."""
import numpy as np


def absence_segments(present):
    """Positive-length absent runs, including leading/trailing runs."""
    padded = np.r_[False, ~np.asarray(present, dtype=bool), False].astype(int)
    edges = np.diff(padded)
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


def staleness_history(present):
    result = np.zeros_like(present, dtype=np.int64)
    previous = np.zeros(present.shape[1], dtype=np.int64)
    for t, row in enumerate(present):
        previous = np.where(row, 0, previous + 1)
        result[t] = previous
    return result


def coverage_metrics(rounds, counts, avail, rare_classes):
    total = len(rounds)
    if total == 0:
        raise ValueError("No rounds")
    if [row["t"] for row in rounds] != list(range(total)):
        raise ValueError("Rounds must be contiguous from zero")
    for t, row in enumerate(rounds):
        selected = np.asarray(row["selected"], dtype=int)
        if len(np.unique(selected)) != len(selected) or np.any((selected < 0) | (selected >= len(counts))):
            raise ValueError("Invalid logged selection")
        if not avail[t, selected].all():
            raise ValueError("Logged selection includes offline client")
        if not np.array_equal(counts[selected].sum(axis=0), row["label_samples"]):
            raise ValueError("Logged histogram does not match selected clients")
    present = np.asarray([row["label_samples"] for row in rounds]) > 0
    reachable = avail[:total].astype(np.int64) @ (counts > 0).astype(np.int64) > 0
    rate, ceiling = present.mean(axis=0), reachable.mean(axis=0)
    normalized = [float(p / c) if c else None for p, c in zip(rate, ceiling)]
    segments = [absence_segments(present[:, c]) for c in range(counts.shape[1])]
    selections = np.asarray([client for row in rounds for client in row["selected"]], dtype=int)
    frequencies = np.bincount(selections, minlength=len(counts))
    rare_holder = (counts[:, rare_classes] > 0).any(axis=1)
    discoveries = {}
    for c in rare_classes:
        hits = np.flatnonzero(present[:, c])
        discoveries[str(int(c))] = int(hits[0]) if len(hits) else total
    return {
        "presence_rate": rate.tolist(), "ceiling": ceiling.tolist(),
        "norm_presence": normalized,
        "max_gap": [int(s.max()) if len(s) else 0 for s in segments],
        "p95_gap": [float(np.percentile(s, 95)) if len(s) else 0.0 for s in segments],
        "labels_per_round": float(present.sum(axis=1).mean()),
        "discovery_round": discoveries,
        "max_client_share": float(frequencies.max() / len(selections)) if len(selections) else None,
        "rare_holder_share": float(frequencies[rare_holder].sum() / len(selections))
                             if len(selections) and len(rare_classes) else None,
    }


def model_metrics(evaluations, rare_classes, target=None):
    if not evaluations:
        return {"mean_acc": None, "rare_acc": None, "worst_acc": None,
                "n_final_evals": 0, "rounds_to_target": None}
    final = evaluations[-10:]
    per_class = np.asarray([row["per_class_acc"] for row in final])
    reached = [row["r"] for row in evaluations
               if target is not None and min(row["per_class_acc"]) >= target]
    return {
        "mean_acc": float(per_class.mean(axis=1).mean()),
        "rare_acc": float(per_class[:, rare_classes].mean()) if len(rare_classes) else None,
        "worst_acc": float(per_class.min(axis=1).mean()),
        "n_final_evals": len(final), "rounds_to_target": reached[0] if reached else None,
    }


def mechanism_metrics(rounds, evaluations, rare_classes, periodic=False):
    present = np.asarray([row["label_samples"] for row in rounds]) > 0
    stale = staleness_history(present)
    bins = [[] for _ in range(6)]
    by_r = {row["r"]: row for row in evaluations}
    for row in evaluations:
        if row["r"] < 100:
            continue
        for c, accuracy in enumerate(row["per_class_acc"]):
            age = stale[row["r"] - 1, c]
            index = int(np.searchsorted([0, 2, 5, 10, 20], age, side="left"))
            bins[index].append(accuracy)
    amplitudes = []
    if periodic and len(rare_classes):
        for r, row in by_r.items():
            if r >= 100 and r % 20 == 10 and r + 10 in by_r:
                online = np.asarray(row["per_class_acc"])[rare_classes].mean()
                offline = np.asarray(by_r[r + 10]["per_class_acc"])[rare_classes].mean()
                amplitudes.append(float(online - offline))
    return {
        "staleness_bins": ["0", "1–2", "3–5", "6–10", "11–20", ">20"],
        "bin_acc": [float(np.mean(b)) if b else None for b in bins],
        "bin_count": [len(b) for b in bins],
        "forgetting_amplitude": float(np.mean(amplitudes)) if amplitudes else None,
        "n_cycles": len(amplitudes),
    }
