#!/usr/bin/env python3
"""Reproducible FashionMNIST client splits; Python >=3.8, NumPy only.

Uses the repository's NPZ schema and loader interfaces, with an independent
FashionMNIST reference. See HANDOFF.md section 6 for setup and dataset differences.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np


BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "raw"
N_CLIENTS, N_CLASSES, ROUNDS = 100, 10, 500
RARE_CLASSES = {0: [3, 7], 1: [2, 9], 2: [5, 7]}
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
SETTINGS = ["rare_h20", "rare_h10", "rare_h05", "rare_h02",
            "rare_c1_h10", "rare_c1_h05", "rare_c1_h02", "iid", "dir_a0.1"]
MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_idx(data_dir, name, expected_shape):
    """Read raw IDX, falling back to gzip; retain official image ordering."""
    path = Path(data_dir) / name
    raw = path.read_bytes() if path.exists() else gzip.decompress(
        Path(str(path) + ".gz").read_bytes())
    magic, = struct.unpack(">I", raw[:4])
    ndim = len(expected_shape)
    require(magic == 0x800 + ndim, "Invalid IDX magic: " + name)
    shape = struct.unpack(">" + "I" * ndim, raw[4:4 + 4 * ndim])
    require(shape == expected_shape, "Unexpected IDX shape: " + name)
    require(len(raw) == 4 + 4 * ndim + math.prod(shape), "IDX length: " + name)
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load_data(data_dir=DATA_DIR, train=True):
    """Return uint8 images [N,28,28] and labels [N], without normalization."""
    kind, n = ("train", 60000) if train else ("t10k", 10000)
    return (read_idx(data_dir, kind + "-images-idx3-ubyte", (n, 28, 28)),
            read_idx(data_dir, kind + "-labels-idx1-ubyte", (n,)))


def verify_source(data_dir):
    """Validate official compressed data and any extracted files in use."""
    for name, expected in MD5.items():
        packed = (Path(data_dir) / name).read_bytes()
        require(hashlib.md5(packed).hexdigest() == expected, "Source MD5: " + name)
        raw_path = Path(data_dir) / name[:-3]
        if raw_path.exists():
            require(raw_path.read_bytes() == gzip.decompress(packed),
                    "Raw/gzip mismatch: " + name)
    _, labels = load_data(data_dir)
    _, test_labels = load_data(data_dir, train=False)
    require(np.array_equal(np.bincount(labels, minlength=10), np.full(10, 6000)),
            "Training class counts must all be 6000")
    require(np.array_equal(np.bincount(test_labels, minlength=10), np.full(10, 1000)),
            "Test class counts must all be 1000")
    return labels, test_labels


def content_hash(arrays):
    """Hash values, shapes and dtypes, ignoring ZIP timestamps and compression."""
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.asarray(arrays[key])
        a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"), copy=False))
        header = json.dumps([key, a.dtype.str, list(a.shape)], separators=(",", ":"))
        h.update(header.encode("ascii") + b"\0")
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def load_split(split_path):
    """Return (client index list, open NpzFile), matching root make_splits.

    The caller owns the returned NpzFile and should close it after use.
    """
    z = np.load(split_path, allow_pickle=False)
    try:
        indices, ptr = z["indices"], z["ptr"]
        return [indices[a:b] for a, b in zip(ptr[:-1], ptr[1:])], z
    except Exception:
        z.close()
        raise


def load_availability(split_path, mode):
    """Load fixed availability; never generate a replacement trace here."""
    split_path = Path(split_path)
    if mode not in ("always", "random30", "periodic", "rare_low"):
        raise ValueError("Unknown availability mode: " + str(mode))
    with np.load(split_path, allow_pickle=False) as z:
        periodic = z["avail_periodic"]
        rare_classes = z["rare_classes"]
    if mode == "always":
        return np.ones_like(periodic, dtype=bool)
    if mode == "periodic":
        return periodic
    seed = int(split_path.stem.rsplit("_seed", 1)[1])
    if mode == "random30":
        path = split_path.parent / "avail" / ("random30_seed%d.npy" % seed)
    elif mode == "rare_low":
        require(rare_classes.size > 0, "rare_low is undefined for IID/Dirichlet")
        path = split_path.parent / "avail" / ("rare_low_" + split_path.stem + ".npy")
    result = np.load(path, allow_pickle=False)
    require(result.dtype == np.bool_ and result.shape == (ROUNDS, N_CLIENTS),
            "Invalid availability file: " + str(path))
    return result


def validation_split(labels, val_per_class):
    rng = np.random.RandomState(1729)
    val = np.sort(np.concatenate([
        rng.permutation(np.flatnonzero(labels == c))[:val_per_class]
        for c in range(N_CLASSES)])).astype(np.int64)
    pool = np.setdiff1d(np.arange(len(labels), dtype=np.int64), val)
    return val, pool


def holder_structure(seed, per_client, h):
    """Bipartite Havel-Hakimi with randomized ties and balanced common degrees."""
    rng = np.random.RandomState(1000 + seed)
    rare = np.array(RARE_CLASSES[seed], dtype=np.int64)
    common = np.array([c for c in range(10) if c not in rare], dtype=np.int64)
    incidence = np.zeros((100, 10), dtype=bool)
    order = rng.permutation(100)
    incidence[order[:h], rare[0]] = True
    incidence[order[h:2*h], rare[1]] = True
    slots = np.full(100, per_client, dtype=np.int64) - incidence.sum(axis=1)
    common_order = rng.permutation(common)
    degree = np.full(8, int(slots.sum()) // 8, dtype=np.int64)
    degree[:int(slots.sum()) % 8] += 1
    for c, d in zip(common_order, degree):
        # Process each label once: no client can receive that label twice.
        tie_order = rng.permutation(100)
        ranked = tie_order[np.argsort(-slots[tie_order], kind="stable")]
        chosen = ranked[:d]
        require(np.all(slots[chosen] > 0), "Infeasible holder graph")
        incidence[chosen, c] = True
        slots[chosen] -= 1
    require(np.all(slots == 0), "Incomplete holder graph")
    return incidence, rare


def allocate(labels, pool, seed, setting):
    sample_rng = np.random.RandomState(2000 + seed)
    class_indices = [sample_rng.permutation(pool[labels[pool] == c]) for c in range(10)]
    rare = np.empty(0, dtype=np.int64)
    if setting.startswith("rare_"):
        per_client = 1 if setting.startswith("rare_c1_") else 2
        h = int(setting.rsplit("h", 1)[1])
        holders, rare = holder_structure(seed, per_client, h)
    elif setting == "iid":
        holders = np.ones((100, 10), dtype=bool)
    else:
        holders = None
    clients = [[] for _ in range(100)]
    if holders is not None:
        for c, idx in enumerate(class_indices):
            ids = sample_rng.permutation(np.flatnonzero(holders[:, c]))
            for client, chunk in zip(ids, np.array_split(idx, len(ids))):
                clients[client].extend(chunk.tolist())
    else:
        # Class-wise Dirichlet, integer boundaries via floor(cumsum(p) * n).
        # Retry the full partition until every client has >=10 samples.
        rng = np.random.RandomState(3000 + seed)
        for attempt in range(10000):
            clients = [[] for _ in range(100)]
            for idx in class_indices:
                p = rng.dirichlet(np.full(100, 0.1))
                bounds = (np.cumsum(p)[:-1] * len(idx)).astype(np.int64)
                for client, chunk in enumerate(np.split(idx, bounds)):
                    clients[client].extend(chunk.tolist())
            if min(map(len, clients)) >= 10:
                break
        else:
            raise RuntimeError("Dirichlet minimum size not reached")
    return [sample_rng.permutation(np.array(x, dtype=np.int64)) for x in clients], rare


def build_split(labels, val, pool, seed, setting):
    clients, rare = allocate(labels, pool, seed, setting)
    counts = np.array([np.bincount(labels[x], minlength=10) for x in clients], dtype=np.int64)
    rare_of_client = np.full(100, -1, dtype=np.int64)
    for c in rare:
        rare_of_client[counts[:, c] > 0] = c
    rare_ids = np.flatnonzero(rare_of_client >= 0)
    other_ids = np.flatnonzero(rare_of_client < 0)
    rng = np.random.RandomState(4000 + seed)
    group0 = np.concatenate([rare_ids, rng.permutation(other_ids)[:50-len(rare_ids)]])
    group = np.ones(100, dtype=np.int64)
    group[group0] = 0
    periodic = (np.arange(ROUNDS)[:, None] % 20 // 10) == group[None, :]
    arrays = {
        "indices": np.concatenate(clients),
        "ptr": np.concatenate([np.zeros(1, dtype=np.int64),
                               np.cumsum([len(x) for x in clients], dtype=np.int64)]),
        "counts": counts, "rare_classes": rare, "rare_of_client": rare_of_client,
        "val_indices": val, "avail_periodic": periodic, "avail_group": group,
    }
    validate_split(arrays, labels, pool, setting)
    return arrays


def validate_split(z, labels, pool, setting):
    require(z["ptr"].shape == (101,) and z["ptr"][0] == 0 and
            z["ptr"][-1] == len(pool) and np.all(np.diff(z["ptr"]) > 0), "Client pointers")
    require(np.array_equal(np.sort(z["indices"]), pool), "Duplicate or missing train indices")
    require(np.intersect1d(z["indices"], z["val_indices"]).size == 0, "Validation leakage")
    require(len(pool) + len(z["val_indices"]) == 60000, "Unused training examples")
    require(np.all(np.bincount(labels[z["val_indices"]], minlength=10) ==
                   len(z["val_indices"]) // 10), "Unbalanced validation set")
    for i, (a, b) in enumerate(zip(z["ptr"][:-1], z["ptr"][1:])):
        require(np.array_equal(z["counts"][i], np.bincount(labels[z["indices"][a:b]], minlength=10)),
                "Histogram mismatch")
    require(np.all(z["counts"].sum(axis=0) == len(pool) // 10), "Global class imbalance")
    if setting.startswith("rare_"):
        h = int(setting.rsplit("h", 1)[1])
        per_client = 1 if setting.startswith("rare_c1_") else 2
        require(np.all((z["counts"] > 0).sum(axis=1) == per_client), "Labels per client")
        require(np.all((z["counts"][:, z["rare_classes"]] > 0).sum(axis=0) == h), "Rare holders")
        require(np.all((z["counts"][:, z["rare_classes"]] > 0).sum(axis=1) <= 1), "Two rare labels")
        common = [c for c in range(10) if c not in z["rare_classes"]]
        degrees = (z["counts"][:, common] > 0).sum(axis=0)
        require(np.ptp(degrees) <= 1, "Unbalanced common holder counts")
        for c in range(10):
            positive = z["counts"][:, c][z["counts"][:, c] > 0]
            require(np.ptp(positive) <= 1, "Class samples not equally divided")
    elif setting == "iid":
        require(np.all(z["counts"] == len(pool) // 1000), "IID balance")
    else:
        require(np.min(z["counts"].sum(axis=1)) >= 10, "Dirichlet minimum size")
    require(z["avail_periodic"].dtype == np.bool_ and z["avail_periodic"].shape == (500, 100),
            "Periodic shape/dtype")
    require(np.all(z["avail_periodic"].sum(axis=1) == 50), "Periodic group balance")
    rare_ids = z["rare_of_client"] >= 0
    require(np.all(z["avail_group"][rare_ids] == 0), "Rare holder periodic group")


def generate(labels, test_labels, val_per_class):
    val, pool = validation_split(labels, val_per_class)
    artifacts = {"val_indices.npy": {"array": val}}
    for seed in range(3):
        random30 = np.random.RandomState(5000 + seed).random_sample((500, 100)) < .30
        artifacts["avail/random30_seed%d.npy" % seed] = {"array": random30}
        rare_uniform = np.random.RandomState(6000 + seed).random_sample((500, 100))
        for setting in SETTINGS:
            name = "%s_seed%d" % (setting, seed)
            z = build_split(labels, val, pool, seed, setting)
            artifacts[name + ".npz"] = z
            if len(z["rare_classes"]):
                probs = np.where(z["rare_of_client"] >= 0, .15, .45)
                artifacts["avail/rare_low_" + name + ".npy"] = {"array": rare_uniform < probs}
    metadata = {
        "dataset": "FashionMNIST", "schema_version": 1,
        "source": "https://github.com/zalandoresearch/fashion-mnist",
        "source_md5": MD5, "class_names": CLASS_NAMES,
        "train_count": 60000, "validation_count": len(val), "client_train_count": len(pool),
        "test_count": 10000, "val_per_class": val_per_class,
        "client_train_per_class": len(pool) // 10,
        "n_clients": 100, "rounds": 500, "seeds": [0, 1, 2], "settings": SETTINGS,
        "rare_classes_by_seed": RARE_CLASSES, "rng": "numpy.random.RandomState",
        "rng_seeds": {"validation": 1729, "holder_graph": "1000+seed",
                      "samples": "2000+seed", "dirichlet": "3000+seed",
                      "periodic_groups": "4000+seed", "random30": "5000+seed",
                      "rare_low": "6000+seed"},
        "dirichlet_alpha": .1, "dirichlet_min_client_samples": 10,
        "reference_note": "Independent FashionMNIST reference; not CIFAR-10 reference hashes or traces.",
        "index_order": "Official train-images/train-labels IDX order, 0..59999",
        "train_labels_sha256": content_hash({"labels": labels}),
        "test_labels_sha256": content_hash({"labels": test_labels}),
    }
    reference = {"metadata": metadata,
                 "artifacts": {k: content_hash(v) for k, v in sorted(artifacts.items())},
                 "always_sha256": content_hash({"array": np.ones((500, 100), dtype=bool)})}
    return artifacts, metadata, reference


def summarize(artifacts, metadata):
    lines = ["FashionMNIST client split summary", json.dumps(metadata, indent=2),
             "", "Random selection absence probability: C(100-h,K) / C(100,K).",
             "always.sum=50000; periodic.sum=25000 for every split.", ""]
    for name, z in sorted(artifacts.items()):
        if not name.endswith(".npz"):
            continue
        seed = int(name.rsplit("_seed", 1)[1][:-4])
        holders = (z["counts"] > 0).sum(axis=0)
        sizes = z["counts"].sum(axis=1)
        lines.extend([name, "  rare_classes=" + str(z["rare_classes"].tolist()),
                      "  holders_per_class=" + str(holders.tolist()),
                      "  samples_per_class=" + str(z["counts"].sum(axis=0).tolist()),
                      "  client_size_min/median/max=%d/%.1f/%d" %
                      (sizes.min(), np.median(sizes), sizes.max())])
        for k in (3, 4, 5):
            absence = [math.comb(100-int(h), k) / math.comb(100, k) for h in holders]
            lines.append("  K=%d absence_per_class=%s expected_labels=%.6f" %
                         (k, ",".join("%.6f" % p for p in absence), 10-sum(absence)))
        traces = {"random30": artifacts["avail/random30_seed%d.npy" % seed]["array"],
                  "periodic": z["avail_periodic"]}
        rare_path = "avail/rare_low_" + name[:-4] + ".npy"
        if rare_path in artifacts:
            traces["rare_low"] = artifacts[rare_path]["array"]
        for mode, avail in traces.items():
            reachable = avail.astype(np.int64) @ (z["counts"] > 0).astype(np.int64) > 0
            lines.append("  %s: sum=%d min_online=%d ceiling_per_class=%s" %
                         (mode, avail.sum(), avail.sum(axis=1).min(),
                          ",".join("%.3f" % x for x in reachable.mean(axis=0))))
    return "\n".join(lines) + "\n"


def read_artifact(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    return {"array": np.load(path, allow_pickle=False)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=BASE / "splits")
    parser.add_argument("--reference", type=Path, default=BASE / "split_checksums.json")
    parser.add_argument("--val-per-class", type=int, default=600, choices=[500, 600])
    parser.add_argument("--init-reference", action="store_true",
                        help="Create a new reference only if it does not exist")
    parser.add_argument("--check-only", action="store_true", help="Verify sources and outputs without writes")
    args = parser.parse_args()
    require(not (args.init_reference and args.check_only), "Choose init OR check-only")
    labels, test_labels = verify_source(args.data_dir)
    artifacts, metadata, reference = generate(labels, test_labels, args.val_per_class)
    # JSON roundtrip normalizes integer dictionary keys before comparison.
    reference = json.loads(json.dumps(reference))
    if args.init_reference:
        require(not args.reference.exists(), "Reference exists; refusing to replace it")
        require(not args.out_dir.exists() or not any(args.out_dir.iterdir()),
                "Initialize into a new/empty output directory")
    else:
        require(args.reference.exists(), "No reference; use --init-reference for a NEW dataset only")
        require(json.loads(args.reference.read_text()) == reference,
                "Generated content differs from FashionMNIST reference; no output written")
    if args.check_only:
        for name, expected in reference["artifacts"].items():
            path = args.out_dir / name
            require(path.exists(), "Missing artifact: " + str(path))
            require(content_hash(read_artifact(path)) == expected, "On-disk mismatch: " + name)
        require(json.loads((args.out_dir / "meta.json").read_text()) == reference["metadata"],
                "On-disk metadata mismatch")
        require((args.out_dir / "summary.txt").read_text() == summarize(artifacts, metadata),
                "On-disk summary mismatch")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "avail").mkdir(exist_ok=True)
        for name, arrays in artifacts.items():
            path = args.out_dir / name
            if path.suffix == ".npz":
                np.savez_compressed(path, **arrays)
            else:
                np.save(path, arrays["array"], allow_pickle=False)
            require(content_hash(read_artifact(path)) == reference["artifacts"][name],
                    "Write verification failed: " + name)
        (args.out_dir / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (args.out_dir / "summary.txt").write_text(summarize(artifacts, metadata))
        if args.init_reference:
            args.reference.parent.mkdir(parents=True, exist_ok=True)
            with args.reference.open("x") as f:
                json.dump(reference, f, indent=2)
                f.write("\n")
    print("OK: all 27 splits and 24 availability traces match the FashionMNIST reference.")
    print("Validation: %d; client training: %d; untouched test: 10000." %
          (metadata["validation_count"], metadata["client_train_count"]))
    print("Output:", args.out_dir)


if __name__ == "__main__":
    main()
