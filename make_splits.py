#!/usr/bin/env python3
"""Federated client splits of CIFAR-10 for label-coverage experiments.

Run from the repository root, no arguments needed:

    python make_splits.py

This writes splits/ and checks every split against split_checksums.json.
See HANDOFF.md for the experimental design and the file format.

Loading a split:

    from make_splits import load_split
    clients, z = load_split("splits/rare_h05_seed0.npz")
    clients[i]            # train indices of client i
    z["counts"]           # (N, 10) label histogram of every client
    z["rare_classes"]     # ids of the rare classes
    z["rare_of_client"]   # (N,) rare class a client holds, -1 if none
    z["val_indices"]      # shared validation indices

Availability traces, (500, N) bool, avail[t, i] = client i is online in round t:

    from make_splits import load_availability
    avail = load_availability("splits/rare_h05_seed0.npz", "rare_low")
    # modes: always | random30 | periodic | rare_low

Indices are positions in data_batch_1..5 concatenated in order (0..49999),
the same order as torchvision CIFAR10(train=True).
"""
import argparse
import hashlib
import json
import os
import pickle
import re
import sys
from math import comb

import numpy as np

NUM_CLASSES = 10

# (classes per client, holders per rare class). The first value of each list
# is the uniform control for that setting: num_clients * classes / 10.
RARE_CONFIGS = [(2, [20, 10, 5, 2]),
                (1, [10, 5, 2])]

# Availability traces (see HANDOFF.md, section 3.4).
AVAIL_MODES = ("always", "random30", "periodic", "rare_low")
P_RANDOM = 0.30        # random30: every client, every round
P_RARE_HOLDER = 0.15   # rare_low: clients that hold a rare class
P_OTHER = 0.45         # rare_low: everyone else

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, "split_checksums.json")
HASHED_KEYS = ("indices", "ptr", "counts", "val_indices", "rare_classes",
               "rare_of_client", "avail_periodic", "avail_group")


# All randomness comes from numpy's legacy RandomState, whose stream is frozen
# across numpy versions. Do not replace it with np.random.default_rng.

def rng_for(*key):
    return np.random.RandomState(list(key))


# ---------------------------------------------------------------- data

def load_train_labels(data_dir):
    labels = []
    for i in range(1, 6):
        with open(os.path.join(data_dir, f"data_batch_{i}"), "rb") as f:
            labels.extend(pickle.load(f, encoding="bytes")[b"labels"])
    return np.asarray(labels, dtype=np.int64)


def holdout_val(labels, per_class, seed):
    """Stratified validation hold-out. Returns (val_indices, pool_indices)."""
    rng = np.random.RandomState(seed)
    val = [rng.choice(np.flatnonzero(labels == k), per_class, replace=False)
           for k in range(NUM_CLASSES)]
    val = np.sort(np.concatenate(val))
    pool = np.setdiff1d(np.arange(len(labels)), val)
    return val, pool


def load_split(path):
    """Returns (list of per-client index arrays, the open npz file)."""
    z = np.load(path)
    ptr = z["ptr"]
    return [z["indices"][ptr[i]:ptr[i + 1]] for i in range(len(ptr) - 1)], z


# ------------------------------------------------------------- schemes

def split_rare(labels, pool, n_clients, cpc, rare_classes, n_holders, rng):
    """Each client holds `cpc` classes. Each rare class is held by exactly
    `n_holders` clients (one rare class per holder). Common classes share the
    remaining slots as evenly as possible. Every class has the same global
    total, split evenly among its holders."""
    rare_classes = [int(r) for r in rare_classes]
    common = [k for k in range(NUM_CLASSES) if k not in rare_classes]
    if len(rare_classes) * n_holders > n_clients:
        raise ValueError("num_rare * rare_holders exceeds num_clients")
    if cpc > len(common):
        raise ValueError("classes_per_client exceeds number of common classes")

    # 1. which classes each client holds
    client_classes = [[] for _ in range(n_clients)]
    rare_of_client = np.full(n_clients, -1, dtype=np.int64)
    perm = rng.permutation(n_clients)
    for j, r in enumerate(rare_classes):
        for cid in perm[j * n_holders:(j + 1) * n_holders]:
            client_classes[cid].append(r)
            rare_of_client[cid] = r

    need = np.array([cpc - len(c) for c in client_classes])
    total = int(need.sum())
    quota = np.full(len(common), total // len(common))
    quota[rng.permutation(len(common))[: total % len(common)]] += 1
    for cid in rng.permutation(n_clients):
        k = need[cid]
        if k == 0:
            continue
        # take the k common classes with most slots left, random tie-break
        order = np.lexsort((rng.random_sample(len(common)), -quota))[:k]
        quota[order] -= 1
        client_classes[cid].extend(common[i] for i in order)
    assert (quota == 0).all()

    # 2. hand out samples: same total per class, even among holders
    budget = min(int(np.sum(labels[pool] == k)) for k in range(NUM_CLASSES))
    parts = [[] for _ in range(n_clients)]
    for k in range(NUM_CLASSES):
        holders = [cid for cid in range(n_clients) if k in client_classes[cid]]
        assert holders, f"class {k} has no holder"
        idx = rng.permutation(pool[labels[pool] == k])[:budget]
        for cid, chunk in zip(rng.permutation(holders),
                              np.array_split(idx, len(holders))):
            parts[cid].append(chunk)
    return [np.sort(np.concatenate(p)) for p in parts], rare_of_client


def split_iid(pool, n_clients, rng):
    return [np.sort(c) for c in np.array_split(rng.permutation(pool), n_clients)]


def split_dirichlet(labels, pool, n_clients, alpha, rng, min_size=10,
                    max_tries=5000):
    """Per-class Dirichlet(alpha) shares over clients; resampled until every
    client has at least `min_size` samples."""
    for _ in range(max_tries):
        parts = [[] for _ in range(n_clients)]
        for k in range(NUM_CLASSES):
            idx = rng.permutation(pool[labels[pool] == k])
            p = rng.dirichlet(np.full(n_clients, alpha))
            cuts = (np.cumsum(p)[:-1] * len(idx)).astype(int)
            for cid, chunk in enumerate(np.split(idx, cuts)):
                parts[cid].append(chunk)
        clients = [np.sort(np.concatenate(p)) for p in parts]
        if min(len(c) for c in clients) >= min_size:
            return clients
    raise RuntimeError("Dirichlet split: could not reach min client size")


# -------------------------------------------------------- availability

def periodic_availability(n_clients, rounds, period, priority, rng):
    """(rounds, n_clients) bool. Clients form two halves that alternate:
    group 0 is online in the first half of each period, group 1 in the
    second. `priority` clients (rare holders) are put in group 0 first, so
    rare labels are unreachable for half of every period."""
    priority = rng.permutation(np.asarray(priority, dtype=np.int64))
    others = rng.permutation(np.setdiff1d(np.arange(n_clients), priority))
    order = np.concatenate([priority, others])
    group = np.ones(n_clients, dtype=np.int64)
    group[order[: n_clients // 2]] = 0
    phase = (np.arange(rounds) % period >= period // 2).astype(np.int64)
    return group[None, :] == phase[:, None], group


def random_availability(n_clients, rounds, seed):
    """Every client is online independently with probability P_RANDOM.
    Depends on the seed only, so it is shared by all splits of that seed."""
    u = rng_for(seed, 5).random_sample((rounds, n_clients))
    return u < P_RANDOM


def rare_low_availability(n_clients, rounds, seed, rare_of_client):
    """Rare holders are online with probability P_RARE_HOLDER, all other
    clients with P_OTHER. The uniform draws depend on the seed only."""
    u = rng_for(seed, 6).random_sample((rounds, n_clients))
    p = np.where(rare_of_client >= 0, P_RARE_HOLDER, P_OTHER)
    return u < p[None, :]


def load_availability(split_path, mode):
    """(rounds, n_clients) bool matrix for one of AVAIL_MODES. avail[t, i] is
    True when client i can be selected in round t (t is 0-based)."""
    if mode not in AVAIL_MODES:
        raise ValueError(f"mode must be one of {AVAIL_MODES}")
    z = np.load(split_path)
    periodic = z["avail_periodic"]
    if mode == "periodic":
        return periodic
    if mode == "always":
        return np.ones_like(periodic, dtype=bool)
    name = os.path.splitext(os.path.basename(split_path))[0]
    folder = os.path.join(os.path.dirname(split_path), "avail")
    if mode == "random30":
        seed = re.search(r"_seed(\d+)$", name).group(1)
        return np.load(os.path.join(folder, f"random30_seed{seed}.npy"))
    if len(z["rare_classes"]) == 0:
        raise ValueError(f"rare_low needs a split with rare classes, not {name}")
    return np.load(os.path.join(folder, f"rare_low_{name}.npy"))


# ------------------------------------------------------- save and hash

def array_hash(a):
    a = np.ascontiguousarray(np.asarray(a).astype("<i8"))
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def content_hash(arrays):
    """sha256 of the array contents (not of the file bytes, which contain
    zip timestamps). Identical on every platform for identical splits."""
    h = hashlib.sha256()
    for key in HASHED_KEYS:
        if key in arrays:
            a = np.ascontiguousarray(np.asarray(arrays[key]).astype("<i8"))
            h.update(key.encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def save_split(path, labels, clients, val, rare_classes, rare_of_client,
               avail, group):
    """Checks the split, writes the npz, returns (counts, content hash)."""
    flat = np.concatenate(clients)
    assert len(np.unique(flat)) == len(flat), "clients overlap"
    assert len(np.intersect1d(flat, val)) == 0, "train/val overlap"
    assert min(len(c) for c in clients) > 0, "empty client"

    counts = np.stack([np.bincount(labels[c], minlength=NUM_CLASSES)
                       for c in clients])
    out = dict(indices=flat,
               ptr=np.concatenate([[0], np.cumsum([len(c) for c in clients])]),
               counts=counts,
               val_indices=val,
               rare_classes=np.asarray(rare_classes, dtype=np.int64),
               rare_of_client=rare_of_client)
    if avail is not None:
        out.update(avail_periodic=avail, avail_group=group)
    np.savez_compressed(path, **out)
    return counts, content_hash(out)


def describe(name, counts, rare_classes, ks):
    """Text table: holders, totals and P(label absent from a random round)."""
    n = counts.shape[0]
    holders = (counts > 0).sum(0)
    sizes = counts.sum(1)
    lines = [f"== {name}",
             f"   client size  min/median/max: {sizes.min()}/"
             f"{int(np.median(sizes))}/{sizes.max()}",
             "   class  holders  total  per-holder  "
             + "  ".join(f"P(miss|K={k})" for k in ks)]
    for c in range(NUM_CLASSES):
        h = int(holders[c])
        miss = "  ".join(f"{comb(n - h, k) / comb(n, k):11.3f}" for k in ks)
        tag = " *rare" if c in rare_classes else ""
        per = counts[:, c].sum() // max(h, 1)
        lines.append(f"   {c:5d}  {h:7d}  {counts[:, c].sum():5d}  {per:10d}  "
                     f"{miss}{tag}")
    return "\n".join(lines)


# ----------------------------------------------------------- reference

def compare_with_reference(hashes, update):
    """Compares content hashes with split_checksums.json. Returns the process
    exit code: 0 if nothing differs, 1 otherwise. Existing entries are never
    overwritten; `update` only adds entries that are not recorded yet."""
    ref = {}
    if os.path.exists(REFERENCE):
        with open(REFERENCE) as f:
            ref = json.load(f)
    bad = sorted(k for k in hashes if k in ref and ref[k] != hashes[k])
    new = sorted(k for k in hashes if k not in ref)
    if bad:
        print("\nERROR: these differ from the team reference "
              f"({os.path.basename(REFERENCE)}):")
        for k in bad:
            print("   ", k)
        if "_train_labels" in bad:
            print("  _train_labels differs: this is not the same CIFAR-10 copy.")
        print("  Do NOT use these splits for shared experiments. Check that you"
              "\n  ran with default arguments, or copy splits/ from a teammate.")
        return 1
    if new and (not ref or update):
        ref.update({k: hashes[k] for k in new})
        with open(REFERENCE, "w") as f:
            json.dump(ref, f, indent=2, sort_keys=True)
        print(f"\nOK: {len(hashes) - len(new)} entries identical to the reference; "
              f"{len(new)} new entries recorded in {os.path.basename(REFERENCE)}.")
        return 0
    if new:
        print(f"\nOK: {len(hashes) - len(new)} entries identical to the reference."
              f"\nNot in the reference (use --update-reference to record): "
              + ", ".join(new))
        return 0
    n_avail = sum(k.startswith("avail/") for k in hashes)
    print(f"\nOK: all {len(hashes) - 1 - n_avail} splits and {n_avail} availability "
          "traces are identical to the team reference.")
    return 0


# ---------------------------------------------------------------- main

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir",
                    default=os.path.join(HERE, "cifar-10-batches-py"),
                    help="folder containing data_batch_1..5")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "splits"))
    ap.add_argument("--update-reference", action="store_true",
                    help="record new splits in split_checksums.json "
                         "(only when the team agrees to add splits)")
    ap.add_argument("--num-clients", type=int, default=100)
    ap.add_argument("--classes-per-client", type=int, default=None,
                    help="override RARE_CONFIGS (needs --rare-holders too)")
    ap.add_argument("--rare-holders", type=int, nargs="+", default=None,
                    help="holders per rare class; default from RARE_CONFIGS")
    ap.add_argument("--num-rare", type=int, default=2,
                    help="number of rare classes (drawn per seed)")
    ap.add_argument("--rare-class-ids", type=int, nargs="*", default=None,
                    help="fix the rare classes instead of drawing them")
    ap.add_argument("--dirichlet-alpha", type=float, nargs="*", default=[0.1])
    ap.add_argument("--val-per-class", type=int, default=500)
    ap.add_argument("--val-seed", type=int, default=0,
                    help="validation set is shared by all splits")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=500,
                    help="length of the availability traces; 0 to skip")
    ap.add_argument("--period", type=int, default=20)
    ap.add_argument("--report-k", type=int, nargs="+", default=[3, 4, 5])
    args = ap.parse_args()
    if (args.classes_per_client is None) != (args.rare_holders is None):
        ap.error("--classes-per-client and --rare-holders go together")
    return args


def main():
    args = parse_args()
    configs = (RARE_CONFIGS if args.rare_holders is None else
               [(args.classes_per_client, args.rare_holders)])
    n = args.num_clients
    os.makedirs(args.out_dir, exist_ok=True)

    labels = load_train_labels(args.data_dir)
    val, pool = holdout_val(labels, args.val_per_class, args.val_seed)
    np.save(os.path.join(args.out_dir, "val_indices.npy"), val)

    report = []
    hashes = {"_train_labels": hashlib.sha256(
        labels.astype("<i8").tobytes()).hexdigest()}
    no_rare = np.full(n, -1, dtype=np.int64)
    avail_dir = os.path.join(args.out_dir, "avail")
    if args.rounds > 0:
        os.makedirs(avail_dir, exist_ok=True)

    def save_trace(key, avail):
        np.save(os.path.join(avail_dir, key + ".npy"), avail)
        hashes["avail/" + key] = array_hash(avail)

    def finish(name, seed, clients, rng, rare=(), rare_of=no_rare):
        """Adds the availability traces, saves, records hash and report."""
        avail = group = None
        if args.rounds > 0:
            avail, group = periodic_availability(
                n, args.rounds, args.period, np.flatnonzero(rare_of >= 0), rng)
            if len(rare):
                save_trace("rare_low_" + name,
                           rare_low_availability(n, args.rounds, seed, rare_of))
        counts, hashes[name] = save_split(
            os.path.join(args.out_dir, name + ".npz"),
            labels, clients, val, rare, rare_of, avail, group)
        report.append(describe(name, counts, rare, args.report_k))
        return counts

    for seed in args.seeds:
        # Rare classes depend on the seed only, so they are the same for
        # every classes-per-client and rare-holders setting.
        rare = (args.rare_class_ids if args.rare_class_ids is not None else
                sorted(rng_for(seed, 0)
                       .choice(NUM_CLASSES, args.num_rare, replace=False).tolist()))
        if args.rounds > 0:
            save_trace(f"random30_seed{seed}",
                       random_availability(n, args.rounds, seed))

        for cpc, h in [(c, h) for c, hs in configs for h in hs]:
            # The 2-classes-per-client splits were recorded first; their rng
            # key and file name carry no cpc so that they never change.
            if cpc == 2:
                rng, name = rng_for(seed, 1, h), f"rare_h{h:02d}_seed{seed}"
            else:
                rng = rng_for(seed, 1, h, cpc)
                name = f"rare_c{cpc}_h{h:02d}_seed{seed}"
            clients, rare_of = split_rare(labels, pool, n, cpc, rare, h, rng)
            counts = finish(name, seed, clients, rng, rare, rare_of)
            # the properties this scheme exists for
            assert (counts.sum(0) == counts.sum(0)[0]).all(), "class totals differ"
            assert all((counts[:, r] > 0).sum() == h for r in rare)
            assert ((counts > 0).sum(1) == cpc).all()

        rng = rng_for(seed, 2)
        finish(f"iid_seed{seed}", seed, split_iid(pool, n, rng), rng)

        for a in args.dirichlet_alpha:
            rng = rng_for(seed, 3, int(round(a * 1e6)))
            finish(f"dir_a{a:g}_seed{seed}", seed,
                   split_dirichlet(labels, pool, n, a, rng), rng)

    text = "\n\n".join(report)
    with open(os.path.join(args.out_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")
    meta = {k: v for k, v in vars(args).items()
            if k not in ("data_dir", "out_dir", "update_reference",
                         "classes_per_client", "rare_holders")}
    meta["rare_configs"] = [[c, hs] for c, hs in configs]
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    print(text)
    print(f"\nwrote {len(report)} splits to {args.out_dir}/")
    sys.exit(compare_with_reference(hashes, args.update_reference))


if __name__ == "__main__":
    main()
