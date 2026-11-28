"""Selectors deliberately have no dependency on datasets or availability traces."""
import math

import numpy as np


METHODS = ("random", "coverage_greedy", "ours", "class_balance_oracle")


class Selector:
    def __init__(self, n_clients, n_classes, seed, k, method, window=10):
        if method not in METHODS or k < 1 or window < 1:
            raise ValueError("Invalid method, participation budget, or window")
        self.n_clients, self.n_classes = n_clients, n_classes
        self.method, self.window = method, window
        self.rng = np.random.RandomState([seed, 101])
        self.known = np.zeros(n_clients, dtype=bool)
        self.support = np.zeros((n_clients, n_classes), dtype=bool)
        self.staleness = np.zeros(n_classes, dtype=np.int64)
        self.warmup = math.ceil(n_clients / k)

    def _sample(self, candidates, size):
        return self.rng.choice(candidates, size=size, replace=False).tolist() if size else []

    def select(self, t, cand, K):
        cand = np.unique(np.asarray(cand, dtype=np.int64))
        if K < 1 or np.any((cand < 0) | (cand >= self.n_clients)):
            raise ValueError("Invalid candidates or K")
        budget = min(K, len(cand))
        if self.method == "random":
            return np.asarray(self._sample(cand, budget), dtype=np.int64)
        unknown = cand[~self.known[cand]]
        if t < self.warmup:
            selected = self._sample(unknown, min(budget, len(unknown)))
            remaining = np.setdiff1d(cand, selected)
            selected += self._sample(remaining, budget - len(selected))
            return np.asarray(selected, dtype=np.int64)
        selected = self._sample(unknown, min(1, budget, len(unknown)))
        covered = np.zeros(self.n_classes, dtype=bool)
        weights = np.ones(self.n_classes, dtype=np.int64)
        if self.method == "ours":
            weights += np.minimum(self.staleness, self.window - 1)
        while len(selected) < budget:
            remaining = np.setdiff1d(cand, selected)
            known_remaining = remaining[self.known[remaining]]
            if len(known_remaining):
                remaining = known_remaining
            gains = ((self.support[remaining] & ~covered) * weights).sum(axis=1)
            client = int(self.rng.choice(remaining[gains == gains.max()]))
            selected.append(client)
            covered |= self.support[client]
        return np.asarray(selected, dtype=np.int64)

    def observe(self, t, selected, hists):
        selected = np.asarray(selected, dtype=np.int64)
        hists = np.asarray(hists)
        if hists.shape != (len(selected), self.n_classes):
            raise ValueError("Observation shape mismatch")
        self.known[selected] = True
        self.support[selected] = hists > 0
        present = (hists > 0).any(axis=0)
        self.staleness = np.where(present, 0, self.staleness + 1)


class ClassBalanceOracle(Selector):
    def __init__(self, counts, seed, k):
        counts = np.asarray(counts)
        super().__init__(*counts.shape, seed, k, "class_balance_oracle", 1)
        self.counts = counts.copy()

    def select(self, t, cand, K):
        cand = np.unique(np.asarray(cand, dtype=np.int64))
        if K < 1 or np.any((cand < 0) | (cand >= self.n_clients)):
            raise ValueError("Invalid candidates or K")
        selected = []
        histogram = np.zeros(self.n_classes, dtype=np.float64)
        for _ in range(min(K, len(cand))):
            remaining = np.setdiff1d(cand, selected)
            merged = histogram + self.counts[remaining]
            probs = merged / merged.sum(axis=1, keepdims=True)
            scores = ((probs - 1 / self.n_classes) ** 2).sum(axis=1)
            tied = remaining[np.isclose(scores, scores.min(), rtol=0, atol=1e-14)]
            client = int(self.rng.choice(tied))
            selected.append(client)
            histogram += self.counts[client]
        return np.asarray(selected, dtype=np.int64)


def make_selector(method, n_clients, n_classes, seed, k, window=10, *, oracle_counts=None):
    if method == "class_balance_oracle":
        if oracle_counts is None:
            raise ValueError("Oracle requires counts")
        return ClassBalanceOracle(oracle_counts, seed, k)
    if oracle_counts is not None:
        raise ValueError("Non-oracle must not receive counts")
    return Selector(n_clients, n_classes, seed, k, method, window)
