"""Partial-information, single-round maximum-coverage baseline."""
import math
import numpy as np
from .base import Selector


class CoverageGreedySelector(Selector):
    def __init__(self, n_clients=100, n_classes=10, seed=0, unknown_gain=0.5,
                 warmup_rounds=None):
        super().__init__(n_clients, n_classes, seed)
        if not 0 < unknown_gain < 1:
            raise ValueError('unknown_gain must be strictly between zero and one')
        if warmup_rounds is not None and (not isinstance(warmup_rounds, int) or warmup_rounds < 0):
            raise ValueError('warmup_rounds must be a nonnegative integer or None')
        self.unknown_gain = float(unknown_gain)
        self.warmup_rounds = warmup_rounds
        self.known_mask = np.zeros(self.n_clients, dtype=bool)
        self.known_labels = np.zeros((self.n_clients, self.n_classes), dtype=bool)

    def select(self, t, cand, K):
        cand, k = self._request(t, cand, K)
        if k == 0 or len(cand) <= K:
            return cand[:k].copy()
        warmup = math.ceil(self.n_clients / K) if self.warmup_rounds is None else self.warmup_rounds
        if t < warmup:
            unseen = cand[~self.known_mask[cand]]
            seen = cand[self.known_mask[cand]]
            n = min(k, len(unseen))
            return np.concatenate([self._sample(unseen, n), self._sample(seen, k-n)])
        # Reset coverage each round: no history of per-label exposure.
        covered = np.zeros(self.n_classes, dtype=bool)
        remaining = cand.copy()
        selected = []
        for _ in range(k):
            gains = (self.known_labels[remaining] & ~covered).sum(axis=1).astype(float)
            gains[~self.known_mask[remaining]] = self.unknown_gain
            best = np.flatnonzero(gains == gains.max())
            pos = int(self.rng.choice(best))
            cid = int(remaining[pos])
            selected.append(cid)
            if self.known_mask[cid]:
                covered |= self.known_labels[cid]
            remaining = np.delete(remaining, pos)
        return np.asarray(selected, dtype=np.int64)

    def observe(self, t, selected, hists):
        selected = self._ids(selected)
        hists = np.asarray(hists)
        if hists.shape != (len(selected), self.n_classes):
            raise ValueError('histograms must have shape (len(selected), n_classes)')
        if hists.dtype.kind not in 'iuf' or not np.isfinite(hists).all() or np.any(hists < 0):
            raise ValueError('invalid histogram counts')
        self.known_labels[selected] = hists > 0
        self.known_mask[selected] = True
