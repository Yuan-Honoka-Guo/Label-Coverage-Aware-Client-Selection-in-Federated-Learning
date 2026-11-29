"""RBCS-F fairness-only adaptation (no latency prediction or bandit)."""
import numpy as np
from .base import Selector


class RBCSFSelector(Selector):
    def __init__(self, n_clients=100, n_classes=10, seed=0):
        super().__init__(n_clients, n_classes, seed)
        # Store N*q as integers, avoiding floating point errors in ties.
        self._debt = np.zeros(self.n_clients, dtype=np.int64)
        self._pending = None
        self._last_t = -1
        self._budget = None

    @property
    def queue(self):
        return self._debt.astype(float) / self.n_clients

    def select(self, t, cand, K):
        cand, k = self._request(t, cand, K)
        if self._pending is not None or t != self._last_t + 1:
            raise ValueError('call select and observe once per round, starting at t=0')
        if self._budget is not None and K != self._budget:
            raise ValueError('RBCS-F requires a fixed nominal budget per run')
        self._budget = K
        # Randomly permute before stable descending queue sort to break ties.
        shuffled = self.rng.permutation(cand)
        selected = shuffled[np.argsort(-self._debt[shuffled], kind='stable')[:k]]
        self._pending = (t, K, selected.copy())
        return selected

    def observe(self, t, selected, hists):
        selected = self._ids(selected)
        if self._pending is None:
            raise ValueError('observe requires a preceding select')
        rt, K, expected = self._pending
        if t != rt or not np.array_equal(np.sort(selected), np.sort(expected)):
            raise ValueError('observe must match this round selection')
        # q_i(t+1) = max(q_i(t) + K/N - 1[i selected], 0).
        # All clients, including offline clients, accrue debt each round.
        self._debt += K
        self._debt[selected] -= self.n_clients
        np.maximum(self._debt, 0, out=self._debt)
        self._pending = None
        self._last_t = t
        # hists is deliberately unused.
