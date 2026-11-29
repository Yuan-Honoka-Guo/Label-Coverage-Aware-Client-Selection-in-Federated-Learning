"""Shared public selector contract; no dataset access here."""
import numpy as np


class Selector:
    def __init__(self, n_clients=100, n_classes=10, seed=0):
        if n_clients <= 0 or n_classes <= 0:
            raise ValueError('n_clients and n_classes must be positive')
        self.n_clients = int(n_clients)
        self.n_classes = int(n_classes)
        self.rng = np.random.RandomState([seed, 101])

    def _ids(self, ids):
        a = np.asarray(ids)
        if a.ndim != 1 or (a.size and a.dtype.kind not in 'iu'):
            raise ValueError('client IDs must be a one-dimensional integer array')
        a = a.astype(np.int64, copy=True)
        if np.any(a < 0) or np.any(a >= self.n_clients) or len(np.unique(a)) != len(a):
            raise ValueError('invalid or duplicate client IDs')
        return a

    def _request(self, t, cand, K):
        if not isinstance(t, (int, np.integer)) or t < 0:
            raise ValueError('t must be a nonnegative integer')
        if not isinstance(K, (int, np.integer)) or K < 0 or K > self.n_clients:
            raise ValueError('K must be an integer in [0, n_clients]')
        cand = self._ids(cand)
        return cand, min(K, len(cand))

    def _sample(self, cand, k):
        return self.rng.choice(cand, size=k, replace=False).astype(np.int64)

    def select(self, t, cand, K):
        raise NotImplementedError

    def observe(self, t, selected, hists):
        raise NotImplementedError
