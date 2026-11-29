"""Uniform random sampling of available clients (without replacement)."""
import numpy as np
from .base import Selector


class RandomSelector(Selector):
    def select(self, t, cand, K):
        cand, k = self._request(t, cand, K)
        return self._sample(np.sort(cand), k) if k else np.empty(0,dtype=np.int64)

    def observe(self, t, selected, hists):
        # Intentionally ignore all feedback; this method is memoryless.
        pass
