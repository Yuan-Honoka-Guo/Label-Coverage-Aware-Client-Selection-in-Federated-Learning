"""Uniform random sampling of available clients (without replacement)."""
from .base import Selector


class RandomSelector(Selector):
    def select(self, t, cand, K):
        cand, k = self._request(t, cand, K)
        return self._sample(cand, k)

    def observe(self, t, selected, hists):
        # Intentionally ignore all feedback; this method is memoryless.
        pass
