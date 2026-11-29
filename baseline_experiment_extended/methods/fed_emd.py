"""FedEMD (PAKDD 2023) categorical-label adaptation, Eqs. 5–8.
Unit cost between distinct categorical labels: W1 = half L1. Normalize
probability distances by the mean global class probability (1/C), equivalent
to common-mass scaling followed by the paper's mean-class-count normalization
on these globally balanced splits. Raw counts accumulate after selection.
"""
import numpy as np
from .base import Selector

class FedEMDSelector(Selector):
    def __init__(self,n_clients=100,n_classes=10,seed=0,*,histograms,beta=.009):
        super().__init__(n_clients,n_classes,seed)
        h=np.asarray(histograms,dtype=np.float64).copy()
        if h.shape!=(n_clients,n_classes) or not np.isfinite(h).all() or (h<0).any() or (h.sum(1)<=0).any():
            raise ValueError('Invalid FedEMD histograms')
        if not np.isfinite(beta) or beta<=0: raise ValueError('Invalid FedEMD beta')
        self.beta=float(beta); self.counts=h
        self.local=h/h.sum(1,keepdims=True)
        self.global_dist=h.sum(0)/h.sum()
        self.cumulative=np.zeros(n_classes,dtype=np.float64)
        self.global_distance=self._distance(self.global_dist)

    def _distance(self,p):
        return self.n_classes*.5*np.abs(self.local-p).sum(1)

    def scores(self,t):
        # t is the zero-based communication round (completed rounds).
        if not self.cumulative.sum(): return self.global_distance.copy()
        return self.global_distance-t*self.beta*self._distance(self.cumulative/self.cumulative.sum())

    def select(self,t,cand,K):
        cand,k=self._request(t,cand,K)
        if not k: return np.empty(0,dtype=np.int64)
        s=self.scores(t)[cand]
        # Sequential Gumbel top-k is stable weighted sampling without replacement.
        # Unlike exp underflow, it remains valid even for very large scores.
        order=np.argsort(-(s+self.rng.gumbel(size=len(cand))),kind='stable')
        return cand[order[:k]]

    def observe(self,t,selected,hists):
        ids=self._ids(selected); h=np.asarray(hists,dtype=float)
        if h.shape!=(len(ids),self.n_classes) or not np.array_equal(h,self.counts[ids]):
            raise ValueError('FedEMD observation must match fixed histograms')
        self.cumulative+=h.sum(0)
