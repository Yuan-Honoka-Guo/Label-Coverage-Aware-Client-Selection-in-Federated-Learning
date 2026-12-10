"""Sample online clients without replacement, weighted by dataset size."""
import numpy as np
from .base import Selector

class SizePropSelector(Selector):
    def __init__(self, n_clients=100, n_classes=10, seed=0, *, client_sizes):
        super().__init__(n_clients,n_classes,seed)
        self.sizes=np.asarray(client_sizes,dtype=float).copy()
        if self.sizes.shape!=(n_clients,) or not np.isfinite(self.sizes).all() or (self.sizes<=0).any():
            raise ValueError('client_sizes must be finite positive values')

    def weighted_sample(self,cand,k):
        if not k: return np.empty(0,dtype=np.int64)
        w=self.sizes[cand]
        return self.rng.choice(cand,size=k,replace=False,p=w/w.sum()).astype(np.int64)

    def select(self,t,cand,K):
        cand,k=self._request(t,cand,K)
        return self.weighted_sample(cand,k)

    def observe(self,t,selected,hists):
        pass
