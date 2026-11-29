"""Power-of-Choice rpow-d (Appendix F Algorithm 2). No current loss queries."""
import numpy as np
from .size_prop import SizePropSelector

class RPowerOfChoiceSelector(SizePropSelector):
    def __init__(self,n_clients=100,n_classes=10,seed=0,*,client_sizes,d=10):
        super().__init__(n_clients,n_classes,seed,client_sizes=client_sizes)
        if not isinstance(d,(int,np.integer)) or not 1<=d<=n_clients: raise ValueError('invalid d')
        self.d=d; self.last_losses=np.full(n_clients,np.inf)

    def select(self,t,cand,K):
        cand,k=self._request(t,cand,K)
        if self.d<K: raise ValueError('d must be >= K')
        pool=self.weighted_sample(cand,min(self.d,len(cand)))
        # Stable sort after random permutation gives uniform random tie-breaking.
        pool=self.rng.permutation(pool)
        return pool[np.argsort(-self.last_losses[pool],kind='stable')[:k]]

    def observe_losses(self,selected,losses):
        selected=self._ids(selected); losses=np.asarray(losses,dtype=float)
        if losses.shape!=selected.shape or not np.isfinite(losses).all() or (losses<0).any(): raise ValueError('invalid local losses')
        self.last_losses[selected]=losses
