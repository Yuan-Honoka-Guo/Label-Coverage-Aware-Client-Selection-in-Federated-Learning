"""Single-round coverage with the teammate's forced exploration rule."""
import math
import numpy as np
from .base import Selector

class CoverageGreedySelector(Selector):
    def __init__(self,n_clients=100,n_classes=10,seed=0,warmup_rounds=None):
        super().__init__(n_clients,n_classes,seed)
        if warmup_rounds is not None and (not isinstance(warmup_rounds,int) or warmup_rounds<0):
            raise ValueError('invalid warmup')
        self.warmup_rounds=warmup_rounds
        self.known_mask=np.zeros(n_clients,dtype=bool)
        self.known_labels=np.zeros((n_clients,n_classes),dtype=bool)

    def select(self,t,cand,K):
        cand,k=self._request(t,cand,K)
        cand=np.sort(cand)
        if not k: return np.empty(0,dtype=np.int64)
        warmup=math.ceil(self.n_clients/K) if self.warmup_rounds is None else self.warmup_rounds
        def sample(candidates,size):
            return self.rng.choice(candidates,size=size,replace=False).tolist() if size else []
        unknown=cand[~self.known_mask[cand]]
        if t<warmup:
            selected=sample(unknown,min(k,len(unknown)))
            selected+=sample(np.setdiff1d(cand,selected),k-len(selected))
            return np.asarray(selected,dtype=np.int64)
        selected=sample(unknown,min(1,k,len(unknown)))
        covered=np.zeros(self.n_classes,dtype=bool)
        while len(selected)<k:
            remaining=np.setdiff1d(cand,selected)
            known=remaining[self.known_mask[remaining]]
            if len(known): remaining=known
            gains=(self.known_labels[remaining]&~covered).sum(axis=1)
            cid=int(self.rng.choice(remaining[gains==gains.max()]))
            selected.append(cid)
            covered|=self.known_labels[cid]
        return np.asarray(selected,dtype=np.int64)

    def observe(self,t,selected,hists):
        selected=self._ids(selected); hists=np.asarray(hists)
        if hists.shape!=(len(selected),self.n_classes): raise ValueError('invalid histogram shape')
        if hists.dtype.kind not in 'iuf' or not np.isfinite(hists).all() or np.any(hists<0): raise ValueError('invalid histogram')
        self.known_labels[selected]=hists>0
        self.known_mask[selected]=True
