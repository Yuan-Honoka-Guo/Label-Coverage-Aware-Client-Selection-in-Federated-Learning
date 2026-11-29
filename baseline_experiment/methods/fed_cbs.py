"""Fed-CBS section 3.3 sequential probability sampler, plaintext simulation.
Equal-weight QCID is the project's adaptation; sample-weighted is the original metric.
"""
import numpy as np
from .base import Selector

class FedCBSSelector(Selector):
    def __init__(self,n_clients=100,n_classes=10,seed=0,*,histograms,weighting='equal',exploration=10.,floor=1e-20):
        super().__init__(n_clients,n_classes,seed)
        h=np.asarray(histograms,dtype=float).copy()
        if h.shape!=(n_clients,n_classes) or not np.isfinite(h).all() or (h<0).any() or (h.sum(1)<=0).any():
            raise ValueError('Invalid histograms')
        if weighting not in ('equal','sample') or not np.isfinite(exploration) or exploration<0 or not np.isfinite(floor) or not 0<floor<=1:
            raise ValueError('Invalid Fed-CBS parameters')
        self.v=h/h.sum(1,keepdims=True) if weighting=='equal' else h
        self.exploration=exploration; self.floor=floor
        self.times=np.ones(n_clients,dtype=np.int64)

    def probabilities(self,t,cand,chosen):
        # Previous-cohort terms in conditional probabilities are constant across
        # candidates and cancel on normalization. Use log weights for stability.
        total=self.v[cand]+(self.v[chosen].sum(0) if len(chosen) else 0.)
        p=total/total.sum(1,keepdims=True)
        q=np.maximum(((p-1/self.n_classes)**2).sum(1),self.floor)
        logw=-(len(chosen)+1)*np.log(q)  # beta_m=m
        if not len(chosen) and t>0 and self.exploration>0:
            exp=self.exploration*np.sqrt(3*np.log(t+1)/(2*self.times[cand]))
            logw=np.logaddexp(logw,np.log(exp))
        w=np.exp(logw-logw.max())
        return w/w.sum()

    def select(self,t,cand,K):
        cand,k=self._request(t,cand,K); chosen=[]
        for _ in range(k):
            p=self.probabilities(t,cand,chosen)
            j=int(self.rng.choice(len(cand),p=p)); chosen.append(int(cand[j]))
            cand=np.delete(cand,j)
        return np.asarray(chosen,dtype=np.int64)

    def observe(self,t,selected,hists):
        self.times[self._ids(selected)]+=1
