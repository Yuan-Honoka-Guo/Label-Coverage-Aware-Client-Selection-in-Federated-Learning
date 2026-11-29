"""FedBudget (Applied Sciences 2026), equal-cost fixed-K adaptation."""
from collections import deque
import numpy as np
from .base import Selector

# Paper defines the factors, but main text does not give numeric lambdas/window.
# These explicit, conservative project defaults are not claimed as author defaults.
DEFAULTS=dict(lambda_u=1.0,lambda_s=1.0,lambda_f=.5,history_window=5,epsilon=1e-8)

class FedBudgetSelector(Selector):
    def __init__(self,n_clients=100,n_classes=10,seed=0):
        super().__init__(n_clients,n_classes,seed)
        self.utility=np.zeros(n_clients,dtype=float)
        self.times=np.zeros(n_clients,dtype=np.int64)
        self.last=np.full(n_clients,-1,dtype=np.int64)
        self.history=[deque(maxlen=DEFAULTS['history_window']) for _ in range(n_clients)]

    def scores(self,t):
        d=DEFAULTS; pos=self.utility[self.utility>0]
        median=float(np.median(pos)) if pos.size else 0.
        U=1+d['lambda_u']*np.minimum(self.utility/(median+d['epsilon']),2.)
        S=1/(1+d['lambda_s']*np.array([np.std(h) if len(h)>1 else 0. for h in self.history]))
        F=1+d['lambda_f']*np.minimum(np.maximum(t-self.last,0)/5.,1.)
        return U*S*F/((1+d['epsilon'])*np.sqrt(1+self.times))

    def select(self,t,cand,K):
        cand,k=self._request(t,cand,K)
        if not k: return np.empty(0,dtype=np.int64)
        # Budgeted exploration: at most one unseen slot, then score the rest.
        # If known clients cannot fill budget, fill with further unseen clients.
        unknown=cand[self.times[cand]==0]
        chosen=self._sample(unknown,1).tolist() if len(unknown) else []
        known=cand[self.times[cand]>0]
        known=self.rng.permutation(known)
        ranked=known[np.argsort(-self.scores(t)[known],kind='stable')]
        chosen+=ranked[:k-len(chosen)].tolist()
        if len(chosen)<k:
            remaining=np.setdiff1d(unknown,chosen)
            chosen+=self._sample(remaining,k-len(chosen)).tolist()
        return np.asarray(chosen,dtype=np.int64)

    def observe_feedback(self,t,selected,feedback):
        ids=self._ids(selected)
        if set(map(int,ids))!=set(feedback): raise ValueError('Missing FedBudget feedback')
        if np.any(self.last[ids]>=t): raise ValueError('Duplicate or out-of-order feedback')
        rewards=[]
        for cid in ids:
            f=feedback[int(cid)]; vals=np.array([f[k] for k in ('loss_before','loss_after','acc_before','acc_after')],float)
            if not np.isfinite(vals).all() or (vals[:2]<0).any() or (vals[2:]<0).any() or (vals[2:]>1).any(): raise ValueError('Invalid FedBudget feedback')
            rewards.append(.7*max(0.,vals[0]-vals[1])+.3*max(0.,vals[3]-vals[2]))
        for cid,r in zip(ids,rewards):
            self.utility[cid]=.6*self.utility[cid]+.4*r
            self.history[cid].append(float(r)); self.times[cid]+=1; self.last[cid]=t

    def observe(self,t,selected,hists):
        # No label histogram used by FedBudget; feedback is supplied separately.
        pass
