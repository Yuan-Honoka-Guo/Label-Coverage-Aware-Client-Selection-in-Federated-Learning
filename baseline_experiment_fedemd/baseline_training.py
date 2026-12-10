"""Optional standalone PyTorch simulator using the team's fixed-step equal-weight protocol."""
import copy
import hashlib
import math
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn


def load_images(dataset,root,clients,counts,val,eval_set):
    from aligned_inputs import load_verified_images
    x,y,tx,ty=load_verified_images(dataset,root)
    if eval_set=='val': tx,ty=x[val],y[val]
    flat=np.concatenate(clients)
    if not np.array_equal(np.sort(np.r_[flat,val]),np.arange(len(y))): raise ValueError('Client/validation partition mismatch')
    if not np.array_equal(np.stack([np.bincount(y[idx],minlength=10) for idx in clients]),counts): raise ValueError('Raw labels do not match fixed client histograms')
    return tuple(torch.from_numpy(np.array(a,dtype=d,copy=True)) for a,d in [(x,np.uint8),(y,np.int64),(tx,np.uint8),(ty,np.int64)])


class DeterministicPool4(nn.Module):
    """Adaptive 4x4 averaging expressed as deterministic separable matmuls.

    PyTorch's CUDA adaptive-average-pool backward is nondeterministic. These
    fixed averaging matrices implement the same bins for 7x7 and 8x8 inputs.
    """
    def __init__(self):
        super().__init__()
        for size in (7, 8):
            weights = torch.zeros(4, size)
            for i in range(4):
                start, end = math.floor(i * size / 4), math.ceil((i + 1) * size / 4)
                weights[i, start:end] = 1 / (end - start)
            self.register_buffer("weights%d" % size, weights, persistent=False)

    def forward(self, x):
        weights = getattr(self, "weights%d" % x.shape[-1])
        return torch.matmul(torch.matmul(weights, x), weights.t())


class SmallCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), DeterministicPool4(),
            nn.Flatten(), nn.Linear(2048, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.layers(x)


CNN = SmallCNN

def batch_indices(client_indices, seed, t, client, steps, batch_size):
    rng = np.random.RandomState([seed, 202, t, int(client)])
    pieces, remaining = [], steps * batch_size
    while remaining:
        permutation = rng.permutation(client_indices)
        piece = permutation[:remaining]
        if not len(piece):
            raise ValueError("Empty client")
        pieces.append(piece)
        remaining -= len(piece)
    return np.concatenate(pieces).reshape(steps, batch_size)


def state_hash(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def validation_probes(labels, clients, val_indices, seed, size=50):
    """Fixed class-matched held-out probes, independent of batch RNG and test set.
    Validation examples may be shared across probes, never used for SGD.
    """
    labels=np.asarray(labels); val=np.asarray(val_indices,dtype=np.int64)
    if np.intersect1d(np.concatenate(clients),val).size: raise ValueError('Probe/SGD overlap')
    pools=[val[labels[val]==c] for c in range(10)]
    probes=[]
    for cid,idx in enumerate(clients):
        rng=np.random.RandomState([seed,303,cid])
        target=rng.choice(labels[idx],size=size,replace=True)
        if any(not len(pools[c]) for c in target): raise ValueError('Missing probe validation class')
        probes.append(np.asarray([rng.choice(pools[c]) for c in target],dtype=np.int64))
    return probes


class Trainer:
    def __init__(self,data,clients,args):
        self.args=args; self.clients=clients
        device='cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device
        if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA not available: check PyTorch installation and driver')
        self.device=torch.device(device)
        torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        if device=='cuda': torch.cuda.manual_seed_all(args.seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        self.x,self.y,self.tx,self.ty=data
        self.y_cpu=self.y.cpu().numpy()
        self.x=self.x.to(self.device).float().div_(255)
        self.y=self.y.to(self.device)
        self.tx=self.tx.to(self.device).float().div_(255)
        self.ty=self.ty.to(self.device)
        self.global_model=CNN(self.x.shape[1]).to(self.device)
        self.initial_state_hash=state_hash(self.global_model)
        self.local_model=copy.deepcopy(self.global_model)
        self.loss=nn.CrossEntropyLoss()
        self.feedback={}
        self.probes=validation_probes(self.y_cpu,clients,args.val_indices,args.seed) if getattr(args,'collect_budget_feedback',False) else None

    @torch.inference_mode()
    def probe_metrics(self,cid):
        ids=torch.as_tensor(self.probes[cid],device=self.device)
        logits=self.local_model(self.x[ids]); y=self.y[ids]
        return float(self.loss(logits,y).item()),float((logits.argmax(1)==y).float().mean().item())

    def round(self,t,selected):
        self.feedback={}
        if not len(selected): return np.zeros(10,dtype=np.int64), {}
        exposure=np.zeros(10,dtype=np.int64); losses={}
        initial=self.global_model.state_dict()
        acc={k:torch.zeros_like(v) for k,v in initial.items()}
        # Match teammate aggregation order exactly.
        for cid in map(int,selected):
            self.local_model.load_state_dict(initial); self.local_model.train()
            if self.probes is not None: before=self.probe_metrics(cid)
            opt=torch.optim.SGD(self.local_model.parameters(),lr=self.args.lr,momentum=0,weight_decay=0,foreach=False)
            loss_sum=torch.zeros((),device=self.device)
            for idx in batch_indices(self.clients[cid],self.args.seed,t,cid,self.args.local_steps,self.args.batch_size):
                exposure+=np.bincount(self.y_cpu[idx],minlength=10)
                ids=torch.as_tensor(idx,device=self.device)
                xb=self.x[ids]; yb=self.y[ids]
                opt.zero_grad(set_to_none=True); loss=self.loss(self.local_model(xb),yb); loss.backward(); opt.step()
                loss_sum+=loss.detach()
            losses[cid]=float(loss_sum.item()/self.args.local_steps)
            if self.probes is not None:
                after=self.probe_metrics(cid)
                self.feedback[cid]=dict(loss_before=before[0],loss_after=after[0],acc_before=before[1],acc_after=after[1])
            for k,v in self.local_model.state_dict().items(): acc[k].add_(v)
        with torch.no_grad():
            for v in acc.values(): v.div_(len(selected))
            self.global_model.load_state_dict(acc)
        return exposure, losses

    @torch.inference_mode()
    def evaluate(self):
        self.global_model.eval()
        parameters=torch.cat([v.detach().reshape(-1) for v in self.global_model.parameters()])
        if not torch.isfinite(parameters).all().item(): raise FloatingPointError('Non-finite model')
        correct=torch.zeros(10,dtype=torch.int64,device=self.device)
        total=torch.bincount(self.ty,minlength=10)
        for i in range(0,len(self.ty),500):
            y=self.ty[i:i+500]; pred=self.global_model(self.tx[i:i+len(y)]).argmax(1)
            correct+=torch.bincount(y[pred==y],minlength=10)
        if not (total>0).all().item(): raise ValueError('Evaluation set must contain all ten classes')
        return (correct.double()/total).cpu().numpy()
