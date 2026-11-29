"""Optional split diagnosis; same SSDI equations as supplied SSDI-official core.py."""
import argparse
import csv
from pathlib import Path
import numpy as np

EXPERIMENT_ROOT = Path(__file__).resolve().parent
ROOT = EXPERIMENT_ROOT.parent


def compute_metrics(counts):
    # Team counts are client x class; official core expects class x client.
    n=np.asarray(counts,dtype=float).T
    if n.ndim!=2 or not np.isfinite(n).all() or (n<0).any(): raise ValueError('invalid count matrix')
    eps=1e-12; C,K=n.shape; total=float(n.sum())
    if total<=eps: return dict(LCD=0.,LDS=0.,SSDI=0.,DSR=0.,missing_rate=1.)
    nk=n.sum(0)+eps; nc=n.sum(1)+eps
    P=n/total; Q=np.outer(nc,nk)/(total**2)
    M=n<=0; W=np.sqrt((total/nc)[:,None]+(total/nk)[None,:]); m=min(C,K)
    vmax=np.sqrt(2*(1-1/m))+eps if m>1 else eps
    lcd=float(np.linalg.norm(W*M*(-Q),ord='fro')/vmax)
    lds=float(np.linalg.norm(W*(~M)*(P-Q),ord='fro')/vmax)
    return dict(LCD=lcd,LDS=lds,SSDI=float(np.sqrt(lcd**2+lds**2)),DSR=float(lcd/(lds+eps)),missing_rate=float(M.mean()))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--dataset',choices=['cifar10','fashion_mnist','both'],default='both'); p.add_argument('--output',type=Path,default=EXPERIMENT_ROOT/'split_diagnostics.csv'); args=p.parse_args()
    rows=[]
    for dataset in ['cifar10','fashion_mnist'] if args.dataset=='both' else [args.dataset]:
        folder=ROOT/'splits' if dataset=='cifar10' else ROOT/'fashion_mnist'/'splits'
        files=sorted(folder.glob('*.npz'))
        if len(files)!=27: raise ValueError(f'Expected 27 fixed splits in {folder}, found {len(files)}')
        for path in files:
            with np.load(path,allow_pickle=False) as z: counts=z['counts']
            if counts.shape!=(100,10): raise ValueError(f'Unexpected counts shape: {path}')
            rows.append(dict(dataset=dataset,split=path.stem,**compute_metrics(counts)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'Wrote {len(rows)} rows to {args.output}')

if __name__=='__main__': main()
