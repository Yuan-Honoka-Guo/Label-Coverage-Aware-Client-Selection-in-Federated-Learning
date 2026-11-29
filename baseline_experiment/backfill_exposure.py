"""Recover exact SGD label exposures for unchanged v1 baseline runs, no training.
Requires original ordered split indices, raw labels and original NumPy sampling behavior.
Writes sidecars; never modifies original logs.
"""
import argparse
import json
from pathlib import Path
import pickle
import numpy as np
from run_baselines import ROOT, exposure_summary, sustained_target
from run_baselines import EXPERIMENT_ROOT
from baseline_training import batch_stream

OLD=('random','rbcs_f','coverage_greedy')

def load_labels(dataset):
    if dataset=='cifar10':
        parts=[]
        for i in range(1,6):
            with (ROOT/'cifar-10-batches-py'/f'data_batch_{i}').open('rb') as f:
                parts.append(np.asarray(pickle.load(f,encoding='bytes')[b'labels'],dtype=np.int64))
        return np.concatenate(parts)
    if dataset=='fashion_mnist':
        from fashion_mnist.make_splits import load_data
        return np.asarray(load_data()[1],dtype=np.int64)
    raise ValueError('Unknown dataset')

def recover(rows, clients, counts, avail, labels, cfg):
    steps=cfg['local_steps']; batch=cfg['batch_size']; seed=cfg['sim_seed']; K=cfg['K']
    if len(rows)!=cfg['rounds'] or avail.shape!=(len(rows),len(clients)): raise ValueError('incomplete logs or trace')
    if not np.array_equal(np.stack([np.bincount(labels[idx],minlength=10) for idx in clients]),counts): raise ValueError('raw labels do not match split')
    total=np.zeros(10,dtype=np.int64); etotal=np.zeros(10,dtype=float); results=[]
    for t,row in enumerate(rows):
        ids=np.asarray(row['selected'],dtype=np.int64)
        if row['t']!=t or row['n_available']!=int(avail[t].sum()) or len(ids)!=min(K,int(avail[t].sum())) or len(np.unique(ids))!=len(ids) or (ids<0).any() or (ids>=len(clients)).any() or not avail[t,ids].all(): raise ValueError(f'invalid round {t}')
        if not np.array_equal(counts[ids].sum(0),row['label_samples']): raise ValueError(f'histogram mismatch round {t}')
        actual=np.zeros(10,dtype=np.int64)
        for cid in ids:
            rng=np.random.RandomState([seed,t,int(cid),77])
            idx=batch_stream(clients[cid],batch,steps,rng).ravel()
            actual+=np.bincount(labels[idx],minlength=10)
        expected=(counts[ids]/counts[ids].sum(1,keepdims=True)).sum(0)*steps*batch
        if actual.sum()!=len(ids)*steps*batch: raise ValueError('exposure total mismatch')
        if row.get('sgd_label_counts') is not None and not np.array_equal(actual,row['sgd_label_counts']): raise ValueError('logged exposure differs from reconstructed exposure')
        total+=actual; etotal+=expected
        results.append(dict(t=t,sgd_label_counts=actual.tolist(),expected_sgd_label_counts=expected.tolist()))
    return results,exposure_summary(total,etotal)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-root',type=Path,default=EXPERIMENT_ROOT/'runs')
    p.add_argument('--confirm-v1',action='store_true',help='Confirm original trainer, original split index ordering and NumPy batch sampling are unchanged')
    p.add_argument('--target',type=float)
    a=p.parse_args()
    if not a.confirm_v1: p.error('Confirm original trainer/splits with --confirm-v1 before reconstructing')
    if a.target is not None and not 0<=a.target<=1: p.error('target must be in [0,1]')
    from make_splits import load_split,load_availability
    cache={}; completed=0
    for path in sorted(a.runs_root.rglob('config.json')):
        cfg=json.loads(path.read_text(encoding='utf-8')); dest=path.parent
        if cfg.get('selection_only') or cfg.get('method') not in OLD or cfg.get('log_schema',1)!=1: continue
        if not (dest/'summary.json').is_file(): print(f'Skip incomplete: {dest}'); continue
        if cfg.get('model')!='CNN 3 conv / 2 linear' or cfg.get('aggregation')!='equal client weight' or cfg.get('optimizer')!='SGD no momentum': raise ValueError(f'Not a known v1 trainer: {dest}')
        dataset=cfg['dataset']; base=ROOT if dataset=='cifar10' else ROOT/'fashion_mnist'
        if dataset not in cache: cache[dataset]=load_labels(dataset)
        split=base/'splits'/f"{cfg['split']}.npz"
        clients,z=load_split(str(split))
        with z: counts=z['counts']; val=z['val_indices']
        if not np.array_equal(np.sort(np.r_[np.concatenate(clients),val]),np.arange(len(cache[dataset]))): raise ValueError('split does not partition raw labels')
        avail=load_availability(str(split),cfg['avail'])[:cfg['rounds']]
        rows=[json.loads(l) for l in (dest/'rounds.jsonl').read_text(encoding='utf-8').splitlines()]
        evals=[json.loads(l) for l in (dest/'eval.jsonl').read_text(encoding='utf-8').splitlines()]
        if [v['r'] for v in evals]!=list(range(cfg['eval_every'],cfg['rounds']+1,cfg['eval_every'])): raise ValueError('incomplete evals')
        target=a.target if a.target is not None else cfg.get('target')
        results,summary=recover(rows,clients,counts,avail,cache[dataset],cfg)
        summary.update(provenance='reconstructed_v1_deterministic_batches_not_observed',target=target,rounds_to_target=sustained_target(evals,target),rounds_to_target_definition='10-evaluation moving average stays >= target through final evaluation',numpy_version=np.__version__)
        # One JSON sidecar is atomic and includes both summary and per-round counts.
        side=dest/'exposure_backfill.json'
        payload=dict(summary=summary,rounds=results)
        if side.exists():
            if json.loads(side.read_text(encoding='utf-8'))!=payload: raise RuntimeError(f'Existing sidecar differs: {side}; archive manually')
            print(f'Skip identical {side}'); continue
        temp=side.with_suffix('.tmp'); temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8'); temp.replace(side)
        completed+=1; print(f'Backfilled {dest}',flush=True)
    print(f'New sidecars: {completed}')

if __name__=='__main__': main()
