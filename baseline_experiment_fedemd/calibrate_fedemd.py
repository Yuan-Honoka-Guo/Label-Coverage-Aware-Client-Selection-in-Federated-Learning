"""CPU-only preregistered FedEMD beta calibration; no images, model, or test labels."""
import argparse, csv, hashlib, itertools, json, math
from pathlib import Path
import numpy as np
from aligned_inputs import team_data
from methods.fed_emd import FedEMDSelector
from run_baselines import source_hash, coverage_summary, safe_output
from run_experiments import CORE

BETAS=(.0001,.0009,.0018,.0036,.008,.009,.01)
DATASETS=('cifar10','fashion_mnist')
POLICY='rare-holder-first-draw-rms-relative-to-online-uniform-v1'

def script_hash():
    return hashlib.sha256(Path(__file__).read_text(encoding='utf-8').encode()).hexdigest()

def simulate(counts,rare,trace,K,beta,seed):
    n,c=counts.shape
    holders=(counts[:,rare]>0).any(1)
    if not holders.any(): raise ValueError('No rare holders')
    a=FedEMDSelector(n,c,seed,histograms=counts,beta=beta)
    present=np.zeros((len(trace),c),bool); picks=np.zeros(n,int)
    p_sum=np.zeros(n); uniform_sum=np.zeros(n); exposure=np.zeros(c); tail=np.zeros(n); tail_uniform=np.zeros(n)
    for t,row in enumerate(trace):
        online=np.flatnonzero(row)
        if not len(online): continue
        logits=a.scores(t)[online]; p=np.exp(logits-logits.max()); p/=p.sum()
        p_sum[online]+=p; uniform_sum[online]+=1/len(online)
        if t>=len(trace)-50: tail[online]+=p; tail_uniform[online]+=1/len(online)
        ids=a.select(t,online,K); picks[ids]+=1; present[t]=(counts[ids].sum(0)>0)
        exposure+=(counts[ids]/counts[ids].sum(1,keepdims=True)).sum(0)
        a.observe(t,ids,counts[ids])
    eligible=holders & (uniform_sum>0)
    if not eligible.any(): raise ValueError('No reachable rare holders')
    rel=p_sum[eligible]/uniform_sum[eligible]-1
    cov=coverage_summary(present,trace.astype(int)@(counts>0).astype(int)>0,picks,rare,np.where(holders,0,-1))
    return dict(relative_mse=float(np.mean(rel**2)),rare_probability=float(p_sum[holders].sum()/len(trace)),uniform_rare_probability=float(uniform_sum[holders].sum()/len(trace)),tail_rare_probability=float(tail[holders].sum()/min(50,len(trace))),tail_uniform_rare_probability=float(tail_uniform[holders].sum()/min(50,len(trace))),rare_presence=cov['rare_presence_rate'],rare_max_gap=cov['rare_max_gap'],labels_per_round=cov['labels_per_round'],expected_rare_sgd_share=float(exposure[rare].sum()/exposure.sum()),rare_holder_share=cov['rare_holder_share'])

def rank(rows):
    scores=[]
    for beta in BETAS:
        group=[r for r in rows if r['beta']==beta]
        if not group: raise ValueError('Missing beta')
        scores.append(dict(beta=beta,objective=math.sqrt(sum(r['relative_mse'] for r in group)/len(group)),runs=len(group),rare_max_gap=float(np.mean([r['rare_max_gap'] for r in group]))))
    return sorted(scores,key=lambda r:(r['objective'],r['beta']))

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=Path('calibration')); a=p.parse_args()
    out=safe_output(a.out,'calibration'); out.mkdir(parents=True,exist_ok=True)
    if any((out/n).exists() for n in ('beta_lock.json','beta_trials.csv','beta_ranking.csv')): p.error('Calibration output already exists; archive or choose --out')
    data=team_data(); refs={d:data.validate_inputs(d) for d in DATASETS}; rows=[]
    for j,(dataset,split,K,mode,seed) in enumerate(itertools.product(DATASETS,CORE,(3,5),('always','rare_low'),(0,1,2)),1):
        name=f'{split}_seed{seed}'; _,z=data.load_split(dataset,name); trace=data.load_availability(dataset,name,mode)
        if z['counts'].shape!=(100,10) or trace.shape!=(500,100) or trace.dtype!=np.bool_: raise ValueError('Unexpected inputs')
        for beta in BETAS:
            rows.append(dict(dataset=dataset,split=split,K=K,avail=mode,split_seed=seed,selector_seed=1000+seed,beta=beta,**simulate(z['counts'],z['rare_classes'],trace,K,beta,1000+seed)))
        print(f'{j}/120 configurations; {len(rows)}/840 simulations',flush=True)
    assert len(rows)==840
    ranked=rank(rows); write_csv(out/'beta_trials.csv',rows); write_csv(out/'beta_ranking.csv',ranked)
    lock=dict(policy=POLICY,beta=ranked[0]['beta'],candidates=list(BETAS),simulations=len(rows),selector_seed_offset=1000,source_sha256=source_hash(),calibration_sha256=script_hash(),reference_sha256=refs,ranking=ranked,trial_csv_sha256=hashlib.sha256((out/'beta_trials.csv').read_bytes()).hexdigest())
    (out/'beta_lock.json').write_text(json.dumps(lock,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(lock,indent=2))

if __name__=='__main__': main()
