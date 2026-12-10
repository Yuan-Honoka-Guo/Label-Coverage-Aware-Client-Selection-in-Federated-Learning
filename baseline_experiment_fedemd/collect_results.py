"""Validate and combine old five baselines and calibrated FedEMD without mixing old FedEMD."""
import argparse, itertools, json, math, statistics as st, subprocess, sys, zipfile
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
from run_baselines import PROTOCOL, source_hash, method_params, safe_output
from run_experiments import CORE
from compare_baselines import load, write_csv, KEYS, METRICS, number
from workflow import ROOT, OLD, FIVE, read_lock
from calibrate_fedemd import DATASETS
from aligned_inputs import team_data

def old_hash(old):
    # Trainer, input loader and selectors must be byte-for-byte equivalent after newline normalization.
    for p in [ROOT/'baseline_training.py',ROOT/'aligned_inputs.py',*sorted((ROOT/'methods').glob('*.py'))]:
        q=old/p.relative_to(ROOT)
        if p.read_text(encoding='utf-8')!=q.read_text(encoding='utf-8'): raise ValueError(f'Old and calibrated training/selector source differ: {q}')
    return subprocess.check_output([sys.executable,'-c','from run_baselines import source_hash; print(source_hash())'],cwd=old,text=True).strip()

def collect(datasets,focus,lock,root=ROOT,old=OLD):
    old_digest=old_hash(old); new_digest=source_hash(); rows=[]; paths=[]
    refs={d:team_data().validate_inputs(d) for d in datasets}
    if any(refs[d]!=lock['reference_sha256'][d] for d in datasets): raise ValueError('Reference mismatch')
    for d,split,k,avail,seed,m in itertools.product(datasets,('rare_h05',) if focus else CORE,(3,) if focus else (3,5),('always','rare_low'),(0,1,2),(*FIVE,'fed_emd')):
        is_emd=m=='fed_emd'; prefix=Path(f'runs_fedemd_{d}' if is_emd else f'runs_extended_{d}')
        if d!='cifar10': prefix/=d
        splitname=f'{split}_seed{seed}'; prefix=prefix/splitname/avail/f'K{k}'/m
        path=(root if is_emd else old)/prefix/'config.json'
        if not path.is_file(): raise FileNotFoundError(f'Missing expected result: {path}')
        c=json.loads(path.read_text(encoding='utf-8'))
        req=dict(dataset=d,split=splitname,K=k,avail=avail,sim_seed=seed,method=m,rounds=500,local_steps=10,batch_size=50,lr=.01,eval_every=5,eval_set='test',target=None,selection_only=False,protocol=PROTOCOL,source_sha256=new_digest if is_emd else old_digest,reference_sha256=refs[d],method_params=method_params(m,SimpleNamespace(K=k,emd_beta=lock['beta']),100),model='cnn_32_64_128_fc128',backend='eager',eval_batch_size=500,deterministic=True,optimizer='SGD no momentum',aggregation='equal client weight',selector_rng='RandomState([seed,101])',batch_sampling='RandomState([seed,202,t,cid]); shuffled cycles',log_schema=4)
        diff=[key for key,val in req.items() if c.get(key)!=val]
        if diff: raise ValueError(f'{path}: config mismatch: {diff}')
        row=load(path)
        if row is None or row['exposure_source']!='logged_aligned' or not number(row['rare_sgd_share']): raise ValueError(f'{path}: missing actual exposure')
        with (path.parent/'rounds.jsonl').open(encoding='utf-8') as f:
            for line in f:
                r=json.loads(line); ids=r['selected']; exposure=r['sgd_label_counts']
                if len(ids)!=min(k,r['n_available']) or len(ids)!=len(set(ids)) or any(not 0<=i<100 for i in ids) or len(exposure)!=10 or any(v<0 for v in exposure) or sum(exposure)!=len(ids)*500: raise ValueError(f'{path}: invalid selection/exposure')
                if m=='fed_budget' and len(r['fed_budget_feedback'])!=len(ids): raise ValueError(f'{path}: missing feedback')
        rows.append(row); paths.append((path.parent,Path(root.name if is_emd else old.name)/prefix))
    return rows,paths

def summarize(rows):
    groups=defaultdict(list)
    for r in rows: groups[tuple(r[k] for k in KEYS)].append(r)
    summaries=[]
    for key,group in sorted(groups.items(),key=lambda x:str(x[0])):
        seeds=sorted(r['seed'] for r in group)
        if seeds!=[0,1,2]: raise ValueError(f'Invalid seed group {key}')
        s=dict(zip(KEYS,key)); s.update(n_seeds=3,seeds='0,1,2',status='ok')
        for m in METRICS:
            vals=[r[m] for r in group if number(r[m])]; s[m+'_n']=len(vals); s[m+'_mean']=st.mean(vals) if vals else None; s[m+'_std']=st.stdev(vals) if len(vals)>1 else None
        summaries.append(s)
    return summaries

def focus_md(summaries,team,lock):
    lines=['# Focus experiment results — calibrated FedEMD','',f"FedEMD beta = {lock['beta']}; old beta=0.009 excluded. Other five baselines unchanged. 500 rounds, seeds 0, 1, 2; accuracy = last 10 evaluations, mean ± sample SD. Team values reproduced as reported (rounded).",'','FedEMD is a categorical-distance adaptation; beta selected by CPU-only calibration, not test accuracy.','']
    source={}
    for line in team.read_text(encoding='utf-8-sig').splitlines():
        if not line.startswith('|'): continue
        c=[x.strip() for x in line.strip('|').split('|')]
        if len(c)==10 and c[0] in DATASETS:
            key=tuple(c[:3]);
            if key in source: raise ValueError('Duplicate team summary row')
            source[key]=c[3:]
    methods=('random','coverage_greedy','class_balance_oracle','ours W=10')
    if set(source)!=set(itertools.product(DATASETS,('always','rare_low'),methods)): raise ValueError('Unexpected team summary format: need original 16-row SUMMARY.md')
    for d,av in itertools.product(DATASETS,('always','rare_low')):
        lines += [f'## {d} / {av} — rare_h05, K=3','','| Method | Seeds | Mean (%) | Rare (%) | Worst (%) | Labels/Round | Rare Presence | Rare Max Gap |','|---|---:|---:|---:|---:|---:|---:|---:|']
        def add(m,v): lines.append('| '+' | '.join([m,*v])+' |')
        for m in methods[:-1]: add(m,source[d,av,m])
        group=[s for s in summaries if s['dataset']==d and s['avail']==av and s['split']=='rare_h05' and s['K']==3]
        if len(group)!=6: raise ValueError('Missing six focus methods')
        for s in group:
            def acc(m): return f'{s[m+"_mean"]*100:.2f} ± {s[m+"_std"]*100:.2f}'
            add(s['method'],['3',*[acc(m) for m in ('final_mean_acc','final_rare_acc','final_worst_acc')],f'{s["labels_per_round_mean"]:.2f}',f'{s["rare_presence_rate_mean"]*100:.1f}%',f'{s["rare_max_gap_mean"]:.1f}'])
        add(methods[-1],source[d,av,methods[-1]]); lines.append('')
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--dataset',choices=[*DATASETS,'both'],default='both'); p.add_argument('--focus',action='store_true'); p.add_argument('--lock',type=Path,default=ROOT/'calibration'/'beta_lock.json'); p.add_argument('--out',type=Path); p.add_argument('--team-summary',type=Path); p.add_argument('--zip',type=Path); a=p.parse_args()
    if a.team_summary and (a.dataset!='both' or not a.focus): p.error('--team-summary requires --dataset both --focus')
    if a.zip and a.dataset=='both': p.error('--zip requires one dataset')
    lock=read_lock(a.lock); datasets=DATASETS if a.dataset=='both' else (a.dataset,); rows,paths=collect(datasets,a.focus,lock); sums=summarize(rows)
    out=safe_output(a.out,'baseline_comparison_calibrated_focus' if a.focus else 'baseline_comparison_calibrated'); out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'per_run.csv',rows,[*KEYS,'seed','path','exposure_source',*METRICS]); write_csv(out/'mean_std.csv',sums,[*KEYS,'n_seeds','seeds','status',*(m+x for m in METRICS for x in ('_n','_mean','_std'))]); (out/'warnings.txt').write_text('',encoding='utf-8')
    if a.team_summary: (out/'SUMMARY_MERGED_CALIBRATED.md').write_text(focus_md(sums,a.team_summary,lock),encoding='utf-8')
    if a.zip:
        dest=safe_output(a.zip,'results.zip'); dest.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for folder,prefix in paths:
                for name in ('config.json','rounds.jsonl','eval.jsonl','summary.json','accuracy_vs_staleness.png','periodic_rare_accuracy.png'):
                    if (folder/name).is_file(): z.write(folder/name,(prefix/name).as_posix())
            z.writestr('manifest.json',json.dumps(dict(beta=lock['beta'],dataset=a.dataset,focus=a.focus,runs=len(rows),reference_sha256=lock['reference_sha256'],source_sha256=lock['source_sha256'],old_source_sha256=old_hash(OLD)),indent=2))
    print(f'{len(rows)} validated runs; {len(sums)} groups; 0 warnings: {out}')
if __name__=='__main__': main()
