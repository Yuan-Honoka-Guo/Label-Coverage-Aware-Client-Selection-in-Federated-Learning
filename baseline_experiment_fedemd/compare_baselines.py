"""Read V1/V2 baseline logs, export per-run and across-seed CSVs. No training."""
import argparse
import csv
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

METHODS = ('random','rbcs_f','coverage_greedy','size_prop','fed_cbs','rpow_d','fed_emd','fed_budget','fed_cbs_sample')
METRICS = ('final_mean_acc','final_rare_acc','final_worst_acc','rare_presence_rate',
           'rare_norm_presence','labels_per_round','rare_max_gap','rare_p95_gap',
           'rare_sgd_share','max_client_share','rare_holder_share','wall_seconds')
PROTOCOL = ('rounds','local_steps','batch_size','lr','eval_every','eval_set','model','optimizer','aggregation','protocol','backend','batch_sampling','selector_rng','source_sha256','reference_sha256')
KEYS = ('dataset','split','K','avail',*PROTOCOL,'method','method_params')

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def number(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def rare_reduce(values, ids, total=False):
    if not ids or not isinstance(values,list) or max(ids)>=len(values): return None
    vals=[values[i] for i in ids]
    if not all(map(number,vals)): return None
    return sum(vals) if total else st.mean(vals)

def load(cfg_path):
    c=read(cfg_path); d=cfg_path.parent
    if c.get('selection_only') or c.get('eval_set','test')!='test' or c.get('method') not in METHODS: return None
    s=read(d/'summary.json')
    # Verify round and evaluation coverage; exclude incomplete runs.
    for filename,key,expected in [('rounds.jsonl','t',list(range(c['rounds']))),('eval.jsonl','r',list(range(c['eval_every'],c['rounds']+1,c['eval_every'])))]:
        with (d/filename).open(encoding='utf-8') as f:
            got=[json.loads(line)[key] for line in f if line.strip()]
        if got!=expected: raise ValueError(f'incomplete or unordered {filename}')
    if not number(s.get('final_mean_acc')): raise ValueError('missing final accuracy')
    row={k:c.get(k) for k in KEYS}; row['split']=re.sub(r'_seed\d+$','',c['split'])
    row['method_params']=json.dumps(c.get('method_params',{}),sort_keys=True)
    row['seed']=c['sim_seed']; row['path']=str(d)
    ids=sorted(int(i) for i in s.get('discovery_round',{}))
    row.update({k:s.get(k) for k in METRICS})
    row['rare_norm_presence']=rare_reduce(s.get('norm_presence'),ids)
    row['rare_p95_gap']=rare_reduce(s.get('p95_gap'),ids)
    share=s.get('sgd_label_share'); source='logged_aligned' if share is not None else 'missing'
    side=d/'exposure_backfill.json'
    if share is None and side.is_file():
        share=read(side)['summary'].get('sgd_label_share')
        if share is not None: source='reconstructed_v1'
    row['rare_sgd_share']=rare_reduce(share,ids,total=True)
    row['exposure_source']=source
    return row

def write_csv(path,rows,fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roots',nargs='+',type=Path,default=[Path('runs_extended_cifar10'),Path('runs_extended_fashion_mnist')])
    p.add_argument('--out',type=Path,default=Path('baseline_comparison_extended'))
    p.add_argument('--split',default='rare_h05'); p.add_argument('--K',type=int,default=3); p.add_argument('--avail',default='always')
    a=p.parse_args()
    from run_baselines import safe_output
    a.out=safe_output(a.out,'baseline_comparison_extended')
    rows=[]; issues=[]; groups=defaultdict(list); seen=set()
    for root in a.roots:
        if not root.is_dir(): issues.append(f'Missing root: {root}'); continue
        for path in sorted(root.rglob('config.json')):
            if path.resolve() in seen: continue
            seen.add(path.resolve())
            try:
                row=load(path)
                if row is not None: rows.append(row)
            except (ValueError,KeyError,TypeError,OSError) as e: issues.append(f'{path.parent}: {e}')
    for r in rows: groups[tuple(r[k] for k in KEYS)].append(r)
    summaries=[]
    for key,group in sorted(groups.items(),key=lambda x:str(x[0])):
        seeds=[r['seed'] for r in group]; s=dict(zip(KEYS,key)); s.update(n_seeds=len(set(seeds)),seeds=','.join(map(str,sorted(seeds))),status='ok')
        if len(seeds)!=len(set(seeds)):
            s['status']='duplicate_seed'; issues.append(f'Duplicate seed: {key}; aggregation suppressed')
        elif set(seeds)!={0,1,2}: s['status']='seed_set_not_0_1_2'; issues.append(f'Nonstandard seed set: {key}: {seeds}')
        for m in METRICS:
            vals=[r[m] for r in group if number(r[m])] if s['status']!='duplicate_seed' else []
            s[m+'_n']=len(vals); s[m+'_mean']=st.mean(vals) if vals else None; s[m+'_std']=st.stdev(vals) if len(vals)>1 else None
        summaries.append(s)
    a.out.mkdir(parents=True,exist_ok=True)
    write_csv(a.out/'per_run.csv',rows,[*KEYS,'seed','path','exposure_source',*METRICS])
    write_csv(a.out/'mean_std.csv',summaries,[*KEYS,'n_seeds','seeds','status',*(m+x for m in METRICS for x in ('_n','_mean','_std'))])
    (a.out/'warnings.txt').write_text('\n'.join(issues)+'\n',encoding='utf-8')
    print(f'{len(rows)} GPU runs; {len(summaries)} method/config groups; {len(issues)} warnings. Output: {a.out}')
    def fmt(s,m,scale=1):
        v=s[m+'_mean']; sd=s[m+'_std']; return 'N/A' if v is None else f'{v*scale:.2f} +/- {sd*scale:.2f}' if sd is not None else f'{v*scale:.2f} (n=1)'
    focus=[s for s in summaries if s['split']==a.split and s['K']==a.K and s['avail']==a.avail and s['rounds']==500]
    for dataset in sorted({s['dataset'] for s in focus}):
        print(f'\n{dataset} | {a.split} | K={a.K} | {a.avail}')
        print(f'{"Method":20} {"Mean acc %":20} {"Rare acc %":20} {"Worst acc %":20} {"Presence %":20} {"Max gap":20}')
        for s in sorted((s for s in focus if s['dataset']==dataset),key=lambda s:METHODS.index(s['method'])):
            print(f'{s["method"]:20} '+ ' '.join(f'{fmt(s,m,scale):20}' for m,scale in [('final_mean_acc',100),('final_rare_acc',100),('final_worst_acc',100),('rare_presence_rate',100),('rare_max_gap',1)])+f'  [{s["status"]}]')
    if not focus: print('No matching 500-round runs for console view; see CSVs.')
    if any(r['exposure_source']=='missing' for r in rows): print('Some runs have no actual SGD exposure; blanks are not zeros.')
    if not rows: raise SystemExit('No completed GPU runs found. Check roots and warnings.txt.')

if __name__=='__main__': main()
