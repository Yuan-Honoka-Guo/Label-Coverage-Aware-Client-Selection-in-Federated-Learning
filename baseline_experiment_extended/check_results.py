"""Validate full or focus grid and optionally export one dataset's raw logs."""
import argparse,itertools,json,math,zipfile
from pathlib import Path
from types import SimpleNamespace
from run_baselines import TARGET_METHODS, PROTOCOL, source_hash, method_params, safe_output
from run_experiments import CORE
from compare_baselines import load

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['cifar10','fashion_mnist','both'],required=True)
    p.add_argument('--focus',action='store_true',help='rare_h05 K=3; both availability modes, all seeds')
    p.add_argument('--roots',nargs='+',type=Path,default=[Path('runs_extended_cifar10'),Path('runs_extended_fashion_mnist')])
    p.add_argument('--zip',type=Path,help='Export verified logs; single dataset only')
    a=p.parse_args()
    datasets=['cifar10','fashion_mnist'] if a.dataset=='both' else [a.dataset]
    if a.zip and len(datasets)!=1: p.error('--zip requires one dataset')
    expected=set(itertools.product(datasets,['rare_h05'] if a.focus else CORE,[3] if a.focus else [3,5],['always','rare_low'],[0,1,2],TARGET_METHODS))
    from aligned_inputs import team_data
    refs={d:team_data().validate_inputs(d) for d in datasets}
    digest=source_hash(); found={}; errors=[]; visited=set()
    for root in a.roots:
        for path in sorted(root.rglob('config.json')):
            if path.resolve() in visited: continue
            visited.add(path.resolve())
            c=json.loads(path.read_text(encoding='utf-8'))
            key=(c.get('dataset'),c.get('split','').rsplit('_seed',1)[0],c.get('K'),c.get('avail'),c.get('sim_seed'),c.get('method'))
            if key not in expected: continue
            if key in found: errors.append(f'Duplicate {key}: {path}'); continue
            try:
                if c.get('split')!=f'{key[1]}_seed{key[4]}': raise ValueError('split/seed mismatch')
                args=SimpleNamespace(K=key[2]); params=method_params(key[-1],args,100)
                req=dict(rounds=500,local_steps=10,batch_size=50,lr=.01,eval_every=5,eval_set='test',target=None,selection_only=False,protocol=PROTOCOL,source_sha256=digest,reference_sha256=refs[key[0]],method_params=params,model='cnn_32_64_128_fc128',backend='eager',eval_batch_size=500,deterministic=True,optimizer='SGD no momentum',aggregation='equal client weight',selector_rng='RandomState([seed,101])',batch_sampling='RandomState([seed,202,t,cid]); shuffled cycles',log_schema=4)
                diff=[k for k,v in req.items() if c.get(k)!=v]
                if diff: raise ValueError('protocol mismatch: '+', '.join(diff))
                row=load(path)
                if row is None or row['rare_sgd_share'] is None: raise ValueError('missing metrics or SGD exposure')
                with (path.parent/'rounds.jsonl').open(encoding='utf-8') as f:
                    for line in f:
                        r=json.loads(line); ids=r['selected']; exposure=r['sgd_label_counts']
                        if len(ids)!=min(key[2],r['n_available']) or len(ids)!=len(set(ids)) or any(not 0<=i<100 for i in ids): raise ValueError('invalid selection')
                        if len(exposure)!=10 or any(v<0 for v in exposure) or sum(exposure)!=len(ids)*500: raise ValueError('invalid exposure')
                        if key[-1]=='fed_budget' and len(r['fed_budget_feedback'])!=len(ids): raise ValueError('missing feedback')
                found[key]=path.parent
            except (ValueError,TypeError,KeyError,OSError) as e: errors.append(f'{path}: {e}')
    missing=expected-set(found)
    print(f'Valid runs: {len(found)}/{len(expected)}; groups: {len({k[:4]+k[5:] for k in found})}; errors: {len(errors)}')
    for e in errors: print(e)
    if missing: print('Missing examples:',sorted(missing)[:10])
    if missing or errors: raise SystemExit(1)
    if a.zip:
        dest=safe_output(a.zip,'results.zip'); dest.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for (dataset,split,k,avail,seed,method), folder in sorted(found.items()):
                prefix=Path(f'runs_extended_{dataset}')
                if dataset=='fashion_mnist': prefix=prefix/dataset
                prefix=prefix/f'{split}_seed{seed}'/avail/f'K{k}'/method
                for name in ('config.json','rounds.jsonl','eval.jsonl','summary.json','accuracy_vs_staleness.png','periodic_rare_accuracy.png'):
                    path=folder/name
                    if path.is_file(): z.write(path,(prefix/name).as_posix())
            z.writestr('manifest.json',json.dumps(dict(dataset=datasets[0],focus=a.focus,runs=len(found),source_sha256=digest,reference_sha256=refs),indent=2))
        print('Exported:',dest)
if __name__=='__main__': main()
