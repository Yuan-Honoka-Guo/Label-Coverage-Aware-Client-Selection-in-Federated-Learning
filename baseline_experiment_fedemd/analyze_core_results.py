"""Build Table I and matched configuration comparisons from validated core summaries.
Python standard library only. Run collect_results.py --dataset both first.
"""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import mean

DATASETS = ('cifar10', 'fashion_mnist')
SPLITS = ('rare_h20', 'rare_h05', 'rare_h02', 'rare_c1_h10', 'rare_c1_h05')
AVAIL = ('always', 'rare_low')
BUDGETS = (3, 5)
TEAM = ('random', 'class_balance_oracle', 'coverage_greedy', 'ours')
BASE = ('rbcs_f', 'size_prop', 'fed_cbs', 'rpow_d', 'fed_emd', 'fed_budget')
METHODS = TEAM[:-1] + BASE + ('ours',)
NAMES = dict(zip(METHODS, ('Random', 'Class-balance oracle', 'Coverage greedy', 'RBCS-F', 'Size-prop', 'Fed-CBS', 'rpow-d', 'FedEMD', 'FedBudget', 'Ours (W=10)')))
METRICS = ('mean_acc_pct', 'rare_acc_pct', 'presence_pct', 'max_gap_rounds')
GRID = set(itertools.product(DATASETS, SPLITS, BUDGETS, AVAIL))
TABLE = ('cifar10_mean_pct', 'cifar10_rare_pct', 'fmnist_mean_pct', 'fmnist_rare_pct', 'presence_pct', 'max_gap_rounds')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def number(row, col, low=0, high=1):
    value = float(row[col])
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'Invalid {col}: {value}')
    return value


def key(row, team=False):
    return (row['method'], row['dataset'], row['setting' if team else 'split'], int(row['k' if team else 'K']), row['availability' if team else 'avail'])


def check_common(row, team):
    for col, val in [('rounds',500), ('local_steps',10), ('batch_size',50), ('lr',.01), ('n_seeds',3)]:
        if float(row[col]) != val:
            raise ValueError(f'{col} mismatch in {key(row, team)}')
    seeds = json.loads(row['seeds']) if team else [int(x) for x in row['seeds'].split(',')]
    if sorted(seeds) != [0, 1, 2]:
        raise ValueError(f'Seed mismatch in {key(row, team)}')
    if team:
        if row['mode'] != 'train' or int(row['window']) != (10 if row['method']=='ours' else 1):
            raise ValueError('Team mode/window mismatch')
    else:
        for col, val in [('eval_every','5'), ('eval_set','test'), ('model','cnn_32_64_128_fc128'), ('aggregation','equal client weight'), ('optimizer','SGD no momentum'), ('protocol','aligned_cnn_32_64_128_pool4_eager_extended_v1'), ('status','ok')]:
            if row[col] != val:
                raise ValueError(f'{col} mismatch in {key(row)}: {row[col]}')
        if row['method']=='fed_emd' and float(json.loads(row['method_params'])['beta']) != .0001:
            raise ValueError('Only calibrated FedEMD beta=0.0001 is accepted')
        for col in ('final_mean_acc_n','final_rare_acc_n','rare_presence_rate_n','rare_max_gap_n'):
            if int(row[col]) != 3:
                raise ValueError(f'{col} mismatch in {key(row)}')


def index(rows, methods, team):
    result = {}
    expected = {(m,*g) for m in methods for g in GRID}
    for r in rows:
        k = key(r, team)
        if k not in expected or k in result:
            raise ValueError(f'Unexpected or duplicate group: {k}')
        check_common(r, team)
        result[k] = r
    missing = expected - result.keys()
    if missing:
        raise ValueError(f'Missing {len(missing)} groups; first five: {sorted(missing)[:5]}')
    return result


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def build(baseline, accuracy, coverage):
    b = index(read_csv(baseline), BASE, False)
    a = index(read_csv(accuracy), TEAM, True)
    c = index(read_csv(coverage), TEAM, True)
    rows = []
    for m in METHODS:
        for d,s,k,av in sorted(GRID):
            q = (m,d,s,k,av)
            if m in TEAM:
                x,y=a[q],c[q]
                if float(x['n_final_evals_mean']) != 10 or float(x['n_final_evals_std']) != 0:
                    raise ValueError(f'Team final evaluation count mismatch: {q}')
                vals = [100*number(x,'mean_acc_mean'),100*number(x,'rare_acc_mean'),100*number(y,'rare_presence_mean'),number(y,'rare_max_gap_mean',0,500)]
            else:
                x=b[q]
                vals = [100*number(x,'final_mean_acc_mean'),100*number(x,'final_rare_acc_mean'),100*number(x,'rare_presence_rate_mean'),number(x,'rare_max_gap_mean',0,500)]
            rows.append(dict(method=m,dataset=d,split=s,K=k,availability=av,**dict(zip(METRICS,vals))))
    # Provenance consistency within each runner and input reference for each dataset.
    for ms in (tuple(m for m in BASE if m!='fed_emd'), ('fed_emd',)):
        hashes={r['source_sha256'] for q,r in b.items() if q[0] in ms}
        if len(hashes)!=1 or any(len(h)!=64 for h in hashes):
            raise ValueError(f'Inconsistent source hash for {ms}')
    for d in DATASETS:
        refs={r['reference_sha256'] for q,r in b.items() if q[1]==d}
        if len(refs)!=1 or any(len(h)!=64 for h in refs):
            raise ValueError(f'Inconsistent baseline reference hash for {d}')
    return rows


def aggregate(rows):
    out=[]
    for m in METHODS:
        subset=[r for r in rows if r['method']==m]
        if not subset: continue
        values=[]
        for d in DATASETS:
            ds=[r for r in subset if r['dataset']==d]
            values.extend(mean(r[x] for r in ds) if ds else None for x in METRICS[:2])
        values.extend(mean(r[x] for r in subset) for x in METRICS[2:])
        out.append(dict(method=m,**dict(zip(TABLE,values))))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True,type=Path,help='Full calibrated mean_std.csv (240 rows)')
    p.add_argument('--team-accuracy',required=True,type=Path)
    p.add_argument('--team-coverage',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path('core_analysis'))
    args=p.parse_args()
    rows=build(args.baseline,args.team_accuracy,args.team_coverage)
    table=aggregate(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/'table1.csv',table)
    write_csv(args.out/'matched_configurations.csv',rows)
    breakdown=[]
    for factor in ('split','K','availability'):
        for level in sorted({r[factor] for r in rows}):
            for r in aggregate([r for r in rows if r[factor]==level]):
                breakdown.append(dict(factor=factor,level=level,**r))
    write_csv(args.out/'stratified.csv',breakdown)
    best={col:(min if col=='max_gap_rounds' else max)(r[col] for r in table) for col in TABLE}
    lines=['# Table I — Accuracy (%) and rare-label coverage','', '20 configurations per dataset; three seeds per configuration; 40 configurations per method for pooled coverage. Accuracy is the mean of the final 10 evaluations. Bold = best at full precision.', '', '| Method | CIFAR-10 mean | CIFAR-10 rare | FMNIST mean | FMNIST rare | Presence (%) | Max gap (rounds) |','|---|---:|---:|---:|---:|---:|---:|']
    for r in table:
        cells=[]
        for col in TABLE:
            v=r[col]; text=f'{v:.2f}'
            cells.append(f'**{text}**' if math.isclose(v,best[col],rel_tol=0,abs_tol=1e-10) else text)
        lines.append('| '+' | '.join([NAMES[r['method']],*cells])+' |')
    lines+=['','## Ours versus strongest baseline (per metric)','','| Metric | Strongest baseline | Baseline | Ours | Improvement (pp or rounds saved) |','|---|---|---:|---:|---:|']
    ours=next(r for r in table if r['method']=='ours')
    for col in TABLE:
        other=(min if col=='max_gap_rounds' else max)((r for r in table if r['method']!='ours'),key=lambda r:r[col])
        delta=(other[col]-ours[col]) if col=='max_gap_rounds' else (ours[col]-other[col])
        lines.append(f"| {col} | {NAMES[other['method']]} | {other[col]:.2f} | {ours[col]:.2f} | {delta:+.2f} |")
    lines+=['','Positive means better for Ours. A negative value is a disadvantage. These are descriptive comparisons, not statistical significance tests. FedEMD uses calibrated beta=0.0001. Baselines and team use different runner backends; raw-log and cross-team input checks are outside this script.']
    (args.out/'TABLE_I.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('400 validated configuration groups (240 baseline + 160 team); 1200 reported training runs.')
    print('\n'.join(lines)); print(f'\nOutputs: {args.out.resolve()}')

if __name__=='__main__':
    main()
