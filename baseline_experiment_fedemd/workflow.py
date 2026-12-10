"""Run locked FedEMD focus first; then the complete grid with the old five unchanged."""
import argparse, csv, hashlib, itertools, json, subprocess, sys
from pathlib import Path
from calibrate_fedemd import BETAS, POLICY, script_hash, DATASETS, rank
from run_experiments import CORE
from run_baselines import source_hash
from aligned_inputs import team_data
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'baseline_experiment_extended'
FIVE=('rbcs_f','size_prop','fed_cbs','rpow_d','fed_budget')

def read_lock(path,verify_inputs=True):
    path=Path(path); lock=json.loads(path.read_text(encoding='utf-8'))
    if lock['policy']!=POLICY or lock['simulations']!=840 or lock['candidates']!=list(BETAS) or lock['beta'] not in BETAS or lock['source_sha256']!=source_hash() or lock['calibration_sha256']!=script_hash(): raise ValueError('Incompatible beta lock')
    if lock['ranking'][0]['beta']!=lock['beta']: raise ValueError('Lock ranking mismatch')
    # CSV is part of the published calibration record, not optional.
    if hashlib.sha256((path.parent/'beta_trials.csv').read_bytes()).hexdigest()!=lock['trial_csv_sha256']: raise ValueError('Calibration CSV checksum mismatch')
    with (path.parent/'beta_trials.csv').open(encoding='utf-8-sig',newline='') as f:
        trials=list(csv.DictReader(f))
    expected=set(itertools.product(DATASETS,CORE,(3,5),('always','rare_low'),(0,1,2),BETAS))
    actual={(r['dataset'],r['split'],int(r['K']),r['avail'],int(r['split_seed']),float(r['beta'])) for r in trials}
    if len(trials)!=840 or actual!=expected or any(int(r['selector_seed'])!=1000+int(r['split_seed']) for r in trials): raise ValueError('Calibration grid mismatch')
    ranked=rank([dict(beta=float(r['beta']),relative_mse=float(r['relative_mse']),rare_max_gap=float(r['rare_max_gap'])) for r in trials])
    if ranked!=lock['ranking']: raise ValueError('Calibration ranking differs from trials')
    if verify_inputs and lock['reference_sha256']!={d:team_data().validate_inputs(d) for d in DATASETS}: raise ValueError('Input references differ from calibration')
    return lock

def launch(folder,dataset,methods,output,focus,beta=None,dry=False):
    cmd=[sys.executable,'run_experiments.py','--stage','e1','--dataset',dataset,'--methods',*methods,'--device','cuda','--output-root',output]
    if focus: cmd+=['--splits','rare_h05','--budgets','3','--avails','always','rare_low','--seeds','0','1','2']
    if beta is not None: cmd+=['--emd-beta',str(beta)]
    if dry: cmd+=['--dry-run']
    print('Running:',folder,subprocess.list2cmdline(cmd),flush=True); subprocess.run(cmd,cwd=folder,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=['focus','full']); p.add_argument('--dataset',choices=[*DATASETS,'both'],default='both'); p.add_argument('--lock',type=Path,default=ROOT/'calibration'/'beta_lock.json'); p.add_argument('--dry-run',action='store_true'); a=p.parse_args()
    lock=read_lock(a.lock,not a.dry_run); beta=lock['beta']; datasets=DATASETS if a.dataset=='both' else (a.dataset,)
    if a.stage=='full' and not a.dry_run:
        from collect_results import collect
        # Gate requires the local dataset's original five and new focus runs.
        collect(datasets,True,lock,ROOT,OLD)
    for d in datasets:
        if a.stage=='full': launch(OLD,d,FIVE,f'runs_extended_{d}',False,dry=a.dry_run)
        launch(ROOT,d,('fed_emd',),f'runs_fedemd_{d}',a.stage=='focus',beta,a.dry_run)
if __name__=='__main__': main()
