import hashlib, itertools, json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from calibrate_fedemd import BETAS, DATASETS, POLICY, simulate, rank, script_hash, write_csv
from run_experiments import CORE
from run_baselines import source_hash, method_params, selector_kwargs
from workflow import read_lock, launch, OLD
from collect_results import old_hash

class CalibrationTests(unittest.TestCase):
    def test_explicit_beta_and_other_params(self):
        a=SimpleNamespace(K=3,emd_beta=.0009)
        self.assertEqual(selector_kwargs('fed_emd',None,a)['beta'],.0009)
        self.assertEqual(method_params('fed_emd',a,100)['beta'],.0009)
        self.assertEqual(method_params('rbcs_f',a,100),method_params('rbcs_f',SimpleNamespace(K=3),100))
    def test_simulation_deterministic_uniform_case(self):
        h=np.ones((100,10),int); trace=np.ones((500,100),bool); trace[::2,0]=False
        a=simulate(h,np.array([0,1]),trace,3,.009,1000)
        self.assertLess(a['relative_mse'],1e-20)
        self.assertAlmostEqual(a['expected_rare_sgd_share'],.2)
        self.assertEqual(a,simulate(h,np.array([0,1]),trace,3,.009,1000))
    def test_lock_validation_and_tamper(self):
        rows=[dict(dataset=d,split=s,K=k,avail=a,split_seed=i,selector_seed=1000+i,beta=b,relative_mse=(b-.0009)**2,rare_max_gap=40.) for d,s,k,a,i,b in itertools.product(DATASETS,CORE,(3,5),('always','rare_low'),(0,1,2),BETAS)]
        ranked=rank(rows)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); write_csv(p/'beta_trials.csv',rows)
            lock=dict(policy=POLICY,beta=ranked[0]['beta'],candidates=list(BETAS),simulations=840,source_sha256=source_hash(),calibration_sha256=script_hash(),ranking=ranked,trial_csv_sha256=hashlib.sha256((p/'beta_trials.csv').read_bytes()).hexdigest())
            path=p/'beta_lock.json';path.write_text(json.dumps(lock))
            self.assertEqual(read_lock(path,False)['beta'],.0009)
            lock['beta']=.009;path.write_text(json.dumps(lock))
            with self.assertRaises(ValueError): read_lock(path,False)
    def test_launch_passes_beta_only_to_calibrated(self):
        with patch('workflow.subprocess.run') as run:
            launch(OLD,'cifar10',('rbcs_f',),'runs_extended_cifar10',False)
            self.assertNotIn('--emd-beta',run.call_args.args[0])
            launch(OLD,'cifar10',('fed_emd',),'runs_fedemd_cifar10',True,.0009)
            self.assertEqual(run.call_args.args[0][-2:],['--emd-beta','0.0009'])
    def test_original_hash(self):
        if not OLD.is_dir(): self.skipTest('Original extended folder absent')
        self.assertEqual(len(old_hash(OLD)),64)
