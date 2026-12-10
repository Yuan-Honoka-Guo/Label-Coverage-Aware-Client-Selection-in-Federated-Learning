"""Verify against the teammate source (no data download or GPU required)."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from methods import make_selector
from run_baselines import safe_output, EXPERIMENT_ROOT

TEAM=EXPERIMENT_ROOT.parent/'label_coverage_experiment'/'flsim'

def reference(name):
    path=TEAM/(name+'.py')
    if not path.is_file(): raise unittest.SkipTest('Teammate flsim source is not beside this experiment')
    spec=importlib.util.spec_from_file_location('reference_'+name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

class AlignmentTests(unittest.TestCase):
    def test_output_protection(self):
        with self.assertRaises(ValueError): safe_output(EXPERIMENT_ROOT.parent/'baseline_experiment'/'runs_cifar10','runs_aligned')
        self.assertEqual(safe_output(None,'runs_aligned'),EXPERIMENT_ROOT/'runs_aligned')

    def test_exact_selector_sequences(self):
        ref=reference('selectors')
        rng=np.random.RandomState(92)
        counts=rng.randint(0,5,(100,10))*(rng.rand(100,10)<.18)
        counts[np.arange(100),np.arange(100)%10]+=1
        traces=[np.ones((500,100),bool),rng.rand(500,100)<.15]
        traces[1][0]=False; traces[1][1,:]=False; traces[1][1,0]=True
        for trace in traces:
            for method in ('random','coverage_greedy'):
                for seed in (0,1,2):
                    for k in (3,5):
                        a=make_selector(method,100,10,seed)
                        b=ref.Selector(100,10,seed,k,method,1)
                        for t,row in enumerate(trace):
                            online=np.flatnonzero(row)
                            x=a.select(t,online,k); y=b.select(t,online,k)
                            np.testing.assert_array_equal(x,y)
                            a.observe(t,x,counts[x]); b.observe(t,y,counts[y])

    def test_model_and_eager_update_match_reference(self):
        import torch
        from baseline_training import Trainer, batch_indices, CNN, state_hash
        ref=reference('training')
        torch.set_num_threads(1)
        for channels,size,param_count in ((1,28,356234),(3,32,356810)):
            rng=np.random.RandomState(99)
            x=torch.from_numpy(rng.randint(0,256,(20,channels,size,size),dtype=np.uint8)); y=torch.arange(20)%10
            clients=[np.arange(3),np.arange(3,20)]
            args=SimpleNamespace(device='cpu',seed=2,local_steps=2,batch_size=4,lr=.01)
            a=Trainer((x,y,x,y),clients,args)
            torch.manual_seed(args.seed)
            b=ref.Trainer.__new__(ref.Trainer)
            b.config=dict(sim_seed=args.seed,local_steps=2,batch_size=4,lr=.01,backend='eager',eval_batch_size=500)
            b.device=torch.device('cpu'); b.x=x.float().div_(255); b.y=y; b.tx=b.x; b.ty=y
            b.model=ref.SmallCNN(channels); b.local=copy.deepcopy(b.model); b.optimizer_steps=0
            self.assertEqual(sum(p.numel() for p in CNN(channels).parameters()),param_count)
            self.assertEqual(a.initial_state_hash,ref.state_hash(b.model))
            for t,selected in enumerate(([1,0],[0],[1,0])):
                for cid in selected:
                    np.testing.assert_array_equal(batch_indices(clients[cid],2,t,cid,2,4),ref.batch_indices(clients[cid],2,t,cid,2,4))
                a.round(t,selected); b.train_round(t,selected,clients)
                self.assertEqual(state_hash(a.global_model),ref.state_hash(b.model))
                np.testing.assert_array_equal(a.evaluate(),b.evaluate()['per_class_acc'])
