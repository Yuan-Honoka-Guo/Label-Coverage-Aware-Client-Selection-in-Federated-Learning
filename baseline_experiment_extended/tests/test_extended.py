import unittest
from types import SimpleNamespace
import numpy as np
from methods.fed_emd import FedEMDSelector
from methods.fed_budget import FedBudgetSelector
from run_baselines import TARGET_METHODS, run
from pathlib import Path
import tempfile,json

class ExtendedTests(unittest.TestCase):
    def test_emd_distance_history(self):
        h=np.array([[8,0],[0,2],[1,1]])
        a=FedEMDSelector(3,2,0,histograms=h)
        np.testing.assert_allclose(a.global_distance,[.5,1.5,.5])
        a.observe(0,[1],h[[1]])
        np.testing.assert_array_equal(a.cumulative,[0,2])
        self.assertGreater(a.scores(100)[1],a.scores(100)[0])
        with self.assertRaises(ValueError): a.observe(1,[1],h[[0]])
    def test_budget_feedback(self):
        a=FedBudgetSelector(3,2,0)
        self.assertEqual(len(a.select(0,[],3)),0)
        f={0:dict(loss_before=2.,loss_after=1.,acc_before=.2,acc_after=.7)}
        a.observe_feedback(0,[0],f)
        self.assertAlmostEqual(a.utility[0],.34)
        self.assertEqual(a.times[0],1); self.assertEqual(a.last[0],0)
        with self.assertRaises(ValueError): a.observe_feedback(0,[0],f)
        with self.assertRaises(ValueError): a.observe_feedback(1,[1],{})
        self.assertTrue(set(a.select(1,[0,1,2],2)) & {1,2})
    def test_new_selectors_constraints(self):
        h=np.array([[3,0],[0,4],[2,2],[1,0]])
        for cls,kw in [(FedEMDSelector,dict(histograms=h)),(FedBudgetSelector,{})]:
            a=cls(4,2,2,**kw); b=cls(4,2,2,**kw)
            for t,cand in enumerate([[],[0],[1,2,3],[0,1,2,3]]*125):
                x=a.select(t,cand,2); y=b.select(t,cand,2)
                np.testing.assert_array_equal(x,y); self.assertEqual(len(set(x)),min(2,len(cand))); self.assertTrue(set(x)<=set(cand))
                for sel in (a,b):
                    sel.observe(t,x,h[x])
                    if isinstance(sel,FedBudgetSelector): sel.observe_feedback(t,x,{int(i):dict(loss_before=1.,loss_after=.5,acc_before=.1,acc_after=.3) for i in x})
    def test_probes_and_no_training_change(self):
        import torch
        from baseline_training import Trainer,validation_probes,state_hash
        y=np.tile(np.arange(10),3); x=torch.from_numpy(np.random.RandomState(0).randint(0,256,(30,1,28,28),dtype=np.uint8)); labels=torch.from_numpy(y)
        clients=[np.arange(10),np.arange(10,20)]; val=np.arange(20,30)
        probes=validation_probes(y,clients,val,0)
        self.assertTrue(all(np.isin(p,val).all() for p in probes))
        args=SimpleNamespace(device='cpu',seed=0,local_steps=2,batch_size=3,lr=.01,val_indices=val,collect_budget_feedback=False)
        data=(x,labels,x,labels)
        a=Trainer(data,clients,args); a.round(0,[1,0])
        args.collect_budget_feedback=True
        b=Trainer(data,clients,args); b.round(0,[1,0])
        self.assertEqual(state_hash(a.global_model),state_hash(b.global_model)); self.assertEqual(set(b.feedback),{0,1})
    def test_six_training_logs(self):
        import torch
        for channels,size in [(1,28),(3,32)]:
            y=np.tile(np.arange(10),3); x=torch.from_numpy(np.random.RandomState(0).randint(0,256,(30,channels,size,size),dtype=np.uint8)); labels=torch.from_numpy(y)
            clients=[np.arange(10),np.arange(10,20)]; val=np.arange(20,30); counts=np.ones((2,10),int); rare=np.array([0,1]); avail=np.ones((5,2),bool)
            args=SimpleNamespace(device='cpu',seed=0,local_steps=1,batch_size=2,lr=.01,val_indices=val,selection_only=False,K=2,dataset='cifar10',avail='always',rounds=5,eval_every=5,eval_set='test',target=None,rpow_d=2)
            with tempfile.TemporaryDirectory() as tmp:
                for m in TARGET_METHODS:
                    run(args,m,'synthetic_seed0',Path(tmp),clients,counts,rare,np.zeros(2,int),avail,(x,labels,x,labels))
                    d=Path(tmp)/'synthetic_seed0'/'always'/'K2'/m
                    rows=[json.loads(l) for l in (d/'rounds.jsonl').read_text().splitlines()]
                    self.assertEqual(len(rows),5); self.assertEqual(sum(sum(r['sgd_label_counts']) for r in rows),20)
                    self.assertEqual(rows[0]['fed_budget_feedback'] is not None,m=='fed_budget')
                    self.assertTrue((d/'summary.json').exists())
