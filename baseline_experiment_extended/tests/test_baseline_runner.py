import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
import json
import numpy as np
from run_baselines import gaps, coverage_summary, model_summary, run
from methods import METHODS


class RunnerTests(unittest.TestCase):
    def test_gaps_and_ceiling(self):
        p=np.array([[False,True],[False,True],[True,True],[False,True]])
        np.testing.assert_array_equal(gaps(p[:,0]),[2,1])
        d=coverage_summary(p,np.ones_like(p),np.array([2,2]),np.array([0]),np.array([0,-1]))
        self.assertEqual(d['max_gap'],[2,0]); self.assertEqual(d['discovery_round'],{'0':2})
        self.assertEqual(d['presence_rate'],[.25,1.]); self.assertEqual(d['rare_holder_share'],.5)

    def test_model_summary(self):
        p=np.ones((120,2),dtype=bool)
        d=model_summary([dict(r=110,per_class_acc=[.8,.4]),dict(r=120,per_class_acc=[.2,.4])],p,np.array([0]),'periodic',.3)
        self.assertAlmostEqual(d['periodic_forgetting'],.6)
        self.assertAlmostEqual(d['final_worst_acc'],.3)
        self.assertIsNone(d['rounds_to_target']); self.assertEqual(d['rounds_to_target_first'],110)
        self.assertEqual(d['staleness_bins'][0]['count'],4)

    def test_selection_runner_logs(self):
        counts=np.eye(10,dtype=int).repeat(10,axis=0); rare=np.array([0,1]); rare_of=np.where(counts[:,:2].any(1),counts.argmax(1),-1)
        avail=np.ones((6,100),dtype=bool); avail[1,:]=False; avail[2,3:]=False
        args=SimpleNamespace(selection_only=True,seed=0,K=5,dataset='cifar10',avail='always',rounds=6,local_steps=10,batch_size=50,lr=.01,eval_every=5,eval_set='test',target=None)
        with tempfile.TemporaryDirectory() as tmp:
            for m in METHODS:
                if m in ('rpow_d','fed_budget'): continue
                run(args,m,'synthetic_seed0',Path(tmp),None,counts,rare,rare_of,avail,None)
                path=Path(tmp)/'synthetic_seed0'/'always'/'K5'/m
                rows=[json.loads(l) for l in (path/'rounds.jsonl').read_text().splitlines()]
                self.assertEqual([len(v['selected']) for v in rows],[5,0,3,5,5,5]); self.assertEqual((path/'eval.jsonl').read_text(),'')
                for r in rows: np.testing.assert_array_equal(r['label_samples'],counts[r['selected']].sum(0))
                self.assertTrue((path/'summary.json').exists())

if __name__=='__main__': unittest.main()
