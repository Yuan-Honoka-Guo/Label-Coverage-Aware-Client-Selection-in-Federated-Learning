import unittest
from types import SimpleNamespace
import numpy as np
from methods import SizePropSelector,FedCBSSelector,RPowerOfChoiceSelector
from run_baselines import sustained_target

class V2Tests(unittest.TestCase):
    def test_size_prop_distribution(self):
        a=SizePropSelector(3,2,0,client_sizes=[8,1,1]); picks=np.zeros(3)
        for t in range(5000): picks[a.select(t,[0,1,2],1)]+=1
        np.testing.assert_allclose(picks/5000,[.8,.1,.1],atol=.025)
    def test_cbs_probability(self):
        h=np.array([[5,5],[10,0],[0,10]])
        a=FedCBSSelector(3,2,0,histograms=h)
        p=a.probabilities(0,np.arange(3),[]); self.assertGreater(p[0],.999)
        self.assertAlmostEqual(p.sum(),1.)
        a.observe(0,[1],None); self.assertEqual(a.times[1],2)
    def test_cbs_equal_vs_sample(self):
        h=np.array([[100,0],[0,1],[0,100]])
        a=FedCBSSelector(3,2,0,histograms=h); b=FedCBSSelector(3,2,0,histograms=h,weighting='sample')
        np.testing.assert_allclose(a.probabilities(0,np.array([1,2]),[0]),[.5,.5])
        self.assertGreater(b.probabilities(0,np.array([1,2]),[0])[1],.999)
    def test_rpow_loss_feedback(self):
        a=RPowerOfChoiceSelector(4,2,0,client_sizes=[1]*4,d=4)
        a.observe_losses([0,1,2],[.1,9.,1.])
        self.assertEqual(set(a.select(1,[0,1,2,3],2)),{1,3})
        a.observe_losses([3],[.2]); self.assertEqual(set(a.select(2,[0,1,2,3],2)),{1,2})
    def test_constraints_and_reproducibility(self):
        h=np.array([[2,1],[1,3],[0,2],[4,0]])
        for cls,kw in [(SizePropSelector,dict(client_sizes=h.sum(1))),(FedCBSSelector,dict(histograms=h)),(RPowerOfChoiceSelector,dict(client_sizes=h.sum(1),d=4))]:
            a=cls(4,2,1,**kw); b=cls(4,2,1,**kw)
            for t,cand in enumerate([[],[0],[1,2,3],[0,1,2,3]]*10):
                x=a.select(t,cand,2); y=b.select(t,cand,2)
                np.testing.assert_array_equal(x,y); self.assertEqual(len(set(x)),min(2,len(cand))); self.assertTrue(set(x)<=set(cand))
                a.observe(t,x,h[x]); b.observe(t,y,h[y])
    def test_sustained_target(self):
        ev=[dict(r=5*(i+1),per_class_acc=[v,v]) for i,v in enumerate([.1]*10+[.8]*15)]
        self.assertEqual(sustained_target(ev,.7),95)
        self.assertIsNone(sustained_target(ev,.9))
    def test_training_and_backfill_same_batches(self):
        import torch
        from baseline_training import Trainer
        from backfill_exposure import recover
        torch.set_num_threads(1)
        y=np.arange(20)%10; clients=[np.arange(10),np.arange(10,20)]; counts=np.ones((2,10),dtype=int)
        x=torch.zeros((20,1,28,28),dtype=torch.uint8); data=(x,torch.from_numpy(y),x,torch.from_numpy(y))
        args=SimpleNamespace(device='cpu',seed=0,local_steps=2,batch_size=3,lr=.01)
        trainer=Trainer(data,clients,args); actual,losses=trainer.round(0,[1,0]); self.assertEqual(actual.sum(),12); self.assertEqual(set(losses),{0,1})
        rows=[dict(t=0,selected=[1,0],n_available=2,label_samples=[2]*10,sgd_label_counts=actual.tolist())]
        rr,s=recover(rows,clients,counts,np.ones((1,2),dtype=bool),y,dict(local_steps=2,batch_size=3,sim_seed=0,K=2,rounds=1))
        np.testing.assert_array_equal(s['sgd_label_counts'],actual)

if __name__=='__main__': unittest.main()
