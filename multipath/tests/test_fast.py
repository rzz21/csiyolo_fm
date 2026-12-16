import unittest
import numpy as np
import torch
from multipath.clusters.models import FineDetector as Old,fine_loss as old_loss
from multipath.clusters.fast import FineDetector as New,fine_loss as new_loss
class FastTests(unittest.TestCase):
    def test_forward_gradient_and_loss(self):
        torch.set_num_threads(2)
        for dim in [2,3]:
            torch.manual_seed(3);old=Old(dim,8,8);new=New(dim,8,8);new.load_state_dict(old.state_dict())
            shapes=[(3,7),(6,4),(3,7)] if dim==2 else [(3,4,5),(4,3,4),(3,4,5)]
            patches=[torch.randn(2,*s) for s in shapes];coords=[torch.randn(int(np.prod(s)),dim) for s in shapes];spacing=torch.ones(dim)
            targets=[dict(coord=np.zeros((n,dim)),log_amp=np.zeros(n)) for n in [2,0,3]]
            for ratio in [100.,1.]:
                new.padding_ratio=ratio;old.zero_grad();new.zero_grad()
                a=old(patches,coords,spacing);b=new(patches,coords,spacing)
                torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
                la,_=old_loss(a,targets);lb,_=new_loss(b,targets)
                torch.testing.assert_close(la,lb,atol=2e-6,rtol=2e-5)
                la.backward();lb.backward()
                for x,y in zip(old.parameters(),new.parameters()):torch.testing.assert_close(x.grad,y.grad,atol=3e-6,rtol=2e-4)

    def test_los_cache_and_lru(self):
        import tempfile
        from pathlib import Path
        from multipath.clusters.fast import CachedLOS,SampleCache
        calls=[]
        def estimate(*args):
            calls.append(1);return dict(params=np.array([[1e-8,.2]]),gain=np.array([1+2j]),confidence=np.array([.9]))
        with tempfile.TemporaryDirectory() as d:
            c=CachedLOS(estimate,Path(d)/'los.sqlite');c.key='one';first=c(None,None);second=c(None,None)
            self.assertEqual(len(calls),1);np.testing.assert_equal(first['gain'],second['gain']);c.db.close()
        c=SampleCache(1);c.get(1,lambda:3);self.assertEqual(c.get(1,lambda:9),3);c.get(2,lambda:4)
        self.assertEqual((c.hits,c.misses),(1,2));self.assertEqual(len(c.rows),1)

    def test_truth_evaluation_skips_coarse(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from multipath.clusters import engine_fast as e
        from multipath.data.physics import ChannelConfig
        cfg=ChannelConfig();dim=len(cfg.grid_shape);empty=np.empty((0,dim))
        o=dict(full_gain=np.array([],complex),params=empty,gain=np.array([],complex),los=np.array([],bool),scale=1.,meta={'id':'empty','effective_has_los':False,'num_paths':0,'near_pairs':0},auxiliary_params=empty,input_params=empty)
        class Data:
            role='all-path'
            def __len__(self):return 1
        with patch.object(e,'sample',return_value=(torch.zeros(2,*cfg.grid_shape),o,{'groups':[]})),patch.object(e,'coarse_predict',side_effect=AssertionError('coarse must not run')):
            r=e.evaluate(Data(),None,None,None,None,cfg,SimpleNamespace(fine_conf_thres=.5),torch.device('cpu'),region_source='truth')
        self.assertIsNone(r['cluster_metrics']);self.assertEqual(r['samples'],1)

    def test_loss_observation_matches_full(self):
        from multipath.data.dataset import PathDataset
        from multipath.data.physics import ChannelConfig,parameters,gains
        from multipath.clusters.fast import loss_observation
        from types import MethodType
        raw=np.zeros((3,8));raw[:,0]=[20,40,60];raw[:,1]=[1e-8,2e-8,2e-6];raw[:,2]=[-10,-15,-40];raw[:,5]=[30,60,90];raw[:,6]=90;raw[0,7]=1
        d=PathDataset.__new__(PathDataset);d.config=ChannelConfig();d.seed=42;d.epoch=2
        meta=dict(id='sample',input_ids=[0,1,2],selected_ids=[0,1],tx_power_dbm=0.)
        d.read_raw=lambda m:raw
        d.view=lambda i:(meta,parameters(raw[:2],d.config),gains(raw[:2],0.),raw[:2,7]==1)
        d.los_estimator=lambda full,scale:dict(params=parameters(raw[:1],d.config),gain=gains(raw[:1],0.))
        for role,mode in [('all-path','direct'),('nlos','oracle'),('nlos','estimated')]:
            d.role=role;d.mode=mode
            for snr in [None,20.]:
                d.snr=snr;a=d.observation(0);b=loss_observation(d,0)
                expected=np.sqrt(np.mean(np.abs(a['full_observed'].astype(np.complex128))**2))
                np.testing.assert_allclose(a['scale'],expected,rtol=1e-12,atol=0)
                for key in ['observed','params','gain','los','scale']:np.testing.assert_allclose(a[key],b[key],rtol=1e-7,atol=1e-10)
                self.assertNotIn('full_clean',b);self.assertNotIn('true_los',b)
