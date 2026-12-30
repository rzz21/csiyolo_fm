"""Regression tests for the UE/BS boundary and physical conventions."""
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from multipath.data.physics import ChannelConfig
from multipath.downstream.feedback import Rays, sampling_mask
from multipath.downstream.bs.reconstruction import ad, invert, reconstruct, extrapolate
from multipath.downstream.bs.geometry import C, locate, reflect
from multipath.downstream.bs.communication import precoder
from multipath.downstream.ue.gain_estimation import estimate_gains
from multipath.downstream.models.networks import features, batch_inputs, DeepSets


class DownstreamTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ChannelConfig('ula',(8,1),16e6,32,32)
        self.r = Rays(np.array([[1.3e-7,.25],[3.8e-7,-.35]]),
                      np.array([.3+.1j,.55-.7j]),np.array([.8,.3]))
        self.h = reconstruct(self.r,self.cfg)

    def test_partial_observation(self):
        mask = sampling_mask(self.cfg,4,4)
        self.assertEqual(mask.mean(),7/16)
        corrupted = np.where(mask,self.h,np.nan)
        for method in ['ls','ridge','weighted-ridge','refine-ls','refine-ridge','network']:
            args = SimpleNamespace(gain_method=method,ridge_alpha=1e-6,
                                   refine_radius_bins=.5,refine_steps=12)
            p = self.r.params.copy()
            if method.startswith('refine'):
                p += [1e-8,.02]
            x,g = estimate_gains(corrupted,mask,p,self.r.confidence,self.r.gain,self.cfg,args)
            np.testing.assert_allclose(g,self.r.gain,atol=2e-5)
            np.testing.assert_allclose(x,self.r.params,atol=1e-6)

    def test_transform_and_phase(self):
        np.testing.assert_allclose(invert(ad(self.h,self.cfg),self.cfg),self.h,atol=1e-7)
        for kw,n,k in [(dict(antennas=1),8,0),(dict(subcarriers=1),0,32)]:
            v = extrapolate(self.r,self.cfg,**kw)[0,0]
            t,u = self.r.params.T
            ref = sum(self.r.gain*np.exp(1j*np.pi*(n*u-2*k*16e6/32*t)))/np.sqrt(32)
            self.assertAlmostEqual(abs(v-ref),0)

    def test_geometry(self):
        tx,rx,wall = np.zeros(3),np.array([2.,0,0]),np.array([4.,1,0])
        d = np.linalg.norm(wall)+np.linalg.norm(rx-wall)
        rays = Rays(np.array([[2/C,0],[d/C,1/np.linalg.norm(wall)]]),None,None)
        np.testing.assert_allclose(locate(rays,tx,0,0),rx[:2])
        pts,bad = reflect(rays,tx,rx,0,'geometry-2d',1,.01)
        np.testing.assert_allclose(pts,[wall])
        self.assertEqual(bad,0)

    def test_sets(self):
        net = DeepSets(16,1)
        rev = Rays(self.r.params[::-1],self.r.gain[::-1],self.r.confidence[::-1])
        empty = Rays(np.zeros((0,2)),np.zeros(0,complex),np.zeros(0))
        xs = [features(r,self.cfg,'deepsets') for r in [self.r,rev,empty]]
        pred = net(*batch_inputs(xs,'cpu'))
        self.assertTrue(torch.isfinite(pred).all())
        torch.testing.assert_close(pred[0],pred[1])
        torch.testing.assert_close(pred[2:],net(*batch_inputs(xs[2:],'cpu')))

    def test_zf(self):
        h = np.stack([self.h.T,self.h[::-1].T],1)
        w = precoder(h,'zf',10,None)
        np.testing.assert_allclose(np.linalg.norm(w,axis=(1,2)),1,atol=1e-6)
        np.testing.assert_allclose((h@w)[:,0,1],0,atol=1e-6)

    def test_ue_split(self):
        from multipath.data.storage import assign_splits
        rows = [dict(id=f'{b}/{u}',user_id=u,scenario='city') for b in (1,2,3) for u in range(20)]
        assign_splits(rows,'ue-random',(.7,.1,.2))
        self.assertEqual([sum(m['split']==s for m in rows) for s in ('train','val','test')],[42,6,12])
        before = [m['split'] for m in rows]
        self.assertEqual(before[:20],before[20:40])
        assign_splits(rows[::-1],'ue-random',(.7,.1,.2))
        self.assertEqual(before,[m['split'] for m in rows])

    def test_se_selection_and_normalization(self):
        from multipath.downstream.bs.communication import beam_rates, normalized
        h = np.array([[3.,0],[2.,2.]],complex)
        np.testing.assert_allclose(np.mean(abs(normalized(h,'element',2))**2),1.)
        np.testing.assert_allclose(np.mean(np.sum(abs(normalized(h,'total',2))**2,axis=0)),1.)
        rate,power = beam_rates(h,np.eye(2),10,'element')
        self.assertEqual(power.argmax(),0)
        self.assertEqual(rate.argmax(),1)

    def test_side_and_local_target(self):
        from multipath.downstream.learning import xy_label
        from multipath.downstream.feedback import known_side
        from multipath.downstream.bs.geometry import restore_xy
        m = dict(tx=[3.,4.,4.],rx=[3.,-6.,1.],bs_yaw_deg=90)
        self.assertEqual(known_side(m),-1)
        x = xy_label(m,dict(position_target='local',side_information='known'))
        np.testing.assert_allclose(x,[10,0],atol=1e-12)
        np.testing.assert_allclose(restore_xy(m['tx'],90,x,'local',-1),m['rx'][:2])
        ray = Rays(np.array([[np.sqrt(109)/C,0]]),None,None)
        np.testing.assert_allclose(locate(ray,m['tx'],90,1,-1),m['rx'][:2])

    def test_empty_unet(self):
        import tempfile
        from multipath.downstream.learning import model,predict
        net = model('estimation','unet',4)
        with torch.no_grad():
            net.out.bias.fill_(1.)
        empty = Rays(np.zeros((0,2)),np.zeros(0,complex),np.zeros(0))
        class Data(list):
            pass
        ds = Data([(empty,{},None)])
        ds.cfg = self.cfg
        with tempfile.NamedTemporaryFile() as f:
            torch.save(dict(task='estimation',method='unet',width=4,model=net.state_dict()),f.name)
            a = SimpleNamespace(checkpoint=f.name,device='cpu',task='estimation',method='unet',batch_size=1)
            self.assertEqual(np.count_nonzero(next(predict(a,ds))),0)
