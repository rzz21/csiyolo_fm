import json
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.data.physics import ChannelConfig,synthesize,angle_delay,to_grid,from_grid,fit_gains
from multipath.models.detector import Detector
from multipath.models.loss import detection_loss
from multipath.metrics.paths import match,Accumulator
from multipath.data.dataset import PathDataset


class PhysicsTests(unittest.TestCase):
    def test_ula_upa_grid_and_gain(self):
        for cfg,p in [(ChannelConfig('ula',(16,1),102.4e6,128,64),np.array([[10/102.4e6,.25]])),
                      (ChannelConfig('upa',(8,16),102.4e6,128,64),np.array([[10/102.4e6,.25,-.25]]))]:
            g=np.array([.003+.004j]);h=synthesize(p,g,cfg);ad=angle_delay(h,cfg)
            peak=np.array(np.unravel_index(abs(ad).argmax(),ad.shape))
            np.testing.assert_allclose(peak,to_grid(p,cfg)[0],atol=1e-6)
            np.testing.assert_allclose(from_grid(to_grid(p,cfg),cfg),p,atol=1e-12)
            fitted,_=fit_gains(h,p,cfg)
            np.testing.assert_allclose(fitted,g,rtol=1e-6)

    def test_complex_joint_fit_offgrid(self):
        cfg=ChannelConfig('upa',(8,8),102.4e6,128,64)
        p=np.array([[17.3/102.4e6,.31,-.17],[28.7/102.4e6,-.24,.48]])
        g=np.array([.001+.003j,.004-.002j])
        h=synthesize(p,g,cfg);pred,info=fit_gains(h,p,cfg)
        np.testing.assert_allclose(pred,g,rtol=1e-6)
        self.assertLess(info['condition_number'],10)

    def test_compare_official_v3(self):
        try:
            import DeepMIMOv3
            from DeepMIMOv3.construct_deepmimo import generate_MIMO_channel
        except ImportError:
            self.skipTest('Optional official v3 dependency unavailable')
        cfg=ChannelConfig('upa',(8,4),102.4e6,128,64)
        az,ze=np.array([20.,-30.]),np.array([70.,110.]);delay=np.array([1.3e-7,2.1e-7]);power=np.array([1e-8,2e-9]);phase=np.array([35.,-150.])
        p=np.column_stack([delay,np.sin(np.deg2rad(ze))*np.sin(np.deg2rad(az)),np.cos(np.deg2rad(ze))])
        raw={'num_paths':2,'DoD_phi':az,'DoD_theta':ze,'DoA_phi':az.copy(),'DoA_theta':ze.copy(),'ToA':delay,'power':power,'phase':phase,'LoS':np.array([1,0])}
        par=DeepMIMOv3.default_params();par['num_paths']=2
        par['OFDM'].update(subcarriers=128,selected_subcarriers=np.arange(128),bandwidth=.1024)
        bs=par['bs_antenna'];bs['shape']=np.array([8,4])
        ue=par['ue_antenna'];ue['shape']=np.array([1,1]);ue['rotation']=np.zeros((1,3))
        ref,_=generate_MIMO_channel([raw],par,bs,ue)
        ours=synthesize(p,np.sqrt(power)*np.exp(1j*np.deg2rad(phase)),cfg)
        # Official v3 y index is fastest; ours tensor order is [y,z,k].
        expected=ref[0,0].reshape(4,8,128).transpose(1,0,2)
        np.testing.assert_allclose(ours,expected,rtol=2e-5,atol=1e-10)


class DetectionTests(unittest.TestCase):
    def test_matching_duplicates_and_empty(self):
        cfg=ChannelConfig();t=np.array([[100e-9,.2]])
        p=np.array([[100e-9,.2],[101e-9,.2]])
        self.assertEqual(len(match(p,t,cfg)),1)
        self.assertEqual(len(match(p,t[:0],cfg)),0)
        # Periodic spatial coordinate distance at endpoints.
        self.assertEqual(len(match(np.array([[1e-7,.999]]),np.array([[1e-7,-.999]]),cfg)),1)

    def test_shapes_collision_empty_backward(self):
        torch.set_num_threads(2)
        for dim,shape in [(2,(16,32)),(3,(8,12,32))]:
            model=Detector(dim,4,slots=2,amp=True)
            out=model(torch.randn(1,2,*shape))
            self.assertEqual(tuple(out[2].shape[3:]),tuple(n//4 for n in shape))
            c=torch.ones(3,dim)*2.2
            targets=[{'coord':c,'log_amp':torch.ones(3)}]
            loss,info=detection_loss(out,targets,shape)
            self.assertEqual(info['overflow_targets_across_scales'],3)
            loss.backward();self.assertTrue(torch.isfinite(loss))
            out=model(torch.randn(1,2,*shape))
            empty=[{'coord':torch.empty(0,dim),'log_amp':torch.empty(0)}]
            loss,_=detection_loss(out,empty,shape);loss.backward();self.assertTrue(torch.isfinite(loss))

    def test_no_detection_counts_as_miss(self):
        cfg=ChannelConfig();a=Accumulator(cfg)
        target={'params':np.array([[1e-7,.2]]),'gain':np.array([1e-4+0j]),'los':np.array([False]),'scale':1.,
                'meta':{'num_paths':1,'effective_has_los':False,'near_pairs':0}}
        pred={'params':np.empty((0,2)),'confidence':np.empty(0),'log_amp':np.empty(0),'amplitude_available':True}
        a.update(pred,target);s=a.summary();self.assertEqual(s['groups']['all']['fn'],1);self.assertEqual(s['groups']['all']['f1'],0)


class CityIntegration(unittest.TestCase):
    def test_splits_and_paired_noise(self):
        root=Path(__file__).resolve().parents[1]/'outputs/data/city18_spatial'
        if not root.exists():self.skipTest('Run tools/prepare.py to enable local-data integration checks')
        seen={}
        for row in map(json.loads,(root/'index.jsonl').read_text().splitlines()):
            key=(row['scenario'],row['user_id']);self.assertEqual(seen.setdefault(key,row['split']),row['split'])
        cfg=ChannelConfig()
        a=PathDataset(root,cfg,split='all',sample_num=32,noise_snr_db=20,los_mode='direct')
        b=PathDataset(root,cfg,split='all',sample_num=32,noise_snr_db=20,los_mode='oracle')
        i=next(i for i,r in enumerate(a.rows) if r['effective_has_los'])
        x,y=a.observation(i),b.observation(i)
        self.assertEqual(x['scale'],y['scale']);np.testing.assert_array_equal(x['noise'],y['noise'])
        expected=synthesize(x['full_params'][x['full_los']],x['full_gain'][x['full_los']],cfg)
        np.testing.assert_allclose(x['observed']-y['observed'],expected,rtol=1e-4,atol=1e-10)
        self.assertEqual(x['meta']['effective_has_los'],y['meta']['effective_has_los'])


if __name__=='__main__':unittest.main()
