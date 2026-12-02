"""Conversion tests without installing Sionna into the DeepMIMO environment."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
from multipath.data.adapters.sionna_rt import extract_raw, EXTRA_FIELDS
from multipath.data.physics import gains, directions, synthesize, ChannelConfig
from multipath.data.storage import prepare_records
from multipath.tools.analyze_predictions import gram


class Tensor:
    def __init__(self,x):self.x=np.asarray(x)
    def numpy(self):return self.x


class AdapterTests(unittest.TestCase):
    def test_numpy_cir_padding_local_yaw_and_vertices(self):
        g=np.array([1e-4+2e-4j,-3e-5j,0])[None,None,None,None,:,None]
        tau=np.array([1e-7,2e-7,-1])[None,None,:]
        def cir(**kwargs):
            self.assertFalse(kwargs['normalize_delays']);self.assertEqual(kwargs['out_type'],'numpy')
            return g,tau
        angles=np.array([np.pi/2,np.pi,-1])[None,None,:]
        paths=SimpleNamespace(cir=cir,valid=Tensor([[[[[True,True,False]]]]]),
                              phi_r=Tensor(angles),theta_r=Tensor(angles*0+np.pi/2),
                              phi_t=Tensor(angles),theta_t=Tensor(angles*0+np.pi/2),
                              doppler=Tensor(angles*0),interactions=Tensor([[[[0,1,0]]]]),
                              vertices=Tensor([[[[[0,0,0],[2,3,4],[0,0,0]]]]]),objects=Tensor([[[[4294967295,7,4294967295]]]]))
        raw=next(extract_raw(paths,1,90.,0.))
        self.assertEqual(raw.shape,(2,15));np.testing.assert_allclose(gains(raw,0),g.ravel()[:2])
        np.testing.assert_allclose(raw[:,5],[0,90]);np.testing.assert_array_equal(raw[:,7],[1,0])
        np.testing.assert_array_equal(raw[1,8:11],[2,3,4]);self.assertEqual(raw[0,12],-1)
        np.testing.assert_allclose(directions(raw)[0],[1,0,0],atol=1e-14)
        with TemporaryDirectory() as tmp:
            item=dict(id='munich/bs1/ue0',scenario='munich',user_id=0,rx=[1,0,1.5],raw=raw)
            out=Path(tmp)/'data'
            result=prepare_records([item],['munich'],out,source_adapter='sionna_rt',extra_fields=EXTRA_FIELDS)
            self.assertEqual(result['source_adapter'],'sionna_rt')
            np.testing.assert_allclose(np.load(out/'paths_00000.npz')['raw'],raw)
            self.assertEqual(len(result['raw_fields']),15)

    def test_analytic_gram_matches_dense_csi(self):
        cfg=ChannelConfig('upa',(4,3),102.4e6,64,32)
        p=np.array([[23e-9,.17,.2],[31e-9,-.92,.1]])
        a=np.stack([synthesize(p[i:i+1],np.ones(1),cfg).ravel() for i in range(2)],axis=1)
        np.testing.assert_allclose(gram(p,p,cfg),a.conj().T@a,atol=2e-5)
