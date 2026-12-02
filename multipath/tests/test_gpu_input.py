import unittest,os
import numpy as np
import torch
from types import SimpleNamespace
from multipath.clusters.gpu_input import input_batch
from multipath.clusters.fast import loss_observation
from multipath.data.dataset import PathDataset
from multipath.data.physics import ChannelConfig,parameters,gains,angle_delay
class GPUInputTests(unittest.TestCase):
    def test_matches_numpy(self):
        for array,shape in [('ula',(16,1)),('upa',(8,8))]:
            cfg=ChannelConfig(array=array,shape=shape,n_sc=64,n_delay=16)
            raw=np.zeros((3,8));raw[:,0]=[20,40,60];raw[:,1]=[1e-8,3e-8,8e-7];raw[:,2]=[-10,-20,-40];raw[:,5]=[30,60,90];raw[:,6]=[80,90,100];raw[0,7]=1
            d=PathDataset.__new__(PathDataset);d.config=cfg;d.seed=42;d.epoch=2
            m=dict(id='a',input_ids=[0,1,2],selected_ids=[0,1],tx_power_dbm=0.)
            d.view=lambda i:(m,parameters(raw[:2],cfg),gains(raw[:2],0.),raw[:2,7]==1);d.read_raw=lambda m:raw
            lp=dict(params=parameters(raw[:1],cfg),gain=gains(raw[:1],0.))
            d.los_estimator=None;d.los_table=SimpleNamespace(at=lambda i:lp)
            for role,mode in [('all-path','direct'),('nlos','oracle'),('nlos','estimated')]:
                d.role=role;d.mode=mode
                for snr in ([None,20.] if mode!='estimated' else [None]):
                    d.snr=snr;o=loss_observation(d,0);image,records=input_batch(d,[0,0],torch.device(os.environ.get('INPUT_TEST_DEVICE','cpu')))
                    ad=angle_delay(o['observed']/o['scale'],cfg);expected=np.stack([ad.real,ad.imag]).astype('float32')
                    np.testing.assert_allclose(image[0].cpu().numpy(),expected,atol=5e-6,rtol=2e-5)
                    np.testing.assert_allclose(records[0]['scale'],o['scale'],rtol=1e-6)
