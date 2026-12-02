import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from multipath.data.dataset import PathDataset
from multipath.data.physics import ChannelConfig,parameters,gains
from multipath.models.detector import Detector
from multipath.inference.los import LOSEstimator
from multipath.clusters.fast import loss_observation
from multipath.clusters.los_table import prepare_los_table

class LOSTableTests(unittest.TestCase):
    def test_batch_equivalence_resume_identity(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        cfg=ChannelConfig();est=LOSEstimator.__new__(LOSEstimator);est.config=cfg;est.device=torch.device('cpu')
        est.model=Detector(2,8,1,False,single_scale=True).eval()
        raw=np.zeros((2,8));raw[:,0]=[20,40];raw[:,1]=[1e-8,3e-8];raw[:,2]=[-10,-20];raw[:,5]=[30,60];raw[:,6]=90;raw[0,7]=1
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ck=root/'checkpoint';ck.write_bytes(b'fixture')
            def data():
                d=PathDataset.__new__(PathDataset);d.root=root;d.config=cfg;d.seed=42;d.epoch=0;d.snr=None;d.mode='estimated';d.role='nlos';d.los_estimator=est
                d.manifest={'index_sha256':'fixture'}
                d.rows=[dict(id=str(i),input_ids=[0,1] if i!=1 else [1],selected_ids=[0,1] if i!=1 else [1],effective_has_los=i!=1,tx_power_dbm=0.) for i in range(3)]
                d.read_raw=lambda m:raw
                d.view=lambda i:(d.rows[i],parameters(raw[d.rows[i]['selected_ids']],cfg),gains(raw[d.rows[i]['selected_ids']],0.),raw[d.rows[i]['selected_ids'],7]==1)
                return d
            baseline=data();truth=[baseline.observation(i) for i in range(3)]
            d=data();table=prepare_los_table(d,ck,2)
            self.assertEqual(list(table.status),[2,1,2])
            for i in range(3):
                np.testing.assert_allclose(d.observation(i)['observed'],truth[i]['observed'],rtol=1e-5,atol=1e-6)
                np.testing.assert_allclose(loss_observation(d,i)['observed'],truth[i]['observed'],rtol=1e-5,atol=1e-6)
            with patch.object(est.model,'forward',side_effect=AssertionError('must reuse')):prepare_los_table(data(),ck,2)
            table.status[2]=0;table.status.flush()
            with patch.object(est.model,'forward',wraps=est.model.forward) as forward:
                prepare_los_table(data(),ck,2);self.assertEqual(forward.call_count,1)
            ck.write_bytes(b'changed')
            with patch.object(est.model,'forward',wraps=est.model.forward) as forward:
                prepare_los_table(data(),ck,2);self.assertEqual(forward.call_count,1)
