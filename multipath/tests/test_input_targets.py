import unittest,tempfile,json
from pathlib import Path
import numpy as np
from multipath.data.dataset import PathDataset
from multipath.data.physics import ChannelConfig,synthesize
from multipath.metrics.weak_paths import classify_weak

class InputTargets(unittest.TestCase):
 def test_separate(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);raw=np.zeros((3,8));raw[:,1]=[1e-8,2e-8,3e-8];raw[:,2]=[0,-25,-10];raw[:,5]=[20,40,160];raw[:,6]=90
   np.savez(root/'p.npz',raw=raw,offsets=[0,3]);(root/'manifest.json').write_text('{}');(root/'index.jsonl').write_text(json.dumps(dict(id='x',split='train',shard='p.npz',row=0,tx_power_dbm=0))+'\n')
   cfg=ChannelConfig(n_sc=128,n_delay=128)
   old=PathDataset(d,cfg);self.assertEqual(len(old.observation(0)['params']),1)
   data=PathDataset(d,cfg,path_sector='all',input_power_threshold_db=None,target_power_threshold_db=20)
   o=data.observation(0);self.assertEqual(len(o['params']),2);self.assertEqual(len(o['auxiliary_params']),1)
   np.testing.assert_allclose(o['observed'],synthesize(o['input_full_params'],o['input_full_gain'],cfg))
   diag=classify_weak({'params':o['auxiliary_params']},np.empty((0,2),int),o,cfg,1,.1)
   self.assertEqual(diag['weak_matched'],1)
 def test_weak_outside_window_and_period(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);raw=np.zeros((2,8));raw[:,1]=[1e-8,12e-6];raw[:,2]=[0,-25];raw[:,6]=90
   np.savez(root/'p.npz',raw=raw,offsets=[0,2]);(root/'manifest.json').write_text('{}');(root/'index.jsonl').write_text(json.dumps(dict(id='x',split='train',shard='p.npz',row=0,tx_power_dbm=0))+'\n')
   cfg=ChannelConfig()
   strict=PathDataset(d,cfg,path_sector='all',input_power_threshold_db=None,target_power_threshold_db=20.)
   self.assertEqual(len(strict),0)
   data=PathDataset(d,cfg,path_sector='all',input_power_threshold_db=None,target_power_threshold_db=20.,delay_window_policy='target')
   o=data.observation(0);self.assertEqual(len(o['params']),1)
   self.assertTrue(np.isfinite(o['observed']).all())
   self.assertGreater(np.linalg.norm(o['observed']-synthesize(o['params'],o['gain'],cfg)),0)
   diag=classify_weak({'params':np.empty((0,2))},np.empty((0,2),int),o,cfg)
   self.assertEqual(diag['weak_outside_window'],1);self.assertEqual(diag['weak_truth'],0)
 def test_coarse_boundary_float32_rounding(self):
  import torch
  from multipath.clusters.models import CoarseDetector,coarse_loss
  cfg=ChannelConfig()
  coord=np.array([[63.999999,127.99999676644802]])
  self.assertEqual(np.float32(coord[0,1]),128)
  model=CoarseDetector(2,4,2,False)
  target=dict(coord=coord,log_amp=np.array([0.]),region_offset=np.zeros((1,2)),width=np.zeros((1,2)))
  loss,_=coarse_loss(model(torch.zeros(1,2,64,128)),[target],cfg)
  self.assertTrue(torch.isfinite(loss));loss.backward()
