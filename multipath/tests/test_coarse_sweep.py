import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from multipath.clusters.coarse_sweep import sweep
from multipath.clusters.engine_fast import evaluate_coarse
from multipath.data.physics import ChannelConfig,from_grid
from multipath.tools.pretrain_parallel import resume_options


class CoarseSweepTests(unittest.TestCase):
    def test_resume_defaults_and_explicit_options(self):
        old=SimpleNamespace(input_device='gpu',gpu_input_batch_size=32,progress_batches=80)
        cli=SimpleNamespace(input_device='cpu',gpu_input_batch_size=16,progress_batches=200,
                            coarse_eval_every=5,coarse_eval_batch_size=128)
        resume_options(cli,old,['--gpu-input-batch-size=16'])
        self.assertEqual((old.input_device,old.gpu_input_batch_size,old.progress_batches),('gpu',16,80))
        self.assertEqual(old.coarse_eval_every,5)

    def test_shared_predictions_and_resume(self):
        device=torch.device(os.environ.get('INPUT_TEST_DEVICE','cpu'))
        cfg=ChannelConfig('ula',(8,1),102.4e6,32,16)
        keys=[(c,n) for c in [.1,.3,.5] for n in [.5,.75,1.]]
        class Model(torch.nn.Module):
            calls=0
            def forward(self,x):
                self.calls+=1
                v=x.new_zeros(len(x),2,5,8,16)
                v[:,:,2]=-10
                v[:,0,2,3,4]=1
                v[:,1,2,3,4]=0
                v[:,1,0,3,4]=2
                v[:,1,1,3,4]=2
                v[:,0,2,6,6]=-1
                v[:,0,2,3,5]=-.4
                return [v]
        model=Model()
        class Data:
            manifest={'index_sha256':'test'}
            def __len__(self):return 3
        data=Data()
        coords=np.array([[3.5,4.5],[6.5,6.5]])
        target=dict(params=from_grid(coords,cfg),gain=np.ones(2),los=np.zeros(2,bool),scale=1.,
                    groups=[dict(members=[0]),dict(members=[1])],
                    meta=dict(id='a',num_paths=2,effective_has_los=False,near_pairs=False))
        args=SimpleNamespace(cluster_target='moment-equivalent',coarse_max_detections=4,
                             coarse_eval_batch_size=1,patch_context_bins=2,resume_run=True)
        item=(torch.ones(2,8,16),target,target)
        with tempfile.TemporaryDirectory() as temp,patch('multipath.clusters.engine_fast.sample',return_value=item):
            root=Path(temp)
            (root/'coarse').mkdir()
            (root/'coarse/best.pt').touch()
            expected={}
            for c,n in keys:
                args.coarse_conf_thres=c
                args.coarse_nms_distance=n
                expected[c,n]=evaluate_coarse(data,None,model,None,cfg,args,device)
            args.coarse_eval_batch_size=2
            model.calls=0
            from multipath.clusters.engine_fast import coarse_batches
            def interrupted(*args):
                yield next(coarse_batches(*args))
                raise InterruptedError
            with patch('multipath.clusters.coarse_sweep.SAVE_INTERVAL',2),patch(
                    'multipath.clusters.engine_fast.coarse_batches',interrupted):
                with self.assertRaises(InterruptedError):
                    sweep(model,None,data,None,cfg,args,device,root,keys)
            self.assertEqual(model.calls,1)
            rows=sweep(model,None,data,None,cfg,args,device,root,keys)
            self.assertEqual(model.calls,2)
            for k,row in rows.items():
                self.assertEqual(row['metrics'],expected[k]['groups']['all'])
                self.assertEqual(row['coverage'],expected[k]['overall_member_coverage'])
            self.assertEqual(rows,sweep(model,None,data,None,cfg,args,device,root,keys))
            self.assertEqual(model.calls,2)
