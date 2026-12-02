import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from multipath.resume import trim_history,sweep_rows
from multipath.clusters import engine

class ResumeTests(unittest.TestCase):
    def test_log_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'history.jsonl'
            p.write_text('{"epoch":0}\n{"epoch":1}\n{')
            trim_history(p,1)
            self.assertEqual(p.read_text(),'{"epoch":0}\n')
            (root/'run.log').write_text('coarse validation sweep {"conf":0.3,"nms":1.0,"metrics":{"f1":0.9}}\ncoarse validation sweep {')
            self.assertEqual(sweep_rows(root)[.3,1.]['metrics']['f1'],.9)

    def test_coarse_inplace_resume_and_skip(self):
        from multipath.tools.train import parse_args
        with patch('sys.argv',['train.py','--cluster-mode','--cluster-stage','coarse']):args=parse_args()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);stage=root/'coarse';stage.mkdir()
            args.run_dir=d;args.data_dir=d;args.device='cpu';args.resume_run=True;args.managed_run=True
            args.epochs=2;args.batch_size=1;args.lr_schedule='cosine';args.disk_cache=False
            cfg=engine.config_from_args(args)
            model=torch.nn.Linear(1,1);optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr)
            state=dict(stage='coarse',channel_config=cfg.to_dict(),data_index_sha256='fixture',epoch=0,best_score=10.,model=model.state_dict(),optimizer=optimizer.state_dict())
            for name in ['best.pt','last.pt']:torch.save(state,stage/name)
            for name in ['history.jsonl','run.log']:(stage/name).write_text('{"epoch":0}\n{"epoch":1}\n')
            class Data:
                manifest={'index_sha256':'fixture'};los_estimator=None
                def __len__(self):return 1
            store=SimpleNamespace(path=root/'labels',get=lambda *unused:{'groups':[]})
            def load(path,device):
                m=torch.nn.Linear(1,1);m.load_state_dict(torch.load(path,weights_only=False)['model']);return m,None
            def loss(pred,*unused):
                value=pred.square().mean();return value,{'loss':float(value.detach())}
            report={'groups':{'all':{'f1':.8}},'matched_region_member_coverage':1.}
            with patch.object(engine,'dataset_from_args',return_value=Data()),patch.object(engine,'attach_estimator'),patch.object(engine,'LabelStore',return_value=store),patch.object(engine,'create_model',side_effect=lambda *unused:torch.nn.Linear(1,1)),patch.object(engine,'load_model',side_effect=load),patch.object(engine,'sample',return_value=(torch.ones(1),{},{})),patch.object(engine,'coarse_loss',side_effect=loss),patch.object(engine,'evaluate_coarse',return_value=report):
                engine.run_training(args)
                rows=[json.loads(l) for l in (stage/'history.jsonl').read_text().splitlines()]
                self.assertEqual([r['epoch'] for r in rows],[0,1])
                self.assertEqual(torch.load(stage/'last.pt',weights_only=False)['epoch'],1)
                before=(stage/'history.jsonl').read_text()
                engine.run_training(args)
                self.assertEqual(before,(stage/'history.jsonl').read_text())

    def test_resume_sweep_only_missing(self):
        from multipath.tools.pretrain import tune_coarse
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rows=[dict(conf=c,nms=n,metrics={'f1':.8},coverage=1.) for c in [.1,.3] for n in [.5,.75,1.]]
            (root/'run.log').write_text(''.join('coarse validation sweep '+json.dumps(r)+'\n' for r in rows))
            args=SimpleNamespace(resume_run=True)
            result={'groups':{'all':{'f1':.9}},'overall_member_coverage':1.}
            with patch('multipath.clusters.engine_fast.evaluate_coarse',return_value=result) as evaluate:
                tune_coarse(None,None,None,None,None,args,None,root)
            self.assertEqual(evaluate.call_count,3)
            saved=json.loads((root/'coarse_selection.json').read_text())
            self.assertEqual(len(saved['rows']),9)
            self.assertEqual(args.coarse_conf_thres,.5)
