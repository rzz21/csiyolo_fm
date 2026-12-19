import contextlib,io,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from multipath.data.physics import ChannelConfig,from_grid
from multipath.equivalent.moments import equivalent_rays
from multipath.equivalent.models import FineDetector,fine_loss,decode
from multipath.clusters.engine_fast import create_model,coarse_input,fine_image

class MomentModeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.cfg=ChannelConfig('ula',(8,1),102.4e6,32,16)
    def test_matches_offline_and_degenerate(self):
        from multipath.experiments.moment_matching.run import compress
        rng=np.random.default_rng(42);p=from_grid(rng.uniform([3,2],[3.8,2.8],(8,2)),self.cfg);g=rng.normal(size=8)+1j*rng.normal(size=8)
        for order in [1,2]:
            old=compress(p,g,self.cfg,order)[-1];new=equivalent_rays(p,g,self.cfg,order)
            self.assertEqual(old['selected'],new['selected']);np.testing.assert_allclose(old['gain_real'],new['gain_real'])
            self.assertLess(new['moment_backward'],1e-10)
        p[:,1]=0
        self.assertEqual(equivalent_rays(p,g,self.cfg)['rank'],3)
    def test_inputs_and_complex_head(self):
        simple=torch.nn.Identity();x=torch.randn(1,2,8,16)
        args=SimpleNamespace(cluster_target='moment-equivalent',cluster_route='simplify',hidden_width=2,slots=2,fine_width=8,fine_max_paths=6)
        self.assertEqual(coarse_input(x,simple,args).shape[1],2)
        args.cluster_target='true-paths';self.assertEqual(coarse_input(x,simple,args).shape[1],4)
        model=FineDetector(2,8,6);out=model([x[0]],[torch.zeros(128,2)],torch.ones(2))
        self.assertEqual(tuple(out.shape),(1,6,5))
        loss,_=fine_loss(out,[dict(coord=np.array([[0.,0.]]),complex_gain=np.array([[-.5,.3]]))]);loss.backward()
        v=torch.tensor([[0.,0.,10.,-2.,3.]])
        pred=decode(v,dict(mid=[4,4],half=[1,1]),self.cfg,.5)
        self.assertEqual(pred['gain_normalized'][0],-2+3j)
    def test_cli_defaults_and_conflicts(self):
        from multipath.tools.train import parse_args
        for argv,k in [(['train','--cluster-mode'],3),(['train','--cluster-mode','--cluster-target','moment-equivalent'],6)]:
            with patch.object(sys,'argv',argv):a=parse_args()
            self.assertEqual(a.fine_max_paths,k)
        with patch.object(sys,'argv',['train','--cluster-mode','--cluster-target','moment-equivalent','--target-power-threshold-db','20']):
            with self.assertRaises(ValueError):parse_args()
        from multipath.tools.pretrain import parse_args as pp,configure
        with patch.object(sys,'argv',['pretrain','--cluster-target','moment-equivalent','--moment-order','1','--cluster-route','simplify']):
            a=pp();b=configure(a)
        self.assertEqual(b.fine_max_paths,3);self.assertIsNone(b.target_power_threshold_db);self.assertEqual(b.delay_window_policy,'input');self.assertIn('simplify',b.stage_epochs)

    def test_region_center_target_and_decode(self):
        from multipath.clusters.labels import make_labels
        from multipath.clusters.engine_fast import sample_target
        from multipath.equivalent.coarse import RegionDetector,loss,decode as decode_region
        from multipath.data.physics import to_grid
        p=from_grid(np.array([[7.8,3.],[.3,3.8],[.1,3.6]]),self.cfg);g=np.array([1.,.5j,2.])
        args=SimpleNamespace(cluster_target='moment-equivalent',cluster_label='medoid_ls',cluster_delay_bins=1.,cluster_spatial_bins=1.)
        groups=make_labels(p,g,np.zeros(3,bool),self.cfg,args)
        store=SimpleNamespace(args=args,get=lambda data,i:dict(groups=groups))
        t=sample_target(SimpleNamespace(config=self.cfg),store,0,dict(scale=1.,meta={}))
        np.testing.assert_allclose(t['coord'],np.array([g['center'] for g in groups]))
        self.assertFalse(np.allclose(t['coord'],to_grid(np.array([g['params'] for g in groups]),self.cfg)))
        model=RegionDetector(2,2,2);out=model(torch.randn(1,2,8,16))
        self.assertEqual(out[0].shape[2],5)
        objective,metrics=loss(out,[t],self.cfg);objective.backward();self.assertNotIn('amplitude',metrics)
        empty=dict(coord=np.empty((0,2)),width=np.empty((0,2)))
        self.assertTrue(torch.isfinite(loss(model(torch.randn(1,2,8,16)),[empty],self.cfg)[0]))
        raw=torch.zeros(1,1,5,8,16);raw[:,:,2]=-40;raw[0,0,2,7,15]=40
        pred=decode_region([raw],self.cfg,.5)[0]
        np.testing.assert_allclose(pred['coord'],[[7.5,15.5]])
        np.testing.assert_allclose(pred['regions'][0]['center'],[7.5,15.5])
        self.assertFalse(pred['amplitude_available']);self.assertNotIn('log_amp',pred)

    def test_exact_prediction_reconstruction_uses_complex_gain(self):
        from multipath.equivalent.evaluation import evaluate
        from multipath.clusters.labels import make_labels
        from multipath.equivalent.labels import augment,all_rays
        from multipath.data.physics import synthesize
        rng=np.random.default_rng(8);p=from_grid(rng.uniform([3,2],[3.8,2.8],(8,2)),self.cfg);g=rng.normal(size=8)+1j*rng.normal(size=8)
        args=SimpleNamespace(cluster_target='moment-equivalent',cluster_route='direct',cluster_label='medoid_ls',cluster_delay_bins=1.,cluster_spatial_bins=1.,moment_order=2,moment_selection='nmse',moment_exhaustive_limit=2000,moment_random_starts=5,seed=42)
        groups=augment(make_labels(p,g,np.zeros(8,bool),self.cfg,args),p,g,self.cfg,args,'test')
        q,b=all_rays(groups,self.cfg);h=synthesize(p,g,self.cfg);scale=3.7
        meta=dict(id='test',effective_has_los=False,num_paths=8,near_pairs=1)
        o=dict(params=p,gain=g,clean=h,full_clean=h,observed=h,full_observed=h,meta=meta,scale=scale)
        pred=dict(params=q,confidence=np.ones(len(b)),log_amp=np.log(abs(b)/scale),gain_normalized=b/scale,cluster_ids=np.zeros(len(b),int),amplitude_available=True)
        class Data:
            role='all-path'
            def __len__(self):return 1
        with patch('multipath.clusters.engine_fast.sample',return_value=(torch.zeros(2,8,16),o,dict(groups=groups))),patch('multipath.clusters.engine_fast.predict_fine',return_value=(pred,[])):
            report=evaluate(Data(),None,None,None,None,self.cfg,args,torch.device('cpu'),fit=True,region_source='truth')
        self.assertLess(report['mean_equivalent_label_csi_nmse'],1e-12)
        self.assertAlmostEqual(report['mean_full_clean_csi_nmse'],report['mean_label_approximation_nmse'],places=12)
        self.assertLess(report['matched_normalized_complex_gain_mse'],1e-24)
        self.assertLessEqual(report['mean_fitted_full_clean_csi_nmse'],report['mean_full_clean_csi_nmse']+1e-7)

    def test_end_to_end_routes_and_resume(self):
        from multipath.tools.train import parse_args
        from multipath.clusters.engine_fast import run_training,run_inference
        from multipath.tools.infer import parse_args as infer_args
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/'data';data.mkdir();rng=np.random.default_rng(123)
            raw=np.zeros((8,8));raw[:,0]=rng.uniform(-180,180,8);raw[:,1]=rng.uniform(2,2.8,8)/102.4e6
            raw[:,2]=np.linspace(-20,-55,8);raw[:,5]=np.rad2deg(np.arcsin(rng.uniform(-.1,.05,8)));raw[:,6]=90;raw[0,7]=1
            np.savez(data/'paths.npz',raw=np.tile(raw,(4,1)),offsets=np.arange(5)*8)
            rows=[dict(id=f'test/{i}',shard='paths.npz',row=i,split=split,tx_power_dbm=0.) for i,split in enumerate(['train','train','val','test'])]
            (data/'index.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in rows));(data/'manifest.json').write_text(json.dumps(dict(index_sha256='fixture')))
            from multipath.models.detector import Detector
            los=Detector(2,2,1,False,True)
            lospath=root/'los.pt'
            torch.save(dict(args={'model_role':'los'},channel_config=self.cfg.to_dict(),data_index_sha256='fixture',model_spec=los.spec,model=los.state_dict()),lospath)
            for route,source in [('direct',None),('simplify',None),('direct','oracle'),('simplify','estimated')]:
                name=route+'_'+str(source);out=root/name;out.mkdir()
                argv=['train','--cluster-mode','--cluster-target','moment-equivalent','--cluster-route',route,'--data-dir',str(data),'--bs-shape','8','1','--n-sc','32','--n-delay','16','--epochs','1','--hidden-width','2','--fine-width','8','--batch-size','2','--device','cpu','--coarse-conf-thres','0','--coarse-max-detections','3']
                if source:argv+=['--model-role','nlos','--los-source',source,'--los-checkpoint',str(lospath)]
                with patch.object(sys,'argv',argv):a=parse_args()
                if source=='estimated':a.input_device='gpu' # exercise torch batched synthesis on CPU without occupying training GPUs
                a.managed_run=True;a.run_dir=str(out);a.method='smoke';a.scene_tag='fixture'
                with contextlib.redirect_stdout(io.StringIO()):run_training(a)
                flow=json.loads((out/'workflow.json').read_text());self.assertEqual(flow['stages']['fine_predicted']['selection'],'validation full-CSI NMSE')
                report=json.loads((out/'fine_truth/val_metrics_last.json').read_text());self.assertIsNotNone(report['mean_full_clean_csi_nmse'])
                # N>6 no longer rejected by real path count.
                self.assertEqual(json.loads((out/'fine_truth/region_summary.json').read_text())['train']['excluded_oversize_groups'],0)
                with patch.object(sys,'argv',['infer','--pipeline-dir',str(out),'--data-dir',str(data),'--device','cpu','--conf-thres','0','--max-detections','3']):ia=infer_args()
                test=root/(name+'_test');test.mkdir();ia.managed_run=True;ia.run_dir=str(test)
                with contextlib.redirect_stdout(io.StringIO()):run_inference(ia)
                m=json.loads((test/'metrics.json').read_text());self.assertEqual(m['gain_source'],'network_real_imaginary');self.assertTrue(ia.fit_complex_gain);self.assertIsNotNone(m['mean_fitted_full_clean_csi_nmse'])
                if source is None:
                    import subprocess
                    (out/'coarse_selection.json').write_text(json.dumps({'selected':{'conf':0.,'nms':ia.nms_distance}}))
                    for stage in ['fine_truth','fine_predicted']:
                        subprocess.run([sys.executable,'-m','multipath.tools.sweep_pretrain_fine_truth',
                                        '--run',str(out),'--device','cpu','--fine-stage',stage,
                                        '--thresholds','0','0.5','1'],check=True)
                        folder=next((out/stage/'cascade_sweep').iterdir())
                        sweep=json.loads((folder/'thr0.5/metrics.json').read_text())
                        self.assertEqual(sweep['evaluation_scope'],'moment_equivalent_labels')
                        self.assertEqual(len(json.loads((folder/'summary.json').read_text())),3)
                        self.assertTrue((folder/'best.json').exists())
                ia.inference_stage='coarse';ia.run_dir=str(root/(name+'_coarse_test'));Path(ia.run_dir).mkdir()
                with contextlib.redirect_stdout(io.StringIO()):run_inference(ia)
                cm=json.loads((Path(ia.run_dir)/'metrics.json').read_text());self.assertEqual(cm['evaluation_scope'],'cluster_regions');self.assertIsNone(cm['groups']['all']['amplitude_db_mae'])
                # Resume completed stages without changing checkpoints or rerunning epochs.
                a.resume_run=True
                with contextlib.redirect_stdout(io.StringIO()):run_training(a)
                self.assertEqual(len((out/'fine_truth/history.jsonl').read_text().splitlines()),1)

if __name__=='__main__':unittest.main()
