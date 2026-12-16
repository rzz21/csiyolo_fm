import copy,json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from multipath.tools.pretrain import parse_args,configure
from multipath.tools.pretrain_parallel import Coordinator

class ParallelPretrainTests(unittest.TestCase):
    def test_workers_share_labels_not_metadata(self):
        for route in ['direct','simplify']:
            with self.subTest(route=route),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);out=root/'run';out.mkdir();(out/'data').mkdir();(out/'scheduler').mkdir()
                temporary=root/'temporary';data=temporary/'paths';data.mkdir(parents=True)
                raw=np.zeros((4,8));raw[:,0]=[0,30,60,120];raw[:,1]=[2e-8,2.1e-8,2.3e-8,2.5e-8];raw[:,2]=[-20,-23,-30,-45];raw[:,6]=90;raw[:,5]=[0,1,2,3]
                np.savez(data/'paths.npz',raw=np.tile(raw,(3,1)),offsets=np.arange(4)*4)
                rows=[dict(id=f'test/{i}',shard='paths.npz',row=i,split=split,tx_power_dbm=0.) for i,split in enumerate(['train','val','test'])]
                (data/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(data/'manifest.json').write_text(json.dumps(dict(index_sha256='test')))
                argv=['parallel','--cluster-target','moment-equivalent','--cluster-route',route,'--coarse-epochs','2','--coarse-eval-every','5','--input-device','gpu','--fine-truth-epochs','1','--fine-predicted-epochs','1','--simplify-epochs','1','--batch-size','1','--device',os.environ.get('INPUT_TEST_DEVICE','cpu'),'--threads','1']
                with patch.object(sys,'argv',argv):a=parse_args();b=configure(a)
                b.bs_shape=[8,1];b.n_sc=32;b.n_delay=16;b.hidden_width=2;b.fine_width=8;b.coarse_max_detections=2
                b.data_dir=str(data);b.run_dir=str(out);b.proposal_dir=str(temporary/'proposals')
                c=Coordinator(a,b,out,temporary)
                try:
                    c.launch('prepare');c.wait()
                    prepared=json.loads((out/'scheduler/prepared.json').read_text())
                    b.cluster_label_dir=prepared['cluster_label_dir'];b.prepared_cluster_counts=prepared['counts']
                    c.flow.update(label_dir=b.cluster_label_dir,data_index_sha256='test')
                    if route=='simplify':c.launch('simplify');c.wait()
                    c.launch('coarse');c.launch('fine_truth')
                    self.assertEqual(len(c.children),2)
                    c.wait()
                    self.assertTrue((out/'fine_truth/best.pt').exists());self.assertTrue((out/'coarse_selection.json').exists())
                    history=[json.loads(line) for line in (out/'coarse/history.jsonl').read_text().splitlines()]
                    self.assertNotIn('cluster_f1',history[0]['val'])
                    self.assertIn('cluster_f1',history[1]['val'])
                    self.assertEqual(len(json.loads((out/'coarse_selection.json').read_text())['rows']),9)
                    # A one-step untrained coarse model need not pass the real sweep thresholds.
                    b.coarse_conf_thres=0.;b.coarse_nms_distance=1.
                    c.launch('fine_predicted');c.wait()
                    self.assertTrue((out/'fine_predicted/best.pt').exists())
                    self.assertEqual(c.flow['final_stage'],'fine_predicted')
                    self.assertEqual(json.loads((out/'workflow.json').read_text())['args']['cluster_stage'],'all')
                    self.assertNotIn('coarse',json.loads((out/'scheduler/fine_truth/workflow.json').read_text())['stages'])
                    # Retry a completed fine worker: restore last.pt, append no duplicate epochs.
                    c.state['stages']['fine_truth']='failed';c.launch('fine_truth');c.wait()
                    self.assertEqual(len((out/'fine_truth/history.jsonl').read_text().splitlines()),1)
                finally:c.stop_children()

if __name__=='__main__':unittest.main()
