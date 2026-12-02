import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from multipath.data.disk_cache import JsonRows,DiskLabels
from multipath.data.pretrain_storage import prepare_pretrain
from multipath.data.dataset import PathDataset
from multipath.data.physics import ChannelConfig

class PretrainTests(unittest.TestCase):
    def test_disk_records(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rows.jsonl';p.write_text('\n'.join(json.dumps({'n':i}) for i in range(7))+'\n')
            rows=JsonRows(p);self.assertEqual(rows[5],{'n':5});self.assertEqual(len(rows),7);rows.close()
            db=DiskLabels(Path(d)/'labels.db');db['a']={'groups':[1]};db.close()
            db=DiskLabels(Path(d)/'labels.db');self.assertEqual(db['a'],{'groups':[1]});db.close()
    def test_prepare_counts_rebuild_and_disk_view(self):
        def records(*unused):
            for i in range(12):
                raw=np.zeros((2,8));raw[:,6]=90;raw[:,5]=[160,20];raw[:,2]=[-10,-35];raw[:,1]=[1e-8,2e-8]
                if i==0:raw=raw[:0]
                if i==1:raw[1,1]=2e-6
                if i==2:raw[0,1]=2e-6
                yield dict(id=f's/bs1/channels/ue{i}',user_id=i,scenario='s',bs=1,source='fixture',raw=raw,tx_power_dbm=0.)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=SimpleNamespace(scenarios=['s'],scenario_root='unused',bandwidth_hz=102.4e6,n_delay=128,shard_size=3,target_power_threshold_db=20.,seed=42)
            with patch('multipath.data.pretrain_storage.scenario_info',return_value=({'carrier_freq':3.5e9},np.arange(12),1,True)),patch('multipath.data.pretrain_storage.iter_true_grid',records):
                (root/'art').mkdir();m=prepare_pretrain(a,root/'data',root/'art')
                (root/'art2').mkdir();m2=prepare_pretrain(a,root/'data2',root/'art2')
            self.assertEqual(m['counts']['retained_weak_outside_channels'],1);self.assertEqual(m['stored_links'],10);self.assertEqual(m['counts']['excluded_delay_window'],1)
            self.assertEqual(m['index_sha256'],m2['index_sha256'])
            data=PathDataset(root/'data',ChannelConfig(),disk_cache=True,path_sector='all',input_power_threshold_db=None,target_power_threshold_db=20.,delay_window_policy='target')
            self.assertEqual(len(data),7);o=data.observation(0)
            self.assertEqual(len(o['input_params']),2);self.assertEqual(len(o['params']),1);data.rows.close()
    def test_entry_cleanup_and_durable_results(self):
        import sys
        from multipath.tools.pretrain import main
        def fake_prepare(a,output,artifacts):
            Path(output).mkdir();(Path(output)/'temporary.bin').write_bytes(b'123')
            (Path(artifacts)/'data_summary.json').write_text('{"stored_links":1}')
            return {'stored_links':1}
        with tempfile.TemporaryDirectory() as d:
            args=['pretrain.py','--prepare-only','--scenarios','city_0_newyork','--temp-root',d+'/temp','--output-dir',d+'/out']
            with patch.object(sys,'argv',args),patch('multipath.tools.pretrain.prepare_pretrain',fake_prepare),patch('multipath.tools.pretrain.start_run_log'):
                main()
            self.assertEqual(list((Path(d)/'temp').iterdir()),[])
            status=json.loads(next((Path(d)/'out').rglob('lifecycle.json')).read_text())
            self.assertTrue(status['cleanup_complete']);self.assertEqual(status['status'],'complete')
            self.assertTrue(list((Path(d)/'out').rglob('data_summary.json')))
    def test_entry_cleans_on_error(self):
        import sys
        from multipath.tools.pretrain import main
        with tempfile.TemporaryDirectory() as d:
            args=['pretrain.py','--prepare-only','--temp-root',d+'/temp','--output-dir',d+'/out']
            with patch.object(sys,'argv',args),patch('multipath.tools.pretrain.prepare_pretrain',side_effect=RuntimeError('fixture')),patch('multipath.tools.pretrain.start_run_log'):
                with self.assertRaises(RuntimeError):main()
            status=json.loads(next((Path(d)/'out').rglob('lifecycle.json')).read_text())
            self.assertEqual(status['status'],'failed');self.assertTrue(status['cleanup_complete'])
