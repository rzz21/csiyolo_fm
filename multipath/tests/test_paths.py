import os,unittest
from pathlib import Path
from unittest.mock import patch
from multipath.paths import base_dir,scenario_root,temp_root,output_root,relocate
class PortablePathsTests(unittest.TestCase):
    def test_defaults_and_mapping(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(base_dir(),Path('/home/zhizhen'));self.assertEqual(scenario_root(),Path('/home/zhizhen/scenarios'))
            self.assertEqual(relocate('/home/zhizhen/csiyolo/a'),'/home/zhizhen/csiyolo/a')
        with patch.dict(os.environ,{'CSIYOLO_BASE_DIR':'/data5/renzhizhen','CSIYOLO_TEMP_ROOT':'/data5/renzhizhen/tmp'},clear=True):
            self.assertEqual(str(scenario_root()),'/data5/renzhizhen/scenarios')
            saved=relocate({'data_dir':'/home/zhizhen/csiyolo/multipath/outputs/data/x','temp':'/tmp/multipath_pretrain/run','label':'/home/zhizhen_extra/x'})
            self.assertEqual(saved['data_dir'],'/data5/renzhizhen/csiyolo/multipath/outputs/data/x');self.assertEqual(saved['temp'],'/data5/renzhizhen/tmp/run');self.assertEqual(saved['label'],'/home/zhizhen_extra/x')
    def test_pretrain_defaults(self):
        from multipath.tools.pretrain import parse_args,configure
        with patch.dict(os.environ,{'CSIYOLO_BASE_DIR':'/data5/renzhizhen'},clear=True),patch('sys.argv',['pretrain.py','--cluster-label','power_weighted']):
            a=parse_args();b=configure(a)
            self.assertEqual(a.scenario_root,'/data5/renzhizhen/scenarios');self.assertEqual(b.cluster_label,'power_weighted');self.assertIn('power_weighted',b.method)
