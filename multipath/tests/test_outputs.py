from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import re
import unittest
from multipath.common import run_output_dir


class OutputTests(unittest.TestCase):
    def test_independent_method_directories_and_timestamp(self):
        with TemporaryDirectory() as root:
            args = SimpleNamespace(output_dir=root, run_id='20261027_170000', scene_tag='deepmimov3_city18', array='upa', method='direct')
            train = run_output_dir(args, 'train')
            test = run_output_dir(args, 'test')
            self.assertEqual(train, Path(root)/'train/deepmimov3_city18/upa/direct/20261027_170000')
            self.assertEqual(test, Path(root)/'test/deepmimov3_city18/upa/direct/20261027_170000')
            with self.assertRaises(FileExistsError): run_output_dir(args,'test')
            auto=SimpleNamespace(output_dir=root,run_id=None,scene_tag='sionna_munich',array='ula',method=None,los_mode='estimated')
            path=run_output_dir(auto,'stats')
            self.assertTrue(re.fullmatch(r'\d{8}_\d{6}',path.name))
            self.assertEqual(path.parent.name,'cancel')

    def test_data_shared_across_arrays(self):
        with TemporaryDirectory() as root:
            args=SimpleNamespace(output_dir=root,run_id=None,scene_tag='sionna_munich',method=None)
            path=run_output_dir(args,'data')
            self.assertEqual(path.parent,Path(root)/'data/sionna_munich/paths')
