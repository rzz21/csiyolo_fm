"""Single-LOS supervision, truth-free top selection, and paired cancellation."""
from pathlib import Path
import unittest
import numpy as np
import torch
from multipath.data.dataset import PathDataset
from multipath.data.physics import ChannelConfig, synthesize
from multipath.models.detector import Detector
from multipath.models.loss import detection_loss
from multipath.inference.los import top_los, response_error


class LOSTests(unittest.TestCase):
    def test_single_scale_loss_and_top_selection(self):
        torch.set_num_threads(2)
        for dim, shape in [(2, (8, 16)), (3, (8, 8, 16))]:
            model = Detector(dim, 2, 1, False, single_scale=True)
            outputs = model(torch.randn(1, 2, *shape))
            self.assertEqual(len(outputs), 1)
            self.assertEqual(outputs[0].shape[2], dim+1)
            outputs[0].retain_grad()
            target = [{'coord': torch.full((1, dim), 2.25), 'log_amp': torch.zeros(1)}]
            loss, info = detection_loss(outputs, target, shape, amp=False)
            self.assertAlmostEqual(info['loss'], info['objectness']+5*info['position'], places=4)
            self.assertEqual(info['amplitude'], 0)
            loss.backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
            grad = outputs[0].grad[0, 0]
            self.assertEqual(float(grad[:dim][(slice(None), *([0]*dim))].abs().sum()), 0.)
            self.assertGreater(float(grad[:dim][(slice(None), *([2]*dim))].abs().sum()), 0.)
        cfg = ChannelConfig('ula', (8, 1), 102.4e6, 32, 16)
        pred = torch.zeros(1, 1, 3, 8, 16)
        pred[:, :, 2] = -9
        pred[0, 0, 2, 5, 7] = 9
        p = top_los([pred], cfg)[0]
        np.testing.assert_allclose(p['coord'], [[5.5, 7.5]])

    def test_residual_targets_noise_and_nlos_bypass(self):
        root = Path(__file__).resolve().parents[1]/'outputs/data/city18_spatial'
        if not root.exists():
            self.skipTest('Local city18 paths not prepared')
        cfg = ChannelConfig()
        oracle = PathDataset(root, cfg, split='test', los_mode='oracle', noise_snr_db=20)
        estimated = PathDataset(root, cfg, split='test', los_mode='estimated', noise_snr_db=20)
        i = next(i for i,m in enumerate(oracle.rows) if m['effective_has_los'])
        a = oracle.observation(i)
        guessed = a['full_params'][a['full_los']].copy()
        # Deliberately wrong coefficient: residual must reflect estimate, not truth.
        estimate_gain = .6*a['full_gain'][a['full_los']]
        estimated.los_estimator = lambda h, s: dict(params=guessed, gain=estimate_gain, confidence=np.ones(len(guessed)))
        b = estimated.observation(i)
        np.testing.assert_array_equal(a['params'], b['params'])
        np.testing.assert_array_equal(a['noise'], b['noise'])
        np.testing.assert_allclose(b['observed'], b['full_observed']-synthesize(guessed, estimate_gain, cfg))
        self.assertAlmostEqual(response_error(b, guessed, cfg, estimate_gain), .16, places=5)
        j = next(i for i,m in enumerate(estimated.rows) if not m['effective_has_los'])
        def forbidden(h, s):
            raise AssertionError('LOS estimator called for known NLOS-only channel')
        estimated.los_estimator = forbidden
        c = estimated.observation(j)
        np.testing.assert_array_equal(c['observed'], c['full_observed'])
        los = PathDataset(root, cfg, split='test', model_role='los')
        self.assertTrue(all(m['effective_has_los'] for m in los.rows))
        o = los.observation(0)
        self.assertTrue(o['los'].all())
        np.testing.assert_array_equal(o['observed'], o['full_observed'])


if __name__ == '__main__':
    unittest.main()
