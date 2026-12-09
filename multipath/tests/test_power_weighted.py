import unittest
from types import SimpleNamespace
import numpy as np
from multipath.clusters.labels import make_labels,power_weighted_ray
from multipath.data.physics import ChannelConfig,synthesize
class PowerWeightedTests(unittest.TestCase):
    def test_formula_phase_and_dense_error(self):
        cfg=ChannelConfig('ula',(8,1),102.4e6,64,32)
        p=np.array([[20e-9,.1],[23e-9,.13]]);g=np.array([1+2j,-.3+.4j])
        a=SimpleNamespace(cluster_label='power_weighted',cluster_delay_bins=1.,cluster_spatial_bins=1.)
        r=make_labels(p,g,np.zeros(2,bool),cfg,a)[0]
        expected=(p*(abs(g)**2)[:,None]).sum(0)/(abs(g)**2).sum()
        np.testing.assert_allclose(r['params'],expected,rtol=1e-14)
        z=complex(r['gain_real'],r['gain_imag']);self.assertAlmostEqual(z,g.sum())
        truth=synthesize(p,g,cfg).astype(complex);approx=synthesize(expected[None],np.array([z]),cfg).astype(complex)
        error=float(np.sum(abs(truth-approx)**2));self.assertAlmostEqual(error/r['energy'],r['equivalent_nmse'],places=6)
    def test_single_cancellation_and_periodic_arithmetic(self):
        p=np.array([[10e-9,.99],[10e-9,-.99]]);g=np.array([1+0j,-1+0j])
        q,z=power_weighted_ray(p,g);np.testing.assert_allclose(q,[10e-9,0]);self.assertEqual(z,0j)
        q,z=power_weighted_ray(p[:1],g[:1]);np.testing.assert_equal(q,p[0]);self.assertEqual(z,g[0])
        a=SimpleNamespace(cluster_label='power_weighted',cluster_delay_bins=1.,cluster_spatial_bins=1.)
        cfg=ChannelConfig('ula',(8,1),102.4e6,64,32)
        r=make_labels(np.array([[10e-9,.1],[11e-9,.11]]),g,np.zeros(2,bool),cfg,a)[0]
        self.assertEqual(complex(r['gain_real'],r['gain_imag']),0j);self.assertAlmostEqual(r['equivalent_nmse'],1.)
    def test_upa_componentwise_and_zero_energy(self):
        p=np.array([[1e-8,.1,.2],[1.1e-8,.2,.1]])
        q,z=power_weighted_ray(p,np.array([1j,2.]));np.testing.assert_allclose(q,(p[0]+4*p[1])/5);self.assertEqual(z,2+1j)
        with self.assertRaises(ValueError):power_weighted_ray(p,np.zeros(2))
