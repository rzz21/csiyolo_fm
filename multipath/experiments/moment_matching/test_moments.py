import unittest
import numpy as np
from run import compress, dense, ChannelConfig
class MomentTests(unittest.TestCase):
    def test_full_rank_and_search(self):
        rng=np.random.default_rng(123);p=np.column_stack([1e-7+rng.random(9)*5e-9,rng.random(9)*.02]);g=rng.normal(size=9)+1j*rng.normal(size=9)
        for order in [1,2]:
            rr=compress(p,g,ChannelConfig(),order)
            self.assertTrue(all(r['moment_backward']<1e-10 and r['bound_satisfied'] for r in rr))
            self.assertTrue(all(r['rank']==(3 if order==1 else 6) for r in rr))
            self.assertLessEqual(rr[-1]['nmse'],min(r['nmse'] for r in rr[:2])+1e-12)
    def test_degenerate(self):
        p=np.column_stack([np.linspace(1e-7,1.05e-7,8),np.zeros(8)]);g=np.arange(8)+1j
        rr=compress(p,g,ChannelConfig(),2)
        self.assertTrue(all(r['rank']==3 and r['moment_backward']<1e-10 for r in rr))
    def test_identity(self):
        p=np.array([[1e-7,.1],[1.01e-7,.11]]);g=np.array([1+2j,3-1j])
        self.assertTrue(all(r['nmse']<1e-25 for r in compress(p,g,ChannelConfig(),2)))
if __name__=='__main__':unittest.main()
