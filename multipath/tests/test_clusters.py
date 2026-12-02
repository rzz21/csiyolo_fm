import unittest
from types import SimpleNamespace
import numpy as np
import torch
from multipath.data.physics import ChannelConfig,from_grid,synthesize,to_grid
from multipath.clusters.labels import group_paths,make_labels,gram,signed_delta
from multipath.clusters.patches import crop,local_target,fine_decode
from multipath.clusters.models import FineDetector,fine_loss,CoarseDetector,coarse_loss,decode_coarse,Simplifier

class ClusterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.cfg=ChannelConfig('ula',(8,1),102.4e6,32,16)
        self.args=SimpleNamespace(cluster_label='medoid_ls',cluster_delay_bins=1.,cluster_spatial_bins=1.)
    def test_stage_stop_plan(self):
        from multipath.clusters.engine import training_stages
        args=SimpleNamespace(cluster_stage='all',cluster_route='simplify',stop_after='coarse',region_source='truth')
        self.assertEqual(training_stages(args),['simplify','coarse'])
        args.cluster_route='direct';self.assertEqual(training_stages(args),['coarse'])
        args.stop_after=None;self.assertEqual(training_stages(args),['coarse','fine_truth','fine_predicted'])
        args.cluster_stage='fine';args.region_source='predicted';self.assertEqual(training_stages(args),['fine_predicted'])

    def test_complete_link_no_chain_strict_boundary(self):
        p=from_grid(np.array([[4,2],[4,2.6],[4,3.2]]),self.cfg)
        self.assertEqual(sorted(map(len,group_paths(p,self.cfg))),[1,2])
        self.assertEqual(len(group_paths(from_grid(np.array([[4,2],[4,3]]),self.cfg),self.cfg)),2)
    def test_periodic_region_actual_medoid(self):
        p=from_grid(np.array([[7.9,3],[.1,3.2],[.2,3.4]]),self.cfg);g=np.array([1,2j,.5]);lab=make_labels(p,g,np.zeros(3,bool),self.cfg,self.args)[0]
        self.assertLess(lab['width'][0],.31);self.assertTrue(any(np.allclose(lab['params'],q) for q in p))
        patch,coord,w=crop(torch.randn(2,8,16),lab,self.cfg,1)
        t,hits=local_target(to_grid(p,self.cfg),np.log(abs(g)),w,self.cfg);self.assertEqual(hits,3)
        restored=np.array(w['mid'])+t['coord']*np.array(w['half'])
        np.testing.assert_allclose(signed_delta(restored,to_grid(p,self.cfg),self.cfg.grid_shape),0,atol=1e-10)
    def test_coherent_equivalent_and_virtual_error(self):
        p=from_grid(np.array([[4,3],[4,3]]),self.cfg)
        lab=make_labels(p,np.array([1+2j,-.3-.5j]),np.zeros(2,bool),self.cfg,self.args)[0]
        self.assertAlmostEqual(lab['gain_real'],.7);self.assertAlmostEqual(lab['gain_imag'],1.5)
        np.testing.assert_allclose(gram(p,p,self.cfg),8)
        lab=make_labels(p,np.array([1,-1]),np.zeros(2,bool),self.cfg,self.args)[0];self.assertIsNone(lab['equivalent_nmse'])
        p=from_grid(np.array([[4.1,3],[4.4,3.3]]),self.cfg);g=np.array([1,.6j])
        med=make_labels(p,g,np.zeros(2,bool),self.cfg,self.args)[0];self.args.cluster_label='virtual_ls'
        fit=make_labels(p,g,np.zeros(2,bool),self.cfg,self.args)[0];self.assertLessEqual(fit['equivalent_error'],med['equivalent_error']+1e-9)
        h=synthesize(p,g,self.cfg);q=np.array(fit['params'])[None];gg=np.array([complex(fit['gain_real'],fit['gain_imag'])])
        self.assertAlmostEqual(float(np.sum(abs(h-synthesize(q,gg,self.cfg))**2)),fit['equivalent_error'],places=4)
    def test_integer_jitter_no_interpolation(self):
        x=torch.arange(128).reshape(1,8,16).repeat(2,1,1).float();rng=np.random.default_rng(42);shifts=set()
        for _ in range(50):
            patch,_,w=crop(x,{'center':[4,7],'width':[0,0]},self.cfg,1,1,rng);shifts.add(tuple(np.array(w['mid'])-[4,7]))
            self.assertTrue(torch.equal(patch,x[:,w['start'][0]:w['stop'][0]+1,w['start'][1]:w['stop'][1]+1]))
        self.assertEqual(shifts,{(a,b) for a in [-1,0,1] for b in [-1,0,1]})
    def test_variable_set_backward_empty_and_close_outputs(self):
        m=FineDetector(2,8,3);out=m([torch.randn(2,3,5),torch.randn(2,7,3)],[torch.rand(15,2),torch.rand(21,2)],torch.ones(2))
        t=[{'coord':np.array([[0,0],[.01,.01]]),'log_amp':np.array([0.,-.5])},{'coord':np.empty((0,2)),'log_amp':np.empty(0)}]
        loss,_=fine_loss(out,t);loss.backward();self.assertTrue(torch.isfinite(loss))
        pred=fine_decode(torch.tensor([[0.,0.,10.,0.],[.01,.01,10.,0.]]),{'mid':[4,5],'half':[2,2]},self.cfg,.5)
        self.assertEqual(len(pred['params']),2)
    def test_coarse_2d_3d_and_loss_components(self):
        for dim,shape in [(2,(8,16)),(3,(8,8,16))]:
            cfg=self.cfg if dim==2 else ChannelConfig('upa',(8,8),102.4e6,32,16)
            x=torch.randn(1,2,*shape);simple=Simplifier(dim,4)(x);self.assertEqual(simple.shape,x.shape)
            out=CoarseDetector(dim,4,2,True)(torch.cat([x,simple],1))
            t={'coord':np.array([[4]*(dim-1)+[5]]),'log_amp':np.array([0.]),'region_offset':np.zeros((1,dim)),'width':np.ones((1,dim))}
            loss,metrics=coarse_loss(out,[t],cfg);loss.backward();self.assertTrue(torch.isfinite(loss))
            self.assertAlmostEqual(metrics['loss'],metrics['objectness']+5*metrics['position']+.2*metrics['amplitude']+metrics['region'],places=4)
            self.assertEqual(len(decode_coarse(out,cfg,0,0,2)[0]['regions']),2)

if __name__=='__main__':unittest.main()
