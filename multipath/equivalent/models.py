import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from multipath.clusters.fast import FineDetector as BaseFine
from multipath.clusters.patches import fine_decode as base_decode,local_target
from multipath.data.physics import to_grid
from .labels import rays

class FineDetector(BaseFine):
    def __init__(self,dim,width=32,max_paths=6):
        super().__init__(dim,width,max_paths)
        self.head=torch.nn.Linear(width,dim+3) # position, confidence, real, imaginary

def fine_loss(output,targets,weight=.2):
    dim=output.shape[-1]-3;labels=torch.zeros_like(output[...,dim]);pos=[];gain=[]
    counts=[len(t['coord']) for t in targets];n=max(counts,default=0)
    if n:
        truth=output.new_zeros((len(targets),n,dim))
        for i,t in enumerate(targets):
            if counts[i]:truth[i,:counts[i]]=output.new_tensor(t['coord'])
        cost=((output[:,:,:dim,None]-truth.transpose(1,2)[:,None])**2).sum(2).detach().cpu().numpy()
        for b,t in enumerate(targets):
            if not counts[b]:continue
            pi,ti=linear_sum_assignment(cost[b,:,:counts[b]]);labels[b,pi]=1
            pos.append(F.mse_loss(output[b,pi,:dim],truth[b,ti]))
            gain.append(F.smooth_l1_loss(output[b,pi,dim+1:],output.new_tensor(t['complex_gain'])[ti]))
    obj=F.binary_cross_entropy_with_logits(output[...,dim],labels)
    position=torch.stack(pos).mean() if pos else output.sum()*0
    coefficient=torch.stack(gain).mean() if gain else output.sum()*0
    loss=obj+5*position+weight*coefficient
    return loss,dict(zip(['loss','objectness','position','complex_gain'],torch.stack([loss,obj,position,coefficient]).detach().cpu().tolist()))

def target(group,scale,window,cfg):
    p,g=rays(group,cfg) if group is not None else (np.empty((0,len(cfg.grid_shape))),np.empty(0,complex))
    t,hits=local_target(to_grid(p,cfg),np.log(np.maximum(abs(g)/scale,1e-30)),window,cfg)
    t['complex_gain']=np.stack([g.real/scale,g.imag/scale],axis=-1)
    return t,hits,len(g)

def decode(output,window,cfg,threshold):
    dim=len(cfg.grid_shape)
    gain=torch.complex(output[:,dim+1],output[:,dim+2])
    proxy=torch.cat([output[:,:dim+1],torch.log(gain.abs().clamp_min(1e-30))[:,None]],-1)
    pred=base_decode(proxy,window,cfg,threshold)
    # Same validity mask and order as the legacy decoder, including delay window.
    from multipath.clusters.labels import wrap
    v=output.detach().cpu().numpy();coord=wrap(v[:,:dim]*np.array(window['half'])+np.array(window['mid']),cfg)
    prob=1/(1+np.exp(-np.clip(v[:,dim],-60,60)));keep=(prob>=threshold)&(coord[:,-1]>=0)&(coord[:,-1]<cfg.n_delay)
    pred['gain_normalized']=gain.detach().cpu().numpy()[keep]
    return pred
