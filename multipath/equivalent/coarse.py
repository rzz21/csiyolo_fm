"""Region centers, confidence and extents; no representative-ray gain or offset."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from multipath.models.detector import Detector,PadConv
from multipath.data.physics import from_grid,grid_distance

class RegionDetector(Detector):
    def __init__(self,dim,width=8,slots=2):
        super().__init__(dim,width,slots,False)
        self.channels=2*dim+1
        self.heads=nn.ModuleList([PadConv(dim,width*s,slots*self.channels,1) for s in (1,2,4)])
        for head in self.heads:
            with torch.no_grad():
                b=head.conv.bias.reshape(slots,self.channels);b[:,dim]=-4.6;b[:,dim+1:]=0

def loss(outputs,targets,cfg,region_weight=1.):
    dim=len(cfg.grid_shape);obj_total=outputs[0].sum()*0;pos_total=obj_total;size_total=obj_total;overflow=0
    for pred in outputs:
        stride=pred.new_tensor(cfg.grid_shape)/pred.new_tensor(pred.shape[3:]);obj=torch.zeros_like(pred[:,:,dim]);positions=[];sizes=[]
        for b,t in enumerate(targets):
            scaled=torch.as_tensor(t['coord'],dtype=torch.float64,device=pred.device)/stride.double();cells=scaled.floor().long()
            for cell in torch.unique(cells,dim=0):
                ids=torch.where((cells==cell).all(-1))[0];values=pred[(b,slice(None),slice(None),*cell.tolist())]
                offsets=(scaled[ids]-cell).to(pred.dtype)
                cost=((values[:,:dim].sigmoid()[:,None]-offsets[None])**2).sum(-1)
                pi,ti=linear_sum_assignment(cost.detach().cpu().numpy());overflow+=len(ids)-len(pi)
                for j,k in zip(pi,ti):
                    obj[(b,int(j),*cell.tolist())]=1
                    positions.append(F.mse_loss(values[j,:dim].sigmoid(),offsets[k]))
                    sizes.append(F.smooth_l1_loss(F.softplus(values[j,dim+1:]),pred.new_tensor(t['width'][int(ids[k])])) )
        logits=pred[:,:,dim];prob=logits.sigmoid();pt=torch.where(obj.bool(),prob,1-prob);alpha=torch.where(obj.bool(),.25,.75)
        obj_total=obj_total+(alpha*(1-pt)**2*F.binary_cross_entropy_with_logits(logits,obj,reduction='none')).sum()/obj.sum().clamp(min=1)
        if positions:pos_total=pos_total+torch.stack(positions).mean();size_total=size_total+torch.stack(sizes).mean()
    total=obj_total+5*pos_total+region_weight*size_total
    return total,dict(loss=float(total.detach()),objectness=float(obj_total.detach()),position=float(pos_total.detach()),region=float(size_total.detach()),overflow_targets_across_scales=overflow)

def decode(outputs,cfg,threshold=.05,nms=.5,max_detections=50):
    dim=len(cfg.grid_shape);result=[]
    for b in range(outputs[0].shape[0]):
        coords=[];scores=[];widths=[]
        for pred in outputs:
            v=pred[b].movedim(1,-1);shape=pred.shape[3:];stride=v.new_tensor(cfg.grid_shape)/v.new_tensor(shape)
            grid=torch.stack(torch.meshgrid(*[torch.arange(n,device=v.device) for n in shape],indexing='ij'),-1)
            conf=v[...,dim].sigmoid();keep=conf>=threshold
            coords.append(((v[...,:dim].sigmoid()+grid)*stride)[keep].detach().cpu().numpy());scores.append(conf[keep].detach().cpu().numpy())
            widths.append(F.softplus(v[...,dim+1:][keep]).detach().cpu().numpy())
        c=np.concatenate(coords);s=np.concatenate(scores);w=np.concatenate(widths);kept=[]
        for j in np.argsort(-s,kind='stable'):
            if kept and nms>0 and np.any(np.linalg.norm(grid_distance(c[j:j+1],c[kept],cfg.grid_shape)[0],axis=-1)<nms):continue
            kept.append(j)
            if len(kept)>=max_detections:break
        regions=[dict(center=c[j].tolist(),width=np.minimum(w[j],np.asarray(cfg.grid_shape)-1).tolist()) for j in kept]
        result.append(dict(params=from_grid(c[kept],cfg),coord=c[kept],confidence=s[kept],amplitude_available=False,regions=regions))
    return result

def clean_metrics(report):
    # A region center has no physical path power or LOS-ray class.
    report['groups']={k:v for k,v in report['groups'].items() if not k.startswith('power_') and not k.endswith(('/LOS-paths','/NLOS-paths'))}
    report['evaluation_scope']='cluster_regions'
    report['notes_scope']='Matching uses region centers, not physical rays; delay/uy errors describe center localization. No amplitude prediction.'
    return report
