"""Coarse equivalent rays/regions, complex simplification and variable-size local sets."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from multipath.models.detector import Detector,Block,PadConv
from multipath.data.physics import grid_distance,from_grid


class Simplifier(nn.Module):
    def __init__(self,dim,width=8):
        super().__init__();self.encoder=Detector(dim,width,slots=1,amp=False,single_scale=True)
        self.encoder.heads=nn.ModuleList([PadConv(dim,width,2,1)])
    def forward(self,x):
        m=self.encoder;e0=m.enc0(x);e1=m.enc1(m.down1(e0));e2=m.enc2(m.down2(e1))
        u1=m.up1(torch.cat([e1,F.interpolate(e2,size=e1.shape[2:],mode='nearest')],1))
        u0=m.up0(torch.cat([e0,F.interpolate(u1,size=e0.shape[2:],mode='nearest')],1))
        return m.heads[0](u0)


class CoarseDetector(Detector):
    def __init__(self,dim,width=8,slots=2,simplify=False):
        super().__init__(dim,width,slots,True)
        self.channels=3*dim+2
        if simplify:self.enc0=Block(dim,4,width)
        self.heads=nn.ModuleList([PadConv(dim,width*s,slots*self.channels,1) for s in (1,2,4)])
        for h in self.heads:
            with torch.no_grad():
                b=h.conv.bias.reshape(slots,self.channels);b[:,dim]=-4.6;b[:,dim+2:]=0


class FineDetector(nn.Module):
    def __init__(self,dim,width=32,max_paths=3):
        super().__init__();self.dim=dim;self.max_paths=max_paths
        conv=nn.Conv2d if dim==2 else nn.Conv3d
        self.encoder=nn.Sequential(conv(2,width,3,padding=1),nn.SiLU(),conv(width,width,3,padding=1),nn.SiLU(),conv(width,width,3,padding=1),nn.SiLU())
        self.position=nn.Linear(2*dim,width)
        self.query=nn.Parameter(torch.randn(max_paths,width)*.02)
        self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(width,4,width*2,dropout=0.,batch_first=True),2)
        self.head=nn.Linear(width,dim+2)
    def forward(self,patches,coordinates,spacing):
        tokens=[]
        for patch,coord in zip(patches,coordinates):
            f=self.encoder(patch[None]).flatten(2).transpose(1,2)[0]
            pos=torch.cat([coord,spacing.expand(len(coord),-1)],-1)
            tokens.append(f+self.position(pos))
        memory=nn.utils.rnn.pad_sequence(tokens,batch_first=True)
        mask=torch.arange(memory.shape[1],device=memory.device)[None]>=torch.tensor([len(t) for t in tokens],device=memory.device)[:,None]
        query=self.query[None].expand(len(tokens),-1,-1)
        raw=self.head(self.decoder(query,memory,memory_key_padding_mask=mask))
        # Coordinates normalized by actual extracted window, including context.
        return torch.cat([raw[...,:self.dim].tanh(),raw[...,self.dim:]],-1)


def coarse_loss(outputs,targets,cfg,region_weight=1.):
    dim=len(cfg.grid_shape);obj_total=outputs[0].sum()*0;pos_total=obj_total;amp_total=obj_total;reg_total=obj_total;overflow=0
    for pred in outputs:
        stride=pred.new_tensor(cfg.grid_shape)/pred.new_tensor(pred.shape[3:]);obj=torch.zeros_like(pred[:,:,dim]);positions=[];amplitudes=[];regions=[]
        for b,t in enumerate(targets):
            # Decide cells before float32 rounding can turn 127.999996 into 128.
            coord=torch.as_tensor(t['coord'],dtype=torch.float64,device=pred.device)
            scaled=coord/stride.double();cells=scaled.floor().long()
            for cell in torch.unique(cells,dim=0):
                ids=torch.where((cells==cell).all(-1))[0];values=pred[(b,slice(None),slice(None),*cell.tolist())]
                offset=(scaled[ids]-cell).to(pred.dtype);cost=((values[:,:dim].sigmoid()[:,None]-offset[None])**2).sum(-1)
                pi,ti=linear_sum_assignment(cost.detach().cpu().numpy());overflow+=max(0,len(ids)-len(pi))
                for j,k in zip(pi,ti):
                    ix=int(ids[k]);obj[(b,int(j),*cell.tolist())]=1
                    positions.append(F.mse_loss(values[j,:dim].sigmoid(),offset[k]))
                    amplitudes.append(F.smooth_l1_loss(values[j,dim+1],pred.new_tensor(t['log_amp'][ix])))
                    regions.append(F.smooth_l1_loss(values[j,dim+2:2*dim+2],pred.new_tensor(t['region_offset'][ix]))+
                                   F.smooth_l1_loss(F.softplus(values[j,2*dim+2:]),pred.new_tensor(t['width'][ix])))
        logits=pred[:,:,dim];prob=logits.sigmoid();pt=torch.where(obj.bool(),prob,1-prob);alpha=torch.where(obj.bool(),.25,.75)
        obj_total=obj_total+(alpha*(1-pt)**2*F.binary_cross_entropy_with_logits(logits,obj,reduction='none')).sum()/obj.sum().clamp(min=1)
        if positions:pos_total=pos_total+torch.stack(positions).mean();amp_total=amp_total+torch.stack(amplitudes).mean();reg_total=reg_total+torch.stack(regions).mean()
    loss=obj_total+5*pos_total+.2*amp_total+region_weight*reg_total
    return loss,dict(loss=float(loss.detach()),objectness=float(obj_total.detach()),position=float(pos_total.detach()),amplitude=float(amp_total.detach()),region=float(reg_total.detach()),overflow_targets_across_scales=overflow)


def fine_loss(output,targets):
    dim=output.shape[-1]-2;labels=torch.zeros_like(output[...,dim]);pos=[];amp=[]
    for b,t in enumerate(targets):
        if not len(t['coord']):continue
        coord=output.new_tensor(t['coord']);cost=((output[b,:,:dim,None]-coord.T[None])**2).sum(1)
        pi,ti=linear_sum_assignment(cost.detach().cpu().numpy())
        labels[b,pi]=1;pos.append(F.mse_loss(output[b,pi,:dim],coord[ti]))
        amp.append(F.smooth_l1_loss(output[b,pi,dim+1],output.new_tensor(t['log_amp'])[ti]))
    obj=F.binary_cross_entropy_with_logits(output[...,dim],labels)
    position=torch.stack(pos).mean() if pos else output.sum()*0;amplitude=torch.stack(amp).mean() if amp else output.sum()*0
    loss=obj+5*position+.2*amplitude
    return loss,dict(loss=float(loss.detach()),objectness=float(obj.detach()),position=float(position.detach()),amplitude=float(amplitude.detach()))


def decode_coarse(outputs,cfg,threshold=.05,nms=.5,max_detections=50):
    dim=len(cfg.grid_shape);all_results=[]
    for b in range(outputs[0].shape[0]):
        coords=[];scores=[];amps=[];offsets=[];widths=[]
        for pred in outputs:
            v=pred[b].movedim(1,-1);shape=pred.shape[3:];stride=v.new_tensor(cfg.grid_shape)/v.new_tensor(shape)
            grid=torch.stack(torch.meshgrid(*[torch.arange(n,device=v.device) for n in shape],indexing='ij'),-1)
            conf=v[...,dim].sigmoid();keep=conf>=threshold
            coords.append(((v[...,:dim].sigmoid()+grid)*stride)[keep].detach().cpu().numpy());scores.append(conf[keep].detach().cpu().numpy())
            amps.append(v[...,dim+1][keep].detach().cpu().numpy());offsets.append(v[...,dim+2:2*dim+2][keep].detach().cpu().numpy());widths.append(F.softplus(v[...,2*dim+2:][keep]).detach().cpu().numpy())
        c=np.concatenate(coords);s=np.concatenate(scores);a=np.concatenate(amps);off=np.concatenate(offsets);w=np.concatenate(widths)
        params=from_grid(c,cfg);kept=[]
        for j in np.argsort(-s,kind='stable'):
            if cfg.array=='upa' and np.sum(params[j,1:]**2)>1+1e-6:continue
            if kept and nms>0 and np.any(np.linalg.norm(grid_distance(c[j:j+1],c[kept],cfg.grid_shape)[0],axis=-1)<nms):continue
            kept.append(j)
            if len(kept)>=max_detections:break
        regions=[]
        for j in kept:
            center=c[j]+off[j]
            for axis,n in enumerate(cfg.grid_shape[:-1]):center[axis]%=n
            center[-1]=np.clip(center[-1],0,cfg.n_delay-1)
            regions.append({'center':center.tolist(),'width':np.minimum(w[j],np.asarray(cfg.grid_shape)-1).tolist()})
        all_results.append({'params':params[kept],'coord':c[kept],'confidence':s[kept],'log_amp':a[kept],'amplitude_available':True,'regions':regions})
    return all_results
