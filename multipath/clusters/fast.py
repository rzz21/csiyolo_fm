"""Optional batched fine execution; parameter names and loss definitions stay unchanged."""
from collections import OrderedDict
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from .models import FineDetector as LegacyFine
from multipath.data.dataset import dataset_from_args as original_dataset
from multipath.data.disk_cache import DiskLabels

class FineDetector(LegacyFine):
    padding_ratio=2.
    padded_cells=262144
    def forward(self,patches,coordinates,spacing):
        shapes=[tuple(p.shape[1:]) for p in patches];features=[None]*len(patches)
        def encode(ids):
            shape=np.max([shapes[i] for i in ids],axis=0)
            cells=len(ids)*int(np.prod(shape));real=sum(int(np.prod(shapes[i])) for i in ids)
            if len(ids)>1 and (cells>self.padded_cells or cells>self.padding_ratio*real):
                axis=int(np.argmax(np.ptp(np.array([shapes[i] for i in ids]),axis=0)))
                ids=sorted(ids,key=lambda i:shapes[i][axis]);mid=len(ids)//2
                encode(ids[:mid]);encode(ids[mid:]);return
            padded=[];masks=[]
            for i in ids:
                padding=tuple(x for n,m in reversed(list(zip(shapes[i],shape))) for x in (0,int(m-n)))
                padded.append(F.pad(patches[i],padding))
                masks.append(F.pad(torch.ones_like(patches[i][:1]),padding))
            x=torch.stack(padded);mask=torch.stack(masks)
            for layer in self.encoder:
                x=layer(x)
                if isinstance(layer,torch.nn.SiLU):x=x*mask
            for j,i in enumerate(ids):features[i]=x[(j,slice(None),*(slice(0,n) for n in shapes[i]))].flatten(1).T
        encode(list(range(len(patches))))
        tokens=[f+self.position(torch.cat([c,spacing.expand(len(c),-1)],-1)) for f,c in zip(features,coordinates)]
        memory=torch.nn.utils.rnn.pad_sequence(tokens,batch_first=True)
        mask=torch.arange(memory.shape[1],device=memory.device)[None]>=torch.tensor([len(t) for t in tokens],device=memory.device)[:,None]
        raw=self.head(self.decoder(self.query[None].expand(len(tokens),-1,-1),memory,memory_key_padding_mask=mask))
        return torch.cat([raw[...,:self.dim].tanh(),raw[...,self.dim:]],-1)

def fine_loss(output,targets):
    dim=output.shape[-1]-2;labels=torch.zeros_like(output[...,dim]);pos=[];amp=[]
    counts=[len(t['coord']) for t in targets];n=max(counts,default=0)
    if n:
        truth=output.new_zeros((len(targets),n,dim))
        for i,t in enumerate(targets):
            if counts[i]:truth[i,:counts[i]]=output.new_tensor(t['coord'])
        costs=((output[:,:,:dim,None]-truth.transpose(1,2)[:,None])**2).sum(2).detach().cpu().numpy()
        for b,t in enumerate(targets):
            if not counts[b]:continue
            pi,ti=linear_sum_assignment(costs[b,:,:counts[b]])
            labels[b,pi]=1;pos.append(F.mse_loss(output[b,pi,:dim],truth[b,ti]))
            amp.append(F.smooth_l1_loss(output[b,pi,dim+1],output.new_tensor(t['log_amp'])[ti]))
    obj=F.binary_cross_entropy_with_logits(output[...,dim],labels)
    position=torch.stack(pos).mean() if pos else output.sum()*0
    amplitude=torch.stack(amp).mean() if amp else output.sum()*0
    loss=obj+5*position+.2*amplitude
    values=torch.stack([loss,obj,position,amplitude]).detach().cpu().tolist()
    return loss,dict(zip(['loss','objectness','position','amplitude'],values))

class CachedLOS:
    def __init__(self,estimator,path):self.estimator=estimator;self.db=DiskLabels(path);self.key=None
    def __call__(self,observed,scale):
        if self.key in self.db:
            v=self.db[self.key];return dict(params=np.array(v['params']),gain=np.array(v['real'])+1j*np.array(v['imag']),confidence=np.array(v['confidence']))
        v=self.estimator(observed,scale)
        self.db[self.key]=dict(params=v['params'].tolist(),real=v['gain'].real.tolist(),imag=v['gain'].imag.tolist(),confidence=v['confidence'].tolist())
        return v

def attach_cache(data,checkpoint):
    if data.los_estimator is None or data.snr is not None:return
    h=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    spec=dict(checkpoint=h,config=data.config.to_dict(),dataset=data.manifest['index_sha256'],sector=data.path_sector)
    # Include the exact input path selection in each record's key below.
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20]
    folder=data.root/'los_cache';folder.mkdir(exist_ok=True)
    data.los_estimator=CachedLOS(data.los_estimator,folder/f'{key}.sqlite')
    original=data.observation
    def observation(index):
        m=data.rows[index];data.los_estimator.key=m['id']+':'+str(m['input_ids'])
        return original(index)
    data.observation=observation

class SampleCache:
    def __init__(self,limit=128):self.limit=limit;self.rows=OrderedDict();self.hits=0;self.misses=0
    def get(self,key,build):
        if key in self.rows:self.hits+=1;self.rows.move_to_end(key);return self.rows[key]
        self.misses+=1;v=build()
        if self.limit:
            self.rows[key]=v
            while len(self.rows)>self.limit:self.rows.popitem(last=False)
        return v

def loss_observation(data,index):
    """Same input/targets as observation, without reconstruction-only responses."""
    from multipath.data.physics import parameters,gains,synthesize
    from multipath.common import stable_seed
    m,p,g,los=data.view(index)
    raw=data.read_raw(m)[m['input_ids']]
    ip=parameters(raw,data.config);ig=gains(raw,m['tx_power_dbm']);il=raw[:,7]==1
    full=synthesize(ip,ig,data.config,allow_delay_alias=True)
    power=float(np.mean(np.abs(full.astype(np.complex128))**2));scale=max(np.sqrt(power),1e-30)
    if data.snr is not None:
        rng=np.random.default_rng(stable_seed(m['id'],data.seed+data.epoch*1000003))
        std=np.sqrt(power/(10**(data.snr/10))/2)
        full=full+(std*(rng.standard_normal(full.shape)+1j*rng.standard_normal(full.shape))).astype(np.complex64)
        scale=max(np.sqrt(np.mean(np.abs(full.astype(np.complex128))**2)),1e-30)
    if data.role=='nlos':
        if data.mode=='estimated' and il.any():
            if isinstance(data.los_estimator,CachedLOS):data.los_estimator.key=m['id']+':'+str(m['input_ids'])
            estimate=data.los_table.at(index) if hasattr(data,'los_table') else data.los_estimator(full,scale)
            removed=synthesize(estimate['params'],estimate['gain'],data.config)
        else:removed=synthesize(ip[il],ig[il],data.config,allow_delay_alias=True)
        full=full-removed;keep=~los
    elif data.role=='los':keep=los
    else:keep=np.ones(len(g),bool)
    return dict(meta=m,params=p[keep],gain=g[keep],los=los[keep],scale=scale,observed=full)
