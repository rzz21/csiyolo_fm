"""Batched on-device CSI synthesis for coarse and fine passes; CPU retains labels and I/O."""
import numpy as np
import torch
from multipath.data.physics import parameters,gains
from multipath.common import stable_seed

@torch.no_grad()
def synthesize_batch(path_list,gain_list,cfg,device):
    batch=len(path_list);paths=max(1,max(map(len,path_list)));dim=len(cfg.grid_shape)
    pp=np.zeros((batch,paths,dim));gg=np.zeros((batch,paths),complex)
    for i,(p,g) in enumerate(zip(path_list,gain_list)):pp[i,:len(p)]=p;gg[i,:len(g)]=g
    p=torch.as_tensor(pp,device=device);g=torch.as_tensor(gg,device=device)
    y,z=torch.meshgrid(torch.arange(cfg.shape[0],device=device,dtype=torch.float64),torch.arange(cfg.shape[1],device=device,dtype=torch.float64),indexing='ij')
    phase=y.flatten()[None,:,None]*p[:,None,:,1]
    if cfg.array=='upa':phase=phase+z.flatten()[None,:,None]*p[:,None,:,2]
    a=(torch.exp(1j*torch.pi*phase)*g[:,None,:]/np.sqrt(cfg.n_sc)).to(torch.complex64)
    freq=torch.arange(cfg.n_sc,device=device,dtype=torch.float64)*cfg.bandwidth_hz/cfg.n_sc
    d=torch.exp(-2j*torch.pi*p[:,:,0,None]*freq).to(torch.complex64)
    return torch.bmm(a,d).reshape(batch,*cfg.shape,cfg.n_sc)

@torch.no_grad()
def input_batch(data,indices,device):
    cfg=data.config;records=[];paths=[];gs=[];remove_p=[];remove_g=[]
    for index in indices:
        m,p,g,los=data.view(index);raw=data.read_raw(m)[m['input_ids']]
        ip=parameters(raw,cfg);ig=gains(raw,m['tx_power_dbm']);il=raw[:,7]==1
        if data.role=='nlos':
            if data.mode=='estimated' and il.any():
                if not hasattr(data,'los_table'):raise ValueError('GPU estimated input requires the prepared noise-free LOS table')
                estimate=data.los_table.at(index);rp,rg=estimate['params'],estimate['gain']
            else:rp,rg=ip[il],ig[il]
            keep=~los
        else:rp,rg=np.empty((0,len(cfg.grid_shape))),np.empty(0,complex);keep=np.ones(len(g),bool)
        records.append(dict(meta=m,params=p[keep],gain=g[keep],los=los[keep]));paths.append(ip);gs.append(ig);remove_p.append(rp);remove_g.append(rg)
    full=synthesize_batch(paths,gs,cfg,device)
    # Compute modulus in double precision, matching the CPU RMS convention.
    power=(full.real.double().square()+full.imag.double().square()).mean(dim=(1,2,3))
    scale=power.sqrt().clamp_min(1e-30);scales=scale.cpu().numpy()
    if data.snr is not None:
        if data.mode=='estimated':raise ValueError('GPU estimated input requires noise-free inputs')
        noises=[]
        for o,s in zip(records,scales):
            rng=np.random.default_rng(stable_seed(o['meta']['id'],data.seed+data.epoch*1000003))
            std=s/np.sqrt(10**(data.snr/10)*2)
            noises.append((std*(rng.standard_normal((*cfg.shape,cfg.n_sc))+1j*rng.standard_normal((*cfg.shape,cfg.n_sc)))).astype(np.complex64))
        full=full+torch.as_tensor(np.stack(noises),device=device)
        scale=(full.real.double().square()+full.imag.double().square()).mean(dim=(1,2,3)).sqrt().clamp_min(1e-30)
        scales=scale.cpu().numpy()
    if data.role=='nlos':full=full-synthesize_batch(remove_p,remove_g,cfg,device)
    normalized=full/scale.to(torch.float32)[:,None,None,None]
    ad=torch.fft.ifft(torch.fft.fft2(normalized,dim=(1,2),norm='ortho'),dim=3,norm='ortho')
    ad=torch.fft.fftshift(ad,dim=(1,2))[...,:cfg.n_delay]
    if cfg.array=='ula':ad=ad[:,:,0]
    images=torch.stack([ad.real,ad.imag],dim=1)
    for o,s in zip(records,scales):o['scale']=float(s)
    return images,records


def samples(data,store,indices,cfg,device,chunk_size=32):
    from .engine_fast import sample_target
    unique=list(dict.fromkeys(indices));result={}
    for start in range(0,len(unique),chunk_size):
        chunk=unique[start:start+chunk_size];images,records=input_batch(data,chunk,device)
        for i,image,o in zip(chunk,images,records):result[i]=(image,o,sample_target(data,store,i,o))
    return result
