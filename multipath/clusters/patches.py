"""Native integer crops: spatial axes wrap, delay pads with zeros."""
import numpy as np
import torch
from multipath.clusters.labels import signed_delta,wrap
from multipath.data.physics import from_grid


def region_window(region,cfg,context=2,jitter=0,rng=None):
    center=np.asarray(region['center'],float).copy();width=np.asarray(region['width'],float)
    if jitter:center+=(rng or np.random.default_rng()).integers(-jitter,jitter+1,size=len(center))
    # At most one complete spatial period; small predicted extents retain context.
    start=np.floor(center-width/2).astype(int)-context
    stop=np.ceil(center+width/2).astype(int)+context
    for axis,n in enumerate(cfg.grid_shape[:-1]):
        if stop[axis]-start[axis]+1>n:stop[axis]=start[axis]+n-1
    mid=(start+stop)/2;half=np.maximum((stop-start)/2,1.)
    return {'start':start.tolist(),'stop':stop.tolist(),'mid':mid.tolist(),'half':half.tolist()}


def crop(image,region,cfg,context=2,jitter=0,rng=None):
    window=region_window(region,cfg,context,jitter,rng)
    start,stop=window['start'],window['stop']
    mid,half=np.asarray(window['mid']),np.asarray(window['half'])
    vectors=[np.arange(a,b+1) for a,b in zip(start,stop)]
    patch=image
    for axis,(indices,n) in enumerate(zip(vectors,cfg.grid_shape)):
        valid=(indices>=0)&(indices<n)
        lookup=indices%n if axis<len(vectors)-1 else np.clip(indices,0,n-1)
        patch=torch.index_select(patch,axis+1,torch.as_tensor(lookup,device=patch.device))
        if axis==len(vectors)-1:
            shape=[1]*patch.ndim;shape[-1]=len(indices);patch=patch*patch.new_tensor(valid).reshape(shape)
    mesh=np.stack(np.meshgrid(*vectors,indexing='ij'),-1)
    local=((mesh-mid)/half).reshape(-1,len(mid)).astype(np.float32)
    return patch,torch.as_tensor(local,device=image.device),window


def local_target(coord,log_amp,window,cfg):
    mid=np.array(window['mid']);half=np.array(window['half']);delta=signed_delta(coord,mid,cfg.grid_shape)
    return {'coord':delta/half,'log_amp':np.asarray(log_amp)},int(np.sum(np.all(abs(delta)<=half,axis=-1)))


def fine_decode(output,window,cfg,threshold):
    v=output.detach().cpu().numpy();dim=len(cfg.grid_shape);prob=1/(1+np.exp(-np.clip(v[:,dim],-60,60)))
    coord=wrap(v[:,:dim]*np.array(window['half'])+np.array(window['mid']),cfg);params=from_grid(coord,cfg)
    keep=(prob>=threshold)&(coord[:,-1]>=0)&(coord[:,-1]<cfg.n_delay)
    if cfg.array=='upa':keep&=(params[:,1:]**2).sum(-1)<=1+1e-6
    return {'params':params[keep],'confidence':prob[keep],'log_amp':v[keep,dim+1],'amplitude_available':True}
