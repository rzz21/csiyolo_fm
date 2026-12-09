"""Deterministic complete-link groups and coherent equivalent-ray labels."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from multipath.data.physics import to_grid, from_grid, grid_distance
from multipath.common import dump_json


def signed_delta(a,b,shape):
    d=np.asarray(a)-np.asarray(b)
    d=np.array(d, dtype=float, copy=True)
    for j,n in enumerate(shape[:-1]):d[...,j]=(d[...,j]+n/2)%n-n/2
    return d


def wrap(coords,cfg):
    c=np.asarray(coords).copy()
    for j,n in enumerate(cfg.grid_shape[:-1]):c[...,j]%=n
    return c


def group_paths(params,cfg,delay_bins=1.,spatial_bins=1.):
    c=to_grid(params,cfg)
    if not len(c):return []
    dist=grid_distance(c,c,cfg.grid_shape)/np.array([spatial_bins]*(len(cfg.grid_shape)-1)+[delay_bins])
    dist=dist.max(-1);groups=[[i] for i in range(len(c))]
    while len(groups)>1:
        candidates=[(float(dist[np.ix_(a,b)].max()),tuple(a),tuple(b),i,j)
                    for i,a in enumerate(groups) for j,b in enumerate(groups) if i<j]
        distance,_,_,i,j=min(candidates)
        if distance>=1:break
        groups[i]=sorted(groups[i]+groups[j]);groups.pop(j)
    return sorted(groups,key=lambda g:g[0])


def gram(a,b,cfg):
    """a(q)^H a(p), with the project's 1/sqrt(K) frequency normalization."""
    a=np.asarray(a);b=np.asarray(b)
    result=np.ones((len(a),len(b)),complex)
    for axis,n in [(1,cfg.shape[0])]+([(2,cfg.shape[1])] if cfg.array=='upa' else []):
        diff=b[None,:,axis]-a[:,None,axis]
        result*=np.exp(1j*np.pi*diff[...,None]*np.arange(n)).sum(-1)
    diff=b[None,:,0]-a[:,None,0]
    result*=np.exp(-2j*np.pi*diff[...,None]*np.arange(cfg.n_sc)*cfg.bandwidth_hz/cfg.n_sc).mean(-1)
    return result


def power_weighted_ray(params,gain):
    """Arithmetic power-weighted physical coordinates; coherent gain sum, no LS."""
    power=np.abs(gain)**2
    if power.sum()<=0:raise ValueError('Power-weighted center requires positive total path power')
    return np.sum(params*(power/power.sum())[:,None],axis=0),complex(np.sum(gain))


def make_labels(params,gain,los,cfg,args):
    coord=to_grid(params,cfg);out=[]
    for ids in group_paths(params,cfg,args.cluster_delay_bins,args.cluster_spatial_bins):
        p=params[ids];g=gain[ids];c=coord[ids]
        distances=grid_distance(c,c,cfg.grid_shape)/np.array([args.cluster_spatial_bins]*(len(cfg.grid_shape)-1)+[args.cluster_delay_bins])
        med=int(np.argmin(np.linalg.norm(distances,axis=-1).sum(1)));strong=int(np.argmax(abs(g)))
        unwrapped=c[med]+signed_delta(c,c[med],cfg.grid_shape)
        lo,hi=unwrapped.min(0),unwrapped.max(0);center=(lo+hi)/2
        energy=max(float(np.vdot(g,gram(p,p,cfg)@g).real),0.)
        norm=float(np.prod(cfg.shape))
        def fit(q):
            z=(gram(q[None],p,cfg)@g)[0]/norm
            error=max(energy-abs(z)**2*norm,0.)
            return z,error
        q=p[strong if args.cluster_label=='strongest_ls' else med].copy()
        if args.cluster_label=='virtual_ls' and len(ids)>1:
            lower=lo-.5;upper=hi+.5;lower[-1]=max(lower[-1],0);upper[-1]=min(upper[-1],cfg.n_delay-1e-6)
            def physical(v):return from_grid(wrap(np.asarray(v)[None],cfg),cfg)[0]
            def objective(v):return fit(physical(v))[1]/max(energy,1e-30)
            constraints=[]
            if cfg.array=='upa':constraints=[{'type':'ineq','fun':lambda v:1-np.sum(physical(v)[1:]**2)}]
            options=[(fit(q)[1],q)]
            for initial in [unwrapped[med],unwrapped[strong],center]:
                result=minimize(objective,initial,method='SLSQP',bounds=list(zip(lower,upper)),constraints=constraints,options={'maxiter':80,'ftol':1e-10})
                candidate=physical(result.x)
                if cfg.array=='ula' or np.sum(candidate[1:]**2)<=1+1e-8:options.append((fit(candidate)[1],candidate))
            q=min(options,key=lambda x:x[0])[1]
        if args.cluster_label=='power_weighted':
            q,z=power_weighted_ray(p,g)
            cross=(gram(q[None],p,cfg)@g)[0]
            error=max(float(energy+abs(z)**2*norm-2*np.real(np.conj(z)*cross)),0.)
        else:z,error=fit(q)
        if len(ids)==1:z=g[0];error=0.
        out.append({'members':ids,'params':q.tolist(),'gain_real':float(z.real),'gain_imag':float(z.imag),
                    'center':wrap(center,cfg).tolist(),'width':(hi-lo).tolist(),'num_paths':len(ids),
                    'member_los':los[ids].tolist(),'energy':energy,'equivalent_error':error,
                    'equivalent_nmse':error/energy if energy>1e-30 else None})
    return out


def label_spec(data,args):
    from multipath.equivalent import enabled
    extra={}
    if enabled(args):
        extra={k:getattr(args,k) for k in ['coarse_target','cluster_target','moment_order','moment_selection','moment_exhaustive_limit','moment_random_starts','seed']}
    return {**extra,'version':1,'index_sha256':data.manifest['index_sha256'],'channel_config':data.config.to_dict(),
            'delay_window_policy':getattr(args,'delay_window_policy','input'),'path_sector':getattr(args,'path_sector','front'),'input_power_threshold_db':getattr(args,'input_power_threshold_db','inherit'),'target_power_threshold_db':getattr(args,'target_power_threshold_db','inherit'),
            'power_threshold_db':args.power_threshold_db,'max_paths':args.max_paths,'separable_only':args.separable_only,
            'role':data.role,'label':'region-center' if enabled(args) else args.cluster_label,'delay_bins':args.cluster_delay_bins,'spatial_bins':args.cluster_spatial_bins}


class LabelStore:
    def __init__(self,data,args):
        spec=json.loads(json.dumps(label_spec(data,args)));key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
        self.path=Path(args.cluster_label_dir) if args.cluster_label_dir else data.root/'clusters'/data.config.array/key
        self.path.mkdir(parents=True,exist_ok=True)
        meta=self.path/'manifest.json'
        if meta.exists() and json.loads(meta.read_text())!=spec:raise ValueError('Cluster label configuration differs; choose another label directory')
        dump_json(meta,spec);self.rows={}
        self.file=self.path/'labels.jsonl'
        self.disk = getattr(args,'disk_cache',False)
        if self.disk:
            from multipath.data.disk_cache import DiskLabels
            self.rows=DiskLabels(self.path/'labels.sqlite')
        if self.file.exists() and not self.disk:
            for line in self.file.open():
                r=json.loads(line);self.rows[r['id']]=r
        self.args=args

    def get(self,data,index):
        meta,p,g,los=data.view(index);uid=meta['id']
        if uid not in self.rows:
            ids=np.flatnonzero(~los) if data.role=='nlos' else np.arange(len(p))
            from multipath.equivalent import enabled
            label_args=self.args
            if enabled(self.args):
                from types import SimpleNamespace
                label_args=SimpleNamespace(**(vars(self.args)|{'cluster_label':'medoid_ls'}))
            record={'id':uid,'path_indices':ids.tolist(),'groups':make_labels(p[ids],g[ids],los[ids],data.config,label_args)}
            from multipath.equivalent import enabled
            if enabled(self.args):
                from multipath.equivalent.labels import augment
                augment(record['groups'],p[ids],g[ids],data.config,self.args,uid)
            if not self.disk:
                with self.file.open('a') as stream:stream.write(json.dumps(record,allow_nan=False)+'\n')
            self.rows[uid]=record
        return self.rows[uid]
