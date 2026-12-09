"""Moment-space solves only; CSI Gram matrix is used to select positions, never gains."""
import itertools, math
import numpy as np
from scipy.linalg import qr
from multipath.data.physics import to_grid, grid_distance
from multipath.clusters.labels import signed_delta, gram


def equivalent_rays(p, g, cfg, order=2, selection='nmse', exhaustive_limit=2000, random_starts=5, seed=42):
    if cfg.array != 'ula':raise ValueError('Moment-equivalent targets currently support ULA only')
    c=to_grid(p,cfg)
    med=np.argmin(np.linalg.norm(grid_distance(c,c,cfg.grid_shape),axis=-1).sum(1))
    z=c[med]+signed_delta(c,c[med],cfg.grid_shape)
    center=(z.min(0)+z.max(0))/2
    x=(z[:,-1]-center[-1])/cfg.bandwidth_hz;y=2*(z[:,0]-center[0])/cfg.shape[0]
    X=x/max(abs(x).max(),1e-30);Y=y/max(abs(y).max(),1e-30)
    phi=np.array([np.ones(len(p)),X,Y]+([X*X,X*Y,Y*Y] if order==2 else []))
    m=phi@g;s=np.linalg.svd(phi,compute_uv=False);tol=1e-12*s[0];rank=int(sum(s>tol))
    if rank==len(g):
        return dict(params=p.tolist(),gain_real=g.real.tolist(),gain_imag=g.imag.tolist(),selected=list(range(len(g))),rank=rank,nmse=0.,condition=float(s[0]/s[-1]),moment_backward=0.)
    G=gram(p,p,cfg);energy=max(float(np.vdot(g,G@g).real),1e-300);cache={}
    def solve(ids):
        ids=tuple(sorted(int(j) for j in ids))
        if ids in cache:return cache[ids]
        a=phi[:,ids];sv=np.linalg.svd(a,compute_uv=False)
        if sv[-1]<=tol:return None
        b=np.linalg.solve(a,m) if a.shape[0]==a.shape[1] else np.linalg.lstsq(a,m,rcond=1e-12)[0]
        backward=float(np.max(abs(a@b-m)/np.maximum(abs(phi)@abs(g),1e-300)))
        if backward>1e-9:return None
        delta=g.copy();delta[list(ids)]-=b
        v=dict(ids=ids,gain=b,nmse=max(float(np.vdot(delta,G@delta).real),0.)/energy,
               volume=float(np.log(sv).sum()),condition=float(sv[0]/sv[-1]),moment_backward=backward)
        cache[ids]=v;return v
    initial=solve(qr(phi,pivoting=True,mode='economic')[2][:rank])
    if initial is None:raise ValueError('QR basis fails numerical moment matching tolerance')
    def local(v,key):
        while True:
            best=v
            for old in v['ids']:
                for new in range(len(p)):
                    if new in v['ids']:continue
                    w=solve((set(v['ids'])-{old})|{new})
                    if w is not None and key(w)<key(best)-1e-14:best=w
            if best is v:return v
            v=best
    best=initial
    if selection in ('max-volume','nmse'):
        volume=local(initial,lambda v:-v['volume']);best=volume
    if selection=='nmse':
        if math.comb(len(p),rank)<=exhaustive_limit:
            for ids in itertools.combinations(range(len(p)),rank):
                v=solve(ids)
                if v is not None and v['nmse']<best['nmse']:best=v
        else:
            rng=np.random.default_rng(seed);starts=[initial,volume]
            for _ in range(random_starts):
                v=solve(rng.choice(len(p),rank,replace=False))
                if v is not None:starts.append(v)
            best=min((local(v,lambda a:a['nmse']) for v in starts),key=lambda a:a['nmse'])
    return dict(params=p[list(best['ids'])].tolist(),gain_real=best['gain'].real.tolist(),gain_imag=best['gain'].imag.tolist(),
                selected=list(best['ids']),rank=rank,nmse=best['nmse'],condition=best['condition'],moment_backward=best['moment_backward'])
