"""Offline moment-preserving ray compression. Never fits gains in channel space."""
import argparse, collections, csv, itertools, json, math, sys, time
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
from scipy.linalg import qr
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from multipath.data.physics import ChannelConfig, parameters, gains, to_grid, steering_grid
from multipath.clusters.labels import group_paths, signed_delta, gram, make_labels


def dense(p,g,cfg):
    f=np.arange(cfg.n_sc)*cfg.bandwidth_hz/cfg.n_sc
    return (steering_grid(p,cfg)*(g/np.sqrt(cfg.n_sc))[None,:]) @ np.exp(-2j*np.pi*p[:,0,None]*f)


def compress(p,g,cfg,order,seed=42,limit=2000,starts=5):
    begin=time.perf_counter();c=to_grid(p,cfg)
    # Same medoid and periodic box center as existing labels.
    from multipath.data.physics import grid_distance
    med=np.argmin(np.linalg.norm(grid_distance(c,c,cfg.grid_shape),axis=-1).sum(1))
    z=c[med]+signed_delta(c,c[med],cfg.grid_shape);center=(z.min(0)+z.max(0))/2
    x=(z[:,-1]-center[-1])/cfg.bandwidth_hz;y=2*(z[:,0]-center[0])/cfg.shape[0]
    sx=max(abs(x).max(),1e-30);sy=max(abs(y).max(),1e-30)
    X=x/sx;Y=y/sy
    phi=np.array([np.ones(len(p)),X,Y]+([X*X,X*Y,Y*Y] if order==2 else []))
    m=phi@g;s=np.linalg.svd(phi,compute_uv=False);tol=1e-12*s[0];rank=int(sum(s>tol));G=gram(p,p,cfg)
    energy=float(np.vdot(g,G@g).real);cache={}
    def solve(J):
        J=tuple(sorted(J))
        if J in cache:return cache[J]
        a=phi[:,J];sv=np.linalg.svd(a,compute_uv=False)
        if sv[-1]<=tol:return None
        b=np.linalg.solve(a,m) if a.shape[0]==a.shape[1] else np.linalg.lstsq(a,m,rcond=1e-12)[0]
        residual=a@b-m;scale=np.abs(phi)@abs(g)
        rel=float(np.linalg.norm(residual)/max(np.linalg.norm(m),1e-300))
        backward=float(np.max(abs(residual)/np.maximum(scale,1e-300)))
        if backward>1e-9:return None
        diff=g.copy();diff[list(J)]-=b
        error=max(float(np.vdot(diff,G@diff).real),0.)
        v=dict(J=J,b=b,error=error,cond=float(sv[0]/sv[-1]),sigma=float(sv[-1]),volume=float(np.log(sv).sum()),moment_relative=rel,moment_backward=backward,moment_rows=(abs(residual)/np.maximum(abs(m),1e-300)).tolist())
        cache[J]=v;return v
    piv=tuple(sorted(qr(phi,pivoting=True,mode='economic')[2][:rank]));initial=solve(piv)
    if initial is None:raise ValueError('QR basis fails numerical moment tolerance')
    def local(J,key):
        v=solve(J)
        while True:
            best=v
            for old in v['J']:
                for new in range(len(p)):
                    if new in v['J']:continue
                    w=solve((set(v['J'])-{old})|{new})
                    if w is not None and key(w)<key(best)-1e-14:best=w
            if best is v:return v
            v=best
    results=[]
    def record(method,v,elapsed,search):
        J=[int(j) for j in v['J']];b=v['b'];delta=g.copy();delta[J]-=b
        # Explicit complex128 full Nt x Nf residual, including all sample points.
        err=float(np.linalg.norm(dense(p,delta,cfg))**2)
        en=float(np.linalg.norm(dense(p,g,cfg))**2)
        fmax=(cfg.n_sc-1)*cfg.bandwidth_hz/cfg.n_sc;nmax=cfg.shape[0]-1
        q=2*np.pi*np.max(abs(np.array([f*x-n*y/2 for f in [0,fmax] for n in [0,nmax]])),axis=0)
        bound=math.sqrt(cfg.shape[0])/math.factorial(order+1)*(max(q)**(order+1)*sum(abs(g))+max(q[J])**(order+1)*sum(abs(b)))
        row=dict(order=order,method=method,L=len(g),rank=rank,K=len(J),compressed=len(J)<len(g),nmse=err/en,nmse_db=10*np.log10(max(err/en,1e-300)),energy=en,error=err,condition=v['cond'],min_singular=v['sigma'],rank_tolerance=tol,moment_relative=v['moment_relative'],moment_backward=v['moment_backward'],moment_row_relative=v['moment_rows'],gain_l1=float(sum(abs(b))),gain_l1_ratio=float(sum(abs(b))/sum(abs(g))),max_gain=float(max(abs(b))),Qc=float(max(q)),QJ=float(max(q[J])),bound=bound,normalized_bound=bound/math.sqrt(en),bound_satisfied=bool(math.sqrt(err)<=bound+1e-12*math.sqrt(en)),seconds=elapsed,search=search,selected=J,selected_grid=c[J].tolist(),selected_params=p[J].tolist(),gain_real=b.real.tolist(),gain_imag=b.imag.tolist(),center_grid=center.tolist(),spread=float(np.mean(np.linalg.norm(z[J,None]-z[None,J],axis=-1))),gram_dense_difference=abs(err-v['error'])/en)
        results.append(row)
    record('qr',initial,time.perf_counter()-begin,'pivot')
    t=time.perf_counter();vol=local(piv,lambda v:-v['volume']);record('max_volume',vol,time.perf_counter()-t,'1-swap')
    t=time.perf_counter();comb=math.comb(len(p),rank)
    if comb<=limit:
        best=initial
        for J in itertools.combinations(range(len(p)),rank):
            v=solve(J)
            if v is not None and v['error']<best['error']:best=v
        search='exhaustive'
    else:
        rng=np.random.default_rng(seed);seeds=[piv,vol['J']]
        for _ in range(starts):
            J=tuple(sorted(rng.choice(len(p),rank,replace=False)))
            if solve(J) is not None:seeds.append(J)
        best=min((local(J,lambda v:v['error']/max(energy,1e-300)) for J in seeds),key=lambda v:v['error']);search='multistart-1-swap'
    record('nmse',best,time.perf_counter()-t,search)
    return results


def records(root,per_scene,seed):
    # Reservoir sample metadata only; raw arrays remain in compressed source shards.
    rng=np.random.default_rng(seed);buckets=collections.defaultdict(list);counts=collections.Counter()
    for line in (root/'index.jsonl').open():
        m=json.loads(line)
        if m.get('split')=='gap':continue
        scene=m.get('scenario','unknown');counts[scene]+=1;bucket=buckets[scene]
        if per_scene<=0 or len(bucket)<per_scene:bucket.append(m)
        else:
            j=int(rng.integers(counts[scene]))
            if j<per_scene:bucket[j]=m
    chosen=sorted([m for b in buckets.values() for m in b],key=lambda m:(m['shard'],m['row']))
    return chosen,dict(counts)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data-dir',type=Path,required=True);ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--min-cluster-paths',type=int,default=4);ap.add_argument('--per-scene',type=int,default=1000);ap.add_argument('--max-channels-per-scene',type=int,default=20);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--exhaustive-limit',type=int,default=2000);ap.add_argument('--random-starts',type=int,default=5)
    a=ap.parse_args();out=a.output_dir/datetime.now().strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True);cfg=ChannelConfig();rows,source_counts=records(a.data_dir,a.per_scene,a.seed)
    manifest=json.loads((a.data_dir/'manifest.json').read_text())
    (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'run_args.json').write_text(json.dumps(dict(vars(a),data_dir=str(a.data_dir),output_dir=str(out),channel_config=cfg.to_dict(),source_counts=source_counts),indent=2))
    stats=collections.Counter();hist=collections.Counter();used=collections.Counter();results=[];channels=[];last=None
    detail=(out/'clusters.jsonl').open('w');chanfile=(out/'channels.jsonl').open('w')
    for idx,m in enumerate(rows):
        scene=m.get('scenario','unknown')
        if used[scene]>=a.max_channels_per_scene:continue
        if m['shard']!=last:
            with np.load(a.data_dir/m['shard']) as d:raws=d['raw'];offsets=d['offsets']
            last=m['shard']
        raw=raws[offsets[m['row']]:offsets[m['row']+1]];stats['channels_examined']+=1
        p=parameters(raw,cfg);g=gains(raw,m['tx_power_dbm'])
        if not np.isfinite(p).all() or not np.isfinite(g).all() or len(g)==0:stats['invalid_channel']+=1;continue
        groups=group_paths(p,cfg);hist.update(map(len,groups))
        if max(map(len,groups))<a.min_cluster_paths:stats['below_min_cluster_paths']+=1;continue
        used[scene]+=1;truth=dense(p,g,cfg);en=float(np.linalg.norm(truth)**2)
        accum={(o,method):[] for o in [1,2] for method in ['qr','max_volume','nmse']}
        baseline={k:[] for k in ['virtual_ls','medoid_ls','strongest_ls']}
        for cid,ids in enumerate(groups):
            pp=p[ids];gg=g[ids]
            for order in [1,2]:
                rr=compress(pp,gg,cfg,order,a.seed+cid,a.exhaustive_limit,a.random_starts)
                for r in rr:
                    r.update(channel=m['id'],scene=scene,cluster=cid,original_params=pp.tolist(),original_gain_real=gg.real.tolist(),original_gain_imag=gg.imag.tolist())
                    accum[order,r['method']].append((pp[r['selected']],np.array(r['gain_real'])+1j*np.array(r['gain_imag'])))
                    results.append(r);detail.write(json.dumps(r)+'\n')
            for method in baseline:
                labels=make_labels(pp,gg,np.zeros(len(gg),bool),cfg,SimpleNamespace(cluster_delay_bins=1.,cluster_spatial_bins=1.,cluster_label=method))
                for lab in labels:baseline[method].append((np.array(lab['params'])[None],np.array([complex(lab['gain_real'],lab['gain_imag'])])))
        for key,parts in list(accum.items())+[(('K1',k),v) for k,v in baseline.items()]:
            q=np.concatenate([v[0] for v in parts]);b=np.concatenate([v[1] for v in parts]);err=float(np.linalg.norm(truth-dense(q,b,cfg))**2)
            r=dict(channel=m['id'],scene=scene,order=key[0],method=key[1],nmse=err/en,energy=en,error=err);channels.append(r);chanfile.write(json.dumps(r)+'\n')
        message=f'{m["id"]}: max L={max(map(len,groups))}; evaluated channels={sum(used.values())}'
        print(message,flush=True)
        with (out/'run.log').open('a') as log:log.write(message+'\n')
    detail.close();chanfile.close()
    def summary(rr):
        v=[r['nmse'] for r in rr]
        return dict(count=len(v),mean=float(np.mean(v)) if v else None,median=float(np.median(v)) if v else None,p90=float(np.quantile(v,.9)) if v else None,pooled=sum(r['error'] for r in rr)/sum(r['energy'] for r in rr) if v else None)
    s=dict(stats=dict(stats),examined_group_histogram=dict(hist),evaluated_channels_by_scene=dict(used),groups={},channels={})
    for o in [1,2]:
        for method in ['qr','max_volume','nmse']:
            rr=[r for r in results if r['order']==o and r['method']==method]
            s['groups'][f'{o}/{method}']={kind:summary([r for r in rr if test(r)]) for kind,test in [('all',lambda r:True),('compressed',lambda r:r['compressed']),('full_rank_compressed',lambda r:r['rank']==(3 if o==1 else 6) and r['compressed'])]}
    for key in sorted(set((str(r['order']),r['method']) for r in channels)):
        s['channels']['/'.join(key)]=summary([r for r in channels if (str(r['order']),r['method'])==key])
    s['max_moment_backward']=max((r['moment_backward'] for r in results),default=0);s['bound_violations']=sum(not r['bound_satisfied'] for r in results);s['max_gain_l1_ratio']=max((r['gain_l1_ratio'] for r in results),default=0)
    (out/'summary.json').write_text(json.dumps(s,indent=2))
    if results:
        with (out/'clusters.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    from plots import plot_report
    plot_report(out,results,s)
    from analyze import analyze
    analyze(out)
    print(out)
if __name__=='__main__':main()
