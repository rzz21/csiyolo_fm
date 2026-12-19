"""Full validation cascade confidence sweep: one network forward per channel, bounded metric memory."""
import argparse,collections,csv,json,math,os,shutil,signal,sys,tempfile,time
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.paths import relocate
from multipath.common import dump_json,set_seed,start_run_log
from multipath.clusters.engine_fast import load_model,coarse_predict,predict_fine,truth_target
from multipath.data.dataset import dataset_from_args
from multipath.data.physics import ChannelConfig,angle_delay,fit_gains,synthesize
from multipath.inference.los import attach_estimator
from multipath.clusters.los_table import prepare_los_table
from multipath.metrics.paths import Accumulator,match

class Moments:
    def __init__(self):self.n=0;self.absolute=0.;self.square=0.
    def append(self,x):self.n+=1;self.absolute+=abs(x);self.square+=x*x

class OnlineAccumulator(Accumulator):
    """Same matching/error rules as Accumulator, without AP or per-ray error arrays."""
    def __init__(self,cfg,delay_tol_ns=10.,spatial_tol_bins=1.):
        super().__init__(cfg,delay_tol_ns,spatial_tol_bins)
        original=self.groups.default_factory
        self.groups=collections.defaultdict(lambda:{k:Moments() if isinstance(v,list) else v for k,v in original().items()})
    def update(self,pred,target):
        p,t=pred['params'],target['params'];pairs=match(p,t,self.config,self.delay_tol_ns,self.spatial_tol_bins)
        meta=target['meta'];group='LOS-present' if meta['effective_has_los'] else 'NLOS-only';n=meta['num_paths']
        count=f'paths_{n}' if n<=3 else ('paths_4-5' if n<=5 else 'paths_6plus')
        for name in ['all',group,count,'near_pairs' if meta['near_pairs'] else 'separated']:
            self._add(name,pred,target,pairs,np.arange(len(p)),np.arange(len(t)))
        for klass in [True,False]:
            ids=np.flatnonzero(target['los']==klass)
            if not len(ids):continue
            sub=pairs[np.isin(pairs[:,1],ids)] if len(pairs) else pairs
            excluded=pairs[~np.isin(pairs[:,1],ids),0] if len(pairs) else []
            self._add(group+('/LOS-paths' if klass else '/NLOS-paths'),pred,target,sub,np.setdiff1d(np.arange(len(p)),excluded),ids)
        if len(t):
            rel=20*np.log10(np.maximum(abs(target['gain']),1e-30)/max(target.get('reference_amplitude',abs(target['gain']).max()),1e-30))
            for lo,hi,name in [(-10,1,'power_0_to_-10dB'),(-20,-10,'power_-10_to_-20dB'),(-1e9,-20,'power_below_-20dB')]:
                ids=np.flatnonzero((rel>=lo)&(rel<hi))
                if len(ids):
                    sub=pairs[np.isin(pairs[:,1],ids)] if len(pairs) else pairs
                    self._add(name,pred,target,sub,sub[:,0],ids)
        return pairs
    def summary(self):
        rows={}
        for name,g in self.groups.items():
            tp,fp,fn=g['tp'],g['fp'],g['fn'];r={k:g[k] for k in ['links','tp','fp','fn']}
            r.update(precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,count_mae=g['count_abs_error'].absolute/g['count_abs_error'].n)
            for k,v in g.items():
                if isinstance(v,Moments) and k!='count_abs_error':r[k+'_mae']=v.absolute/v.n if v.n else None;r[k+'_rmse']=math.sqrt(v.square/v.n) if v.n else None
            if name.startswith('power_'):r['precision']=r['f1']=r['count_mae']=None
            rows[name]=r
        return dict(groups=rows,ap=None,pr_curve=None,notes='Fixed-threshold gated matching; AP omitted to bound memory during full-data multi-threshold sweep.')


def protect_data(source):
    """Hard-link immutable shards on the same filesystem so training cleanup cannot remove them."""
    cache=Path(tempfile.mkdtemp(prefix='fine_truth_sweep_',dir=source.parent.parent))
    try:
        for path in [source/'index.jsonl',source/'manifest.json',*source.glob('paths*.npz')]:os.link(path,cache/path.name)
        # Tables can be opened r+ by the existing helper: copy rather than sharing writable inodes.
        if (source/'los_tables').exists():shutil.copytree(source/'los_tables',cache/'los_tables')
        return cache
    except BaseException:
        shutil.rmtree(cache);raise


def equivalent_target(o,cfg,args):
    from multipath.clusters.labels import group_paths
    from multipath.equivalent.labels import augment,all_rays
    p,g=o['params'],o['gain']
    groups=[dict(members=m) for m in group_paths(p,cfg,args.cluster_delay_bins,args.cluster_spatial_bins)]
    augment(groups,p,g,cfg,args,o['meta']['id'])
    q,b=all_rays(groups,cfg)
    return dict(params=q,gain=b,los=np.zeros(len(b),bool),meta=o['meta'],scale=o['scale'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--data-dir',type=Path)
    p.add_argument('--fine-stage',choices=['fine_truth','fine_predicted'],default='fine_truth')
    p.add_argument('--device',default='cuda:0');p.add_argument('--threads',type=int,default=2);p.add_argument('--sample-num',type=int,default=-1)
    p.add_argument('--thresholds',nargs='+',type=float,default=[.01,.03,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.6,.7,.8])
    p.add_argument('--fit-complex-gain',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--progress-every',type=int,default=1000)
    a=p.parse_args();thresholds=sorted(set(a.thresholds))
    if a.progress_every<1:p.error('--progress-every must be positive')
    if not thresholds or min(thresholds)<0 or max(thresholds)>1:p.error('thresholds must be in [0,1]')
    run=a.run.resolve();flow=relocate(json.loads((run/'workflow.json').read_text()));saved=SimpleNamespace(**flow['args'])
    moment=getattr(saved,'cluster_target','true-paths')=='moment-equivalent'
    if moment and saved.model_role!='all-path':
        p.error('Moment sweeps currently require all-path')
    if not moment and saved.cluster_route!='direct':
        p.error('Legacy sweeps require direct')
    selection=json.loads((run/'coarse_selection.json').read_text())['selected']
    saved.coarse_conf_thres=selection['conf'];saved.coarse_nms_distance=selection['nms'];saved.fine_conf_thres=min(thresholds)
    source=Path(a.data_dir or saved.data_dir)
    expected=flow['data_index_sha256']
    if not a.data_dir and not (source/'manifest.json').exists():
        for manifest in source.parent.parent.glob('*/paths/manifest.json'):
            if json.loads(manifest.read_text())['index_sha256']==expected:
                source=manifest.parent
                break
    out=run/a.fine_stage/'cascade_sweep'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
    start_run_log(out);(out/'checkpoints').mkdir()
    for stage in ['coarse',a.fine_stage]+(['simplify'] if saved.cluster_route=='simplify' else []):
        shutil.copyfile(run/stage/'best.pt',out/'checkpoints'/f'{stage}.pt')
    if saved.los_mode=='estimated':
        shutil.copyfile(saved.los_checkpoint,out/'checkpoints/los.pt');saved.los_checkpoint=str(out/'checkpoints/los.pt')
    set_seed(saved.seed,a.threads);device=torch.device(a.device)
    coarse,cs=load_model(out/'checkpoints/coarse.pt',device);fine,fs=load_model(out/'checkpoints'/f'{a.fine_stage}.pt',device);cfg=ChannelConfig(**cs['channel_config'])
    simplifier=load_model(out/'checkpoints/simplify.pt',device)[0] if saved.cluster_route=='simplify' else None
    rebuild=not a.data_dir and not (source/'manifest.json').exists()
    if rebuild:
        source.parent.parent.mkdir(parents=True,exist_ok=True)
        cache=Path(tempfile.mkdtemp(prefix='cascade_sweep_',dir=source.parent.parent))
    else:
        if json.loads((source/'manifest.json').read_text())['index_sha256']!=expected:
            raise ValueError('Sweep dataset differs from training index')
        cache=protect_data(source)
    saved.data_dir=str(cache/'paths' if rebuild else cache)
    saved.disk_cache=True
    status=dict(status='running',data_cache=str(cache),processed=0,cleanup_complete=False)
    dump_json(out/'status.json',status)
    dump_json(out/'run_args.json',dict(run=str(run),source_data=str(source),thresholds=thresholds,split='val',sample_num=a.sample_num,seed=saved.seed,fit_complex_gain=a.fit_complex_gain,device=a.device,coarse_epoch=cs['epoch']+1,fine_stage=a.fine_stage,regenerated=rebuild,**{a.fine_stage+'_epoch':fs['epoch']+1},coarse_selection=selection,configuration=vars(saved)))
    old={s:signal.getsignal(s) for s in [signal.SIGTERM,signal.SIGINT]}
    def stop(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    for s in old:signal.signal(s,stop)
    try:
        if rebuild:
            from multipath.data.pretrain_storage import prepare_pretrain
            launch=SimpleNamespace(**relocate(json.loads((run/'launch_args.json').read_text())))
            for key in ('bandwidth_hz','n_delay','target_power_threshold_db','delay_window_policy'):
                setattr(launch,key,getattr(saved,key))
            manifest=prepare_pretrain(launch,saved.data_dir,cache)
            if manifest['index_sha256']!=expected:
                raise ValueError('Regenerated dataset differs from training index')
        print(f'Cascade: {a.fine_stage}/best.pt, data={saved.data_dir}',flush=True)
        data=dataset_from_args(saved,cfg,'val',sample_num=a.sample_num);attach_estimator(data,saved.los_checkpoint,device);prepare_los_table(data,saved.los_checkpoint,getattr(saved,'los_prepare_batch_size',128))
        if not len(data):raise ValueError('No validation samples')
        nlos=data.role=='nlos';acc=[OnlineAccumulator(cfg,getattr(saved,'delay_tol_ns',10.),getattr(saved,'spatial_tol_bins',1.)) for _ in thresholds];full=[OnlineAccumulator(cfg,getattr(saved,'delay_tol_ns',10.),getattr(saved,'spatial_tol_bins',1.)) for _ in thresholds];fitted=[OnlineAccumulator(cfg,getattr(saved,'delay_tol_ns',10.),getattr(saved,'spatial_tol_bins',1.)) for _ in thresholds]
        sums=np.zeros((len(thresholds),2));counts=np.zeros_like(sums);empty=np.zeros(len(thresholds),int);start=time.time()
        network_sum=np.zeros(len(thresholds))
        network_count=np.zeros(len(thresholds),int)
        def save(done):
            rows=[]
            for j,threshold in enumerate(thresholds):
                report=acc[j].summary();merged=full[j].summary() if nlos else report
                ce=float(sums[j,0]/counts[j,0]) if counts[j,0] else None;fe=float(sums[j,1]/counts[j,1]) if counts[j,1] else None
                report.update(all_path_metrics=merged if nlos else None,mean_clean_csi_nmse=ce,mean_full_clean_csi_nmse=fe,fitted_amplitude_metrics=fitted[j].summary()['groups'] if a.fit_complex_gain else None,
                    threshold=threshold,processed_samples=status['processed'],complete=done,empty_fine_channels=int(empty[j]),region_source='predicted',split='val')
                if moment:
                    network=float(network_sum[j]/network_count[j]) if network_count[j] else None
                    for groups in (report['groups'],report['fitted_amplitude_metrics'] or {}):
                        for name in list(groups):
                            if name.endswith(('/LOS-paths','/NLOS-paths')):del groups[name]
                    report.update(evaluation_scope='moment_equivalent_labels',gain_source='network_real_imaginary',
                                  mean_clean_csi_nmse=network,mean_full_clean_csi_nmse=network,
                                  mean_fitted_clean_csi_nmse=ce,mean_fitted_full_clean_csi_nmse=fe)
                folder=out/f'thr{threshold:g}';folder.mkdir(exist_ok=True);dump_json(folder/'metrics.json',report)
                row=dict(threshold=threshold,processed=status['processed'],complete=done,empty_fine_channels=int(empty[j]),clean_csi_nmse=ce,full_csi_nmse=fe)
                if moment:
                    row.update(clean_csi_nmse=network,full_csi_nmse=network,fitted_full_csi_nmse=fe)
                for prefix,m in [('primary',report['groups'].get('all',{})),('full',merged['groups'].get('all',{}))]:
                    for k in ['precision','recall','f1','delay_ns_mae','delay_ns_rmse','uy_mae','uy_rmse','amplitude_db_mae','amplitude_db_rmse']:row[prefix+'_'+k]=m.get(k)
                rows.append(row)
            dump_json(out/'summary.json',rows)
            with (out/'summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            if done:
                best=dict(best_full_f1=max(rows,key=lambda r:r['full_f1'] or 0),best_primary_f1=max(rows,key=lambda r:r['primary_f1'] or 0))
                if moment and a.fit_complex_gain:best['best_fitted_full_nmse']=min(rows,key=lambda r:r['fitted_full_csi_nmse'])
                if moment or a.fit_complex_gain:best['best_full_nmse']=min(rows,key=lambda r:r['full_csi_nmse'])
                dump_json(out/'best.json',best)
        for i in range(len(data)):
            o=data.observation(i);ad=angle_delay(o['observed']/o['scale'],cfg);image=torch.from_numpy(np.stack([ad.real,ad.imag]).astype(np.float32)).to(device)
            if simplifier is not None:
                with torch.no_grad():image=simplifier(image[None])[0]
            cp=coarse_predict(coarse,None,image[None],cfg,saved)[0];pred,_=predict_fine(fine,image,cp['regions'],cfg,saved)
            target=equivalent_target(o,cfg,saved) if moment else truth_target(o)
            network_cache={}
            ft=dict(target,params=o['full_params'],gain=o['full_gain'],los=o['full_los']);fit_cache={}
            for j,threshold in enumerate(thresholds):
                keep=pred['confidence']>=threshold;pr={k:pred[k][keep] for k in ['params','confidence','log_amp']};pr['amplitude_available']=True;empty[j]+=int(not keep.any());acc[j].update(pr,target)
                if moment:
                    key=tuple(np.flatnonzero(keep))
                    if key not in network_cache:
                        h=synthesize(pr['params'],pred['gain_normalized'][keep]*o['scale'],cfg)
                        ref=o['full_clean'].astype(complex)
                        power=float(np.sum(abs(ref)**2))
                        network_cache[key]=float(np.sum(abs(h-ref)**2))/power if power else None
                    if network_cache[key] is not None:
                        network_sum[j]+=network_cache[key]
                        network_count[j]+=1
                final=pr
                if nlos:
                    lp=o['los_estimate'];final=dict(params=np.concatenate([lp['params'],pr['params']]),confidence=np.r_[lp['confidence'],pr['confidence']],log_amp=np.r_[np.log(np.maximum(abs(lp['gain'])/o['scale'],1e-30)),pr['log_amp']],amplitude_available=True)
                    full[j].update(final,ft)
                if a.fit_complex_gain:
                    key=tuple(np.flatnonzero(keep))
                    if key not in fit_cache:
                        g,_=fit_gains(o['full_observed'] if nlos else o['observed'],final['params'],cfg);pg=g[len(o['los_estimate']['params']):] if nlos else g
                        values=[]
                        for h,truth in [(synthesize(pr['params'],pg,cfg),o['clean'])]+([(synthesize(final['params'],g,cfg),o['full_clean'])] if nlos else []):
                            den=float(np.sum(abs(truth.astype(complex))**2));values.append(float(np.sum(abs(h.astype(complex)-truth)**2))/den if den else None)
                        if not nlos:values.append(values[0])
                        fit_cache[key]=(g,values)
                    g,values=fit_cache[key]
                    for k,v in enumerate(values):
                        if v is not None:sums[j,k]+=v;counts[j,k]+=1
                    fitted[j].update(dict(final,log_amp=np.log(np.maximum(abs(g)/o['scale'],1e-30))),ft if nlos else target)
            status['processed']=i+1
            if (i+1)%a.progress_every==0:
                save(False);dump_json(out/'status.json',status);print(f'Validation {i+1}/{len(data)}; elapsed={time.time()-start:.1f}s; thresholds={len(thresholds)}',flush=True)
        save(True);status['status']='complete'
    except BaseException as e:status.update(status='failed',error=repr(e));raise
    finally:
        shutil.rmtree(cache);status['cleanup_complete']=True;dump_json(out/'status.json',status)
        for s,h in old.items():signal.signal(s,h)
    print(f'Sweep complete: {out}',flush=True)

if __name__=='__main__':main()
