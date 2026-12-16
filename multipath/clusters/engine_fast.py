"""Train one pipeline directory; infer clusters and local paths using original CSI."""
from multipath.paths import relocate
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from multipath.common import config_from_args,run_output_dir,start_run_log,dump_json,set_seed,method_name,stable_seed
from multipath.data.dataset import dataset_from_args
from multipath.data.physics import ChannelConfig,to_grid,from_grid,synthesize,angle_delay,fit_gains
from multipath.inference.los import attach_estimator
from multipath.metrics.paths import Accumulator,match
from collections import Counter
from multipath.metrics.weak_paths import classify_weak
from .config import validate
from multipath.equivalent import enabled as moment_mode
from multipath.equivalent.config import check_checkpoint
from .labels import LabelStore,signed_delta
from .models import Simplifier,CoarseDetector,FineDetector,coarse_loss,fine_loss,decode_coarse
from .patches import region_window,crop,local_target,fine_decode
from .fast import FineDetector,fine_loss,SampleCache,attach_cache,loss_observation


def device_for(name):return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name=='auto' else name)


def create_model(stage,args,cfg):
    dim=len(cfg.grid_shape)
    if stage=='simplify':return Simplifier(dim,args.hidden_width)
    if stage=='coarse' and moment_mode(args):
        from multipath.equivalent.coarse import RegionDetector
        return RegionDetector(dim,args.hidden_width,args.slots)
    if stage=='coarse':return CoarseDetector(dim,args.hidden_width,args.slots,args.cluster_route=='simplify' and not moment_mode(args))
    cls=FineDetector
    if moment_mode(args):
        from multipath.equivalent.models import FineDetector as cls
    model=cls(dim,args.fine_width,args.fine_max_paths)
    model.padding_ratio=getattr(args,'fine_padding_ratio',2.)
    model.padded_cells=getattr(args,'fine_padded_cells',262144)
    return model


def load_model(path,device):
    state=relocate(torch.load(path,map_location='cpu',weights_only=False))
    args=SimpleNamespace(**state['args']);cfg=ChannelConfig(**state['channel_config'])
    if moment_mode(args) and getattr(args,'coarse_target',None)!='region-center-v1':raise ValueError('Previous moment coarse uses representative rays; retrain the new region-center pipeline')
    model=create_model(state['stage'],args,cfg).to(device);model.load_state_dict(state['model']);model.eval()
    return model,state


def freeze(model):
    if model is not None:model.eval();model.requires_grad_(False)
    return model


def sample_uncached(data,store,i):
    lean=getattr(data,'loss_input',False)
    o=loss_observation(data,i) if lean else data.observation(i);cfg=data.config
    ad=angle_delay(o['observed']/o['scale'],cfg);image=torch.from_numpy(np.stack([ad.real,ad.imag]).astype(np.float32))
    target=sample_target(data,store,i,o)
    if lean:o.pop('observed') # cache only image and small training targets
    return image,o,target


def sample_target(data,store,i,o):
    cfg=data.config;groups=store.get(data,i)['groups'];dim=len(cfg.grid_shape)
    p=np.array([g['params'] for g in groups]).reshape(-1,dim);gain=np.array([complex(g['gain_real'],g['gain_imag']) for g in groups]);coord=to_grid(p,cfg)
    center=np.array([g['center'] for g in groups]).reshape(-1,dim)
    target={'params':p,'gain':gain,'coord':coord,'log_amp':np.log(np.maximum(abs(gain)/o['scale'],1e-30)),
            'region_offset':signed_delta(center,coord,cfg.grid_shape),'width':np.array([g['width'] for g in groups]).reshape(-1,dim),
            'los':np.array([any(g['member_los']) for g in groups]),'meta':o['meta'],'groups':groups,'scale':o['scale']}
    if moment_mode(getattr(store,'args',None)):
        target.update(params=from_grid(center,cfg),coord=center,gain=np.ones(len(groups),complex),log_amp=np.zeros(len(groups)),region_offset=np.zeros_like(center))
    return target


def sample(data,store,i):
    cache=getattr(data,'fine_sample_cache',None)
    if cache is None:return sample_uncached(data,store,i)
    key=(i,data.epoch if data.snr is not None else 0,getattr(data,'loss_input',False))
    return cache.get(key,lambda:sample_uncached(data,store,i))


def coarse_input(image,simplifier,args=None):
    if simplifier is None:return image
    with torch.no_grad():simplified=simplifier(image)
    return simplified if args is not None and moment_mode(args) else torch.cat([image,simplified],1)


def fine_image(image,simplifier,args):
    if moment_mode(args) and simplifier is not None:
        with torch.no_grad():return simplifier(image[None])[0]
    return image


def coarse_predict(model,simplifier,image,cfg,args):
    decoder=decode_coarse
    if moment_mode(args):
        from multipath.equivalent.coarse import decode as decoder
    with torch.no_grad():
        return decoder(model(coarse_input(image,simplifier,args)),cfg,args.coarse_conf_thres,args.coarse_nms_distance,args.coarse_max_detections)


def spacing(cfg,device):
    return torch.tensor([2/n for n in cfg.shape[:len(cfg.grid_shape)-1]]+[1e9/cfg.bandwidth_hz],dtype=torch.float32,device=device)


def truth_target(o):
    return {'params':o['params'],'gain':o['gain'],'los':o['los'],'meta':o['meta'],'scale':o['scale'],
            'log_amp':np.log(np.maximum(abs(o['gain'])/o['scale'],1e-30)),'reference_amplitude':float(max(abs(o['full_gain']),default=0))}


def empty_prediction(cfg):
    return {'params':np.empty((0,len(cfg.grid_shape))),'confidence':np.empty(0),'log_amp':np.empty(0),'amplitude_available':True}


def predict_fine(model,image,regions,cfg,args):
    predictions=[];windows=[];patches=[];coords=[]
    for region in regions:
        patch,coord,window=crop(image,region,cfg,args.patch_context_bins)
        patches.append(patch);coords.append(coord);windows.append(window)
    decoder=fine_decode
    if moment_mode(args):
        from multipath.equivalent.models import decode as decoder
    batch_size=getattr(args,'fine_infer_batch_size',64)
    for offset in range(0,len(patches),batch_size):
        with torch.no_grad():outputs=model(patches[offset:offset+batch_size],coords[offset:offset+batch_size],spacing(cfg,image.device))
        predictions.extend(decoder(v,w,cfg,args.fine_conf_thres) for v,w in zip(outputs,windows[offset:offset+batch_size]))
    result=empty_prediction(cfg)
    if moment_mode(args):result['gain_normalized']=np.empty(0,complex)
    if predictions:
        for k in (['params','confidence','log_amp','gain_normalized'] if moment_mode(args) else ['params','confidence','log_amp']):result[k]=np.concatenate([p[k] for p in predictions])
    result['cluster_ids']=np.concatenate([np.full(len(p['params']),i,dtype=int) for i,p in enumerate(predictions)]) if predictions else np.empty(0,int)
    return result,windows


def evaluate(data,store,coarse,simplifier,fine,cfg,args,device,fit=False,stream=None,region_source='predicted'):
    if moment_mode(args):
        from multipath.equivalent.evaluation import evaluate as moment_evaluate
        return moment_evaluate(data,store,coarse,simplifier,fine,cfg,args,device,fit,stream,region_source)
    delay_tol=getattr(args,'delay_tol_ns',10.);space_tol=getattr(args,'spatial_tol_bins',1.)
    primary=Accumulator(cfg,delay_tol,space_tol);full=Accumulator(cfg,delay_tol,space_tol) if data.role=='nlos' else None;cluster_metric=Accumulator(cfg,delay_tol,space_tol)
    fitted_metric=Accumulator(cfg,delay_tol,space_tol) if fit else None
    weak_counts=Counter()
    coverage_total=coverage_hits=close_total=close_hits=0;nmse=[];full_nmse=[];los_nmse=[];patch_sizes=[]
    for i in range(len(data)):
        image,o,t=sample(data,store,i);image=image.to(device)
        cp=coarse_predict(coarse,simplifier,image[None],cfg,args)[0] if region_source=='predicted' else None
        if cp is not None:cluster_metric.update(cp,t)
        regions=cp['regions'] if region_source=='predicted' else t['groups']
        pred,windows=predict_fine(fine,image,regions,cfg,args)
        target=truth_target(o);pairs=primary.update(pred,target);matched=set(pairs[:,1])
        weak_detail=classify_weak(pred,pairs,o,cfg,delay_tol,space_tol);weak_counts.update(weak_detail)
        tc=to_grid(target['params'],cfg)
        from multipath.data.physics import grid_distance
        delta=grid_distance(tc,tc,cfg.grid_shape)
        for j in range(len(tc)):
            for k in range(j+1,len(tc)):
                if np.all(delta[j,k]<1):close_total+=1;close_hits+=int(j in matched and k in matched)
        group_pairs=match(cp['params'],t['params'],cfg,delay_tol,space_tol) if cp is not None else []
        for pr,gt in group_pairs:
            if region_source!='predicted':continue
            g=t['groups'][gt];members=g['members'];_,hits=local_target(tc[members],target['log_amp'][members],windows[pr],cfg)
            coverage_hits+=hits;coverage_total+=len(members)
        patch_sizes.extend([np.subtract(w['stop'],w['start'])+1 for w in windows])
        record={'id':o['meta']['id'],'meta':o['meta'],'prediction':pred,'truth_params':o['params'],'truth_los':o['los'],
                'truth_gain_real':o['gain'].real,'truth_gain_imag':o['gain'].imag,'scale':o['scale'],
                'weak_path_diagnostics':weak_detail,'matched_indices':pairs,'coarse_prediction':cp,'patch_windows':windows,'region_source':region_source}
        final=pred
        if full is not None:
            lp=o['los_estimate'];final={k:np.concatenate([lp['params'],pred['params']]) if k=='params' else None for k in ['params']}
            final.update(confidence=np.r_[lp['confidence'],pred['confidence']],log_amp=np.r_[np.log(np.maximum(abs(lp['gain'])/o['scale'],1e-30)),pred['log_amp']],amplitude_available=True)
            ft=dict(target,params=o['full_params'],gain=o['full_gain'],los=o['full_los'])
            fp=full.update(final,ft);record.update(final_prediction=final,full_truth_params=o['full_params'],full_truth_los=o['full_los'],full_matched_indices=fp,los_estimate=lp)
            from multipath.inference.los import response_error
            e=response_error(o,lp['params'],cfg,lp['gain'])
            if e is not None:los_nmse.append(e)
        if fit:
            gains,info=fit_gains(o['full_observed'] if full is not None else o['observed'],final['params'],cfg)
            pg=gains[len(o['los_estimate']['params']):] if full is not None else gains
            clean_recon=synthesize(pred['params'],pg,cfg);energy=float(np.sum(abs(o['clean'].astype(complex))**2))
            e=float(np.sum(abs(clean_recon.astype(complex)-o['clean'])**2))/energy if energy else None
            if e is not None:nmse.append(e)
            fit_target=ft if full is not None else target
            fitted_metric.update(dict(final,log_amp=np.log(np.maximum(abs(gains)/o['scale'],1e-30))),fit_target)
            record.update(fitted_gain_real=pg.real,fitted_gain_imag=pg.imag,clean_csi_nmse=e,fit_info=info)
            if full is not None:
                recon=synthesize(final['params'],gains,cfg);den=float(np.sum(abs(o['full_clean'].astype(complex))**2));e=float(np.sum(abs(recon.astype(complex)-o['full_clean'])**2))/den
                full_nmse.append(e);record.update(final_fitted_gain_real=gains.real,final_fitted_gain_imag=gains.imag,full_clean_csi_nmse=e)
        if stream:stream.write(json.dumps(serializable(record),allow_nan=False)+'\n')
    report=primary.summary();report.update(weak_path_diagnostics=dict(weak_counts),samples=len(data),cluster_metrics=cluster_metric.summary() if region_source=='predicted' else None,all_path_metrics=full.summary() if full else None,
        mean_clean_csi_nmse=float(np.mean(nmse)) if nmse else None,mean_full_clean_csi_nmse=float(np.mean(full_nmse)) if full_nmse else None,
        mean_los_response_nmse=float(np.mean(los_nmse)) if los_nmse else None,
        matched_region_member_coverage=coverage_hits/coverage_total if coverage_total else None,
        near_pairs_both_matched=close_hits,near_pairs_total=close_total,near_pairs_both_matched_fraction=close_hits/close_total if close_total else None,
        fitted_amplitude_metrics=fitted_metric.summary()['groups'] if fitted_metric else None,
        region_source=region_source,patch_size_mean=np.mean(patch_sizes,axis=0).tolist() if patch_sizes else None)
    return report


def serializable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):
        result={}
        for k,v in x.items():
            if isinstance(v,np.ndarray) and np.iscomplexobj(v):
                result[k+'_real']=v.real.tolist();result[k+'_imag']=v.imag.tolist()
            else:result[k]=serializable(v)
        return result
    if isinstance(x,(list,tuple)):return [serializable(v) for v in x]
    return x


def coarse_batch(data,store,indices,cfg,args,device,full=False):
    needs_live_los=getattr(data,'mode',None)=='estimated' and not hasattr(data,'los_table')
    if getattr(args,'input_device','cpu')=='gpu' and not full and not needs_live_los:
        from .gpu_input import samples as prepare
        prepared=prepare(data,store,list(map(int,indices)),cfg,device,getattr(args,'gpu_input_batch_size',32))
        items=[prepared[int(i)] for i in indices]
    else:
        items=[sample(data,store,int(i)) for i in indices]
    return torch.stack([item[0] for item in items]).to(device),items


def coarse_batches(data,store,model,simplifier,cfg,args,device,start=0,full=False):
    size=getattr(args,'coarse_eval_batch_size',1)
    for offset in range(start,len(data),size):
        indices=range(offset,min(offset+size,len(data)))
        images,items=coarse_batch(data,store,indices,cfg,args,device,full)
        yield items,model(coarse_input(images,simplifier,args))


def coarse_predictions(data,store,model,simplifier,cfg,args,device,full):
    decoder=decode_coarse
    if moment_mode(args):
        from multipath.equivalent.coarse import decode as decoder
    for items,outputs in coarse_batches(data,store,model,simplifier,cfg,args,device,full=full):
        predictions=decoder(outputs,cfg,args.coarse_conf_thres,args.coarse_nms_distance,args.coarse_max_detections)
        for (_,o,t),pred in zip(items,predictions):
            yield o,t,pred


def evaluate_coarse(data,store,model,simplifier,cfg,args,device,stream=None,fit=False):
    if moment_mode(args) and fit:raise ValueError('Region centers are not rays; coarse gain fitting is unavailable')
    delay_tol=getattr(args,'delay_tol_ns',10.);space_tol=getattr(args,'spatial_tol_bins',1.)
    acc=Accumulator(cfg,delay_tol,space_tol);hits=matched_members=all_members=0
    proposals=duplicates=background=0;original_errors=[];equivalent_errors=[]
    with torch.no_grad():
        for o,t,pred in coarse_predictions(data,store,model,simplifier,cfg,args,device,fit):
            pairs=acc.update(pred,t);used=set(pairs[:,0]);windows=[]
            for region in pred['regions']:
                windows.append(region_window(region,cfg,args.patch_context_bins))
            all_members+=len(o['params']);proposals+=len(pred['params'])
            for pr,gt in pairs:
                members=t['groups'][gt]['members']
                _,n=local_target(to_grid(o['params'],cfg)[members],np.zeros(len(members)),windows[pr],cfg)
                hits+=n;matched_members+=len(members)
            for pr in range(len(pred['params'])):
                if pr not in used:
                    if len(match(pred['params'][pr:pr+1],t['params'],cfg,delay_tol,space_tol)):duplicates+=1
                    else:background+=1
            record={'id':o['meta']['id'],'meta':o['meta'],'evaluation_scope':'coarse_equivalent_groups',
                    'prediction':pred,'truth_params':t['params'],'truth_gain_real':t['gain'].real,
                    'truth_gain_imag':t['gain'].imag,'truth_los':t['los'],'matched_indices':pairs,
                    'groups':t['groups'],'member_truth_params':o['params'],'member_truth_los':o['los'],
                    'scale':o['scale'],'patch_windows':windows}
            if moment_mode(args):
                record['evaluation_scope']='cluster_regions'
                for key in ['truth_gain_real','truth_gain_imag','truth_los']:record.pop(key,None)
            if fit:
                gain,info=fit_gains(o['observed'],pred['params'],cfg)
                recon=synthesize(pred['params'],gain,cfg).astype(complex)
                equivalent=synthesize(t['params'],t['gain'],cfg)
                for name,truth,values in [('original_clean_csi_nmse',o['clean'],original_errors),('equivalent_csi_nmse',equivalent,equivalent_errors)]:
                    power=float(np.sum(abs(truth.astype(complex))**2))
                    value=float(np.sum(abs(recon-truth)**2))/power if power else None
                    record[name]=value
                    if value is not None:values.append(value)
                record.update(fitted_gain_real=gain.real,fitted_gain_imag=gain.imag,fit_info=info)
            if stream:stream.write(json.dumps(serializable(record),allow_nan=False)+'\n')
    report=acc.summary()
    report.update(samples=len(data),evaluation_scope='coarse_equivalent_groups',
                  matched_region_member_coverage=hits/matched_members if matched_members else None,
                  overall_member_coverage=hits/all_members if all_members else None,
                  covered_members=hits,matched_group_members=matched_members,total_members=all_members,
                  proposals=proposals,mean_proposals_per_channel=proposals/max(len(data),1),
                  duplicate_proposals=duplicates,background_proposals=background,
                  duplicate_definition='Unmatched candidate within matching gate of at least one equivalent truth; not a physical duplicate proof.',
                  mean_original_clean_csi_nmse=float(np.mean(original_errors)) if original_errors else None,
                  mean_equivalent_csi_nmse=float(np.mean(equivalent_errors)) if equivalent_errors else None,
                  gain_fit_target='Observed full/direct CSI or observed NLOS residual, not the equivalent label.',
                  notes_scope='P/R/F1 compare equivalent groups, NOT individual original rays. NLOS mode excludes the separately estimated LOS.')
    if moment_mode(args):
        from multipath.equivalent.coarse import clean_metrics
        clean_metrics(report)
        report['gain_fit_target']=None
    return report


def training_stages(args):
    if args.cluster_stage=='all':
        stages=(['simplify'] if args.cluster_route=='simplify' else [])+['coarse','fine_truth','fine_predicted']
        if args.stop_after:
            if args.stop_after not in stages:raise ValueError('Requested stop stage is absent from this route')
            stages=stages[:stages.index(args.stop_after)+1]
        return stages
    if args.stop_after:raise ValueError('--stop-after requires --cluster-stage all')
    return [f'fine_{args.region_source}' if args.cluster_stage=='fine' else args.cluster_stage]


def prepare_entries(data,store,source,coarse,simplifier,cfg,args,device,path):
    entries=[];stats={'excluded_oversize_groups':0,'coarse_missed_groups':0,'background_regions':0}
    with path.open('w') as stream:
        for i in range(len(data)):
            if source=='truth':
                groups=store.get(data,i)['groups'];proposal={'regions':groups};mapping={j:j for j in range(len(groups))}
            else:
                image,o,t=sample(data,store,i);groups=t['groups'];proposal=coarse_predict(coarse,simplifier,image[None].to(device),cfg,args)[0]
                pairs=match(proposal['params'],t['params'],cfg);mapping={int(pr):int(gt) for pr,gt in pairs};stats['coarse_missed_groups']+=len(groups)-len(pairs)
            for j,region in enumerate(proposal['regions']):
                group=mapping.get(j)
                if group is not None and (groups[group]['equivalent']['rank'] if moment_mode(args) else groups[group]['num_paths'])>args.fine_max_paths:stats['excluded_oversize_groups']+=1;continue
                if group is None:stats['background_regions']+=1
                entry={'index':i,'id':data.rows[i]['id'],'group':group,'region':{'center':region['center'],'width':region['width']}}
                
                if not getattr(args,'disk_cache',False):entries.append(entry)
                stream.write(json.dumps(entry)+'\n')
    if getattr(args,'disk_cache',False):
        from multipath.data.disk_cache import JsonRows
        entries=JsonRows(path)
    return entries,stats


def run_training(args, stage_callback=None):
    validate(args);stages=training_stages(args);set_seed(args.seed,args.threads)
    if args.model_role=='los':raise ValueError('Keep the existing LOS detector; cluster mode applies to direct/NLOS models')
    if args.num_workers:raise ValueError('Cluster pipeline currently uses --num-workers 0')
    if not args.enable_amp_pred:raise ValueError('Cluster heads currently include amplitude supervision')
    if args.cluster_stage=='simplify' and args.cluster_route!='simplify':raise ValueError('Simplify stage requires --cluster-route simplify')
    cfg=config_from_args(args)
    if any(n<8 or n%4 for n in cfg.grid_shape):raise ValueError('Coarse axes must be >=8 and divisible by 4')
    device=device_for(args.device);args.data_dir=str(Path(args.data_dir).resolve())
    if args.los_checkpoint:args.los_checkpoint=str(Path(args.los_checkpoint).resolve())
    train=dataset_from_args(args,cfg,'train');val=dataset_from_args(args,cfg,'val',sample_num=args.val_sample_num)
    attach_estimator(train,args.los_checkpoint,device);val.los_estimator=train.los_estimator
    from .los_table import prepare_los_table
    for data in [train,val]:prepare_los_table(data,args.los_checkpoint,getattr(args,'los_prepare_batch_size',128))
    if not len(train) or not len(val):raise ValueError('Empty train/val split')
    store_type=LabelStore
    if getattr(args,'parallel_worker',False):
        from .prepared_labels import PreparedLabels
        store_type=PreparedLabels
    store=store_type(train,args)
    if moment_mode(args):print('Moment data view: '+json.dumps({'train':dict(train.counts),'val':dict(val.counts)}),flush=True)
    cluster_counts=Counter()
    if getattr(args,'parallel_worker',False):
        cluster_counts.update({int(k):v for k,v in args.prepared_cluster_counts.items()})
    for data in ([] if getattr(args,'parallel_worker',False) else [train,val]):
        for i in range(len(data)):
            record=store.get(data,i)
            for group in record['groups']:cluster_counts[group['equivalent']['rank'] if moment_mode(args) else group['num_paths']]+=1
            if getattr(args,'disk_cache',False) and (i+1)%10000==0:print(f'Prepared cluster labels: {i+1}/{len(data)}',flush=True)

    if getattr(args,'disk_cache',False):store.rows.flush()
    args.cluster_label_dir=str(store.path.resolve());args.method=args.method or f'cluster_{"simplify" if args.cluster_route=="simplify" else "param"}_{method_name(args)}'
    if moment_mode(args) and 'moment' not in args.method:args.method+=f'_moment{args.moment_order}_{args.moment_selection}'
    out=Path(args.run_dir) if getattr(args,'managed_run',False) else run_output_dir(args,'train')
    if not getattr(args,'managed_run',False):start_run_log(out)
    metadata=Path(getattr(args,'parallel_metadata_dir',out));metadata.mkdir(parents=True,exist_ok=True)
    dump_json(metadata/'run_args.json',vars(args))
    dump_json(metadata/'cluster_size_counts.json',dict(cluster_counts))
    if moment_mode(args):dump_json(metadata/'data_view_counts.json',{'train':dict(train.counts),'val':dict(val.counts)})
    if any(k>args.fine_max_paths for k in cluster_counts):print(f'Clusters exceeding fine capacity {args.fine_max_paths}: {sum(v for k,v in cluster_counts.items() if k>args.fine_max_paths)}; fine region preparation excludes these groups',flush=True)
    resuming=getattr(args,'resume_run',False)
    flow={'cluster_mode':True,'route':args.cluster_route,'args':vars(args),'stages':{},'label_dir':str(store.path.resolve()),'data_index_sha256':train.manifest['index_sha256']}
    if resuming and (metadata/'workflow.json').exists():
        flow=relocate(json.loads((metadata/'workflow.json').read_text()));flow['args']=vars(args)
    def saveflow():dump_json(metadata/'workflow.json',flow)
    def import_stage(path,name):
        dest=out/name;dest.mkdir(exist_ok=True)
        if Path(path).resolve()!=(dest/'best.pt').resolve():shutil.copy2(path,dest/'best.pt')
        state=relocate(torch.load(path,map_location='cpu',weights_only=False))
        check_checkpoint(state,args)
        if state['channel_config']!=cfg.to_dict() or state['data_index_sha256']!=train.manifest['index_sha256']:raise ValueError('Imported stage must match channel and dataset')
        for key in ['cluster_route','cluster_label','cluster_delay_bins','cluster_spatial_bins','power_threshold_db','model_role','los_mode']:
            if key=='cluster_label' and moment_mode(args):continue
            if state['args'][key]!=getattr(args,key):raise ValueError(f'Imported stage differs: {key}')
        for key,default in [('delay_window_policy','input'),('path_sector','front'),('input_power_threshold_db','inherit'),('target_power_threshold_db','inherit')]:
            if state['args'].get(key,default)!=getattr(args,key,default):raise ValueError(f'Imported stage differs: {key}')
        flow['stages'][name]={'checkpoint':f'{name}/best.pt','status':'imported'};saveflow()
        return freeze(load_model(dest/'best.pt',device)[0])
    simplifier=import_stage(args.simplify_checkpoint,'simplify') if args.simplify_checkpoint else None
    coarse=import_stage(args.coarse_checkpoint,'coarse') if args.coarse_checkpoint else None
    fine=None
    for stage in stages:
        args.epochs=getattr(args,'stage_epochs',{}).get(stage,args.epochs)
        args.batch_size=getattr(args,'stage_batch_sizes',{}).get(stage,args.batch_size)
        if not resuming and stage in flow['stages']:continue
        args.resume=str(out/stage/'last.pt') if resuming and (out/stage/'last.pt').exists() else ('' if resuming else args.resume)
        if resuming and flow['stages'].get(stage,{}).get('status')=='complete' and not args.resume:
            raise ValueError(f'Missing last checkpoint for completed stage: {stage}')
        if stage=='coarse' and args.cluster_route=='simplify' and simplifier is None:raise ValueError('Provide --simplify-checkpoint or train --cluster-stage all')
        if stage.startswith('fine') and ((coarse is None and not (stage=='fine_truth' and getattr(args,'parallel_worker',False))) or (args.cluster_route=='simplify' and simplifier is None)):raise ValueError('Fine stage requires coarse and optional simplifier checkpoints')
        stage_dir=out/stage;stage_dir.mkdir(exist_ok=resuming or getattr(args,'parallel_worker',False));dump_json(stage_dir/'run_args.json',dict(vars(args),stage=stage))
        model=create_model(stage,args,cfg).to(device)
        if stage=='fine_predicted' and fine is not None:model.load_state_dict(fine.state_dict())
        elif args.init_checkpoint and stage.startswith('fine'):
            init=relocate(torch.load(args.init_checkpoint,map_location='cpu',weights_only=False));check_checkpoint(init,args);model.load_state_dict(init['model'])
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
        start=0;best=-float('inf') if stage=='fine_predicted' and not moment_mode(args) else float('inf')
        if args.resume:
            if len(stages)!=1 and not resuming:raise ValueError('Resume one explicit cluster stage at a time')
            ck=relocate(torch.load(args.resume,map_location=device,weights_only=False))
            check_checkpoint(ck,args)
            if ck['stage']!=stage or ck['channel_config']!=cfg.to_dict() or ck['data_index_sha256']!=train.manifest['index_sha256']:raise ValueError('Resume stage/config/data mismatch')
            model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);start=ck['epoch']+1;best=ck['best_score']
            if start>=args.epochs and not resuming:raise ValueError('--epochs must exceed completed resume epoch')
            previous_best=Path(args.resume).parent/'best.pt'
            if not resuming:shutil.copy2(previous_best if previous_best.exists() else args.resume,stage_dir/'best.pt')
            elif not previous_best.exists():raise ValueError(f'Missing best checkpoint: {previous_best}')
            if 'torch_rng' in ck:
                torch.set_rng_state(ck['torch_rng'].cpu())
                if device.type=='cuda' and ck.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([state.cpu() for state in ck['cuda_rng']])
        if resuming:
            from multipath.resume import trim_history
            trim_history(stage_dir/'history.jsonl',start);trim_history(stage_dir/'run.log',start)
        entries={};entry_stats={}
        if stage.startswith('fine'):
            for data in [train,val]:data.fine_sample_cache=SampleCache(getattr(args,'fine_sample_cache',128))
        if stage.startswith('fine') and start<args.epochs:
            proposal_root=Path(getattr(args,'proposal_dir',str(out/'proposals')))
            proposal_root.mkdir(parents=True,exist_ok=True)
            for split,data in [('train',train),('val',val)]:
                entries[split],entry_stats[split]=prepare_entries(data,store,stage.split('_',1)[1],coarse,simplifier,cfg,args,device,proposal_root/f'{stage}_{split}_regions.jsonl')
            dump_json(stage_dir/'region_summary.json',entry_stats)
            if not entries['train'] or not entries['val']:raise ValueError('No fine regions: lower coarse threshold or inspect fine-max-paths and group labels')
        flow['stages'][stage]={'status':'running','selection':('validation full-CSI NMSE' if moment_mode(args) else 'validation full-pipeline F1') if stage=='fine_predicted' else 'validation loss'};saveflow()
        with (stage_dir/'history.jsonl').open('a' if resuming else 'w') as history,(stage_dir/'run.log').open('a' if resuming else 'w') as logfile:
            for epoch in range(start,args.epochs):
                before=time.time();train.epoch=epoch;metrics={}
                for split,data in [('train',train),('val',val)]:
                    data.loss_input=True
                    training=split=='train';model.train(training);totals={};batches=0;coverage_hits=coverage_total=0;patch_count=0;patch_cells=0
                    order=np.arange(len(entries[split]) if stage.startswith('fine') else len(data))
                    if training:np.random.default_rng(args.seed+epoch).shuffle(order)
                    split_started=time.time();prepare_seconds=0.;compute_seconds=0.
                    for offset in range(0,len(order),args.batch_size):
                        batch_started=time.time()
                        batch=order[offset:offset+args.batch_size]
                        with torch.set_grad_enabled(training):
                            if stage.startswith('fine'):
                                patches=[];coordinates=[];targets=[]
                                gpu_samples=None
                                if getattr(args,'input_device','cpu')=='gpu':
                                    from .gpu_input import samples as gpu_prepare
                                    gpu_samples=gpu_prepare(data,store,[entries[split][idx]['index'] for idx in batch],cfg,device,getattr(args,'gpu_input_batch_size',32))
                                prepared_images={}
                                for idx in batch:
                                    entry=entries[split][idx];image,o,t=gpu_samples[entry['index']] if gpu_samples is not None else sample(data,store,entry['index']);image=image.to(device)
                                    if moment_mode(args) and simplifier is not None:
                                        if entry['index'] not in prepared_images:prepared_images[entry['index']]=fine_image(image,simplifier,args)
                                        image=prepared_images[entry['index']]
                                    rng=np.random.default_rng(stable_seed(entry['id']+str(entry['group']),args.seed+epoch*1000003))
                                    jitter=args.region_jitter_bins if training and stage=='fine_truth' else 0
                                    patch,coord,window=crop(image,entry['region'],cfg,args.patch_context_bins,jitter,rng)
                                    members=t['groups'][entry['group']]['members'] if entry['group'] is not None else []
                                    pp=to_grid(o['params'],cfg)[members];aa=np.log(np.maximum(abs(o['gain'][members])/o['scale'],1e-30))
                                    if moment_mode(args):
                                        from multipath.equivalent.models import target as moment_target
                                        group=t['groups'][entry['group']] if entry['group'] is not None else None
                                        target,hits,count=moment_target(group,o['scale'],window,cfg);coverage_total+=count
                                    else:
                                        target,hits=local_target(pp,aa,window,cfg);coverage_total+=len(members)
                                    coverage_hits+=hits
                                    patches.append(patch);coordinates.append(coord);targets.append(target);patch_count+=1;patch_cells+=int(np.prod(patch.shape[1:]))
                                prepare_seconds+=time.time()-batch_started;compute_started=time.time()
                                if moment_mode(args):
                                    from multipath.equivalent.models import fine_loss as moment_loss
                                    loss,values=moment_loss(model(patches,coordinates,spacing(cfg,device)),targets,args.fine_complex_gain_loss_weight)
                                else:loss,values=fine_loss(model(patches,coordinates,spacing(cfg,device)),targets)
                            else:
                                image,samples=coarse_batch(data,store,batch,cfg,args,device,full=stage=='simplify')
                                compute_started=time.time()
                                prepare_seconds+=compute_started-batch_started
                                if stage=='simplify':
                                    targets=[]
                                    for _,o,t in samples:
                                        qp,qg=t['params'],t['gain']
                                        if moment_mode(args):
                                            from multipath.equivalent.labels import all_rays
                                            qp,qg=all_rays(t['groups'],cfg)
                                        ad=angle_delay(synthesize(qp,qg,cfg)/o['scale'],cfg);targets.append(np.stack([ad.real,ad.imag]))
                                    target=torch.as_tensor(np.stack(targets),dtype=torch.float32,device=device);loss=F.mse_loss(model(image),target);values={'loss':float(loss.detach()),'mse':float(loss.detach())}
                                else:
                                    objective=coarse_loss
                                    if moment_mode(args):
                                        from multipath.equivalent.coarse import loss as objective
                                    loss,values=objective(model(coarse_input(image,simplifier,args)),[s[2] for s in samples],cfg,args.region_loss_weight)
                            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite {stage} loss')
                            if training:
                                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);optimizer.step()
                        for k,v in values.items():totals[k]=totals.get(k,0)+v
                        batches+=1
                        if stage=='coarse' or stage.startswith('fine'):
                            compute_seconds+=time.time()-compute_started
                            interval=getattr(args,'progress_batches',200)
                            if batches==1 or (interval and batches%interval==0):
                                cache_stats='' if stage=='coarse' else f' cache_hits={data.fine_sample_cache.hits} cache_misses={data.fine_sample_cache.misses}'
                                print(f'{stage} epoch={epoch+1} {split} batches={batches}/{(len(order)+args.batch_size-1)//args.batch_size} elapsed_s={time.time()-split_started:.1f} prepare_host_s={prepare_seconds:.1f} compute_host_s={compute_seconds:.1f}{cache_stats}',flush=True)
                    data.loss_input=False
                    metrics[split]={k:v/batches for k,v in totals.items()}
                    if stage=='coarse':metrics[split].update(prepare_host_s=prepare_seconds,compute_host_s=compute_seconds)
                    if stage.startswith('fine'):metrics[split].update(member_coverage=coverage_hits/coverage_total if coverage_total else None,mean_patch_cells=patch_cells/max(patch_count,1),regions=patch_count)
                print(f'{stage} epoch={epoch+1}: loss passes complete; detection evaluation next if scheduled',flush=True)
                if stage=='coarse' and ((epoch+1)%getattr(args,'coarse_eval_every',1)==0 or epoch+1==args.epochs):
                    eval_start=time.time()
                    model.eval();coarse_report=evaluate_coarse(val,store,model,simplifier,cfg,args,device)
                    metrics['val']['detection_seconds']=time.time()-eval_start
                    coarse_report['epoch']=epoch
                    dump_json(stage_dir/'val_metrics_last.json',coarse_report)
                    metrics['val']['cluster_f1']=coarse_report['groups']['all']['f1']
                    metrics['val']['matched_region_member_coverage']=coarse_report['matched_region_member_coverage']
                if stage=='fine_truth' and ((epoch+1)%getattr(args,'fine_truth_eval_every',5)==0 or epoch+1==args.epochs):
                    model.eval();truth_report=evaluate(val,store,coarse,simplifier,model,cfg,args,device,region_source='truth')
                    truth_report['epoch']=epoch
                    dump_json(stage_dir/'val_metrics_last.json',truth_report)
                    metrics['val']['truth_region_f1']=truth_report['groups']['all']['f1']
                    if moment_mode(args):metrics['val']['full_csi_nmse']=truth_report['mean_full_clean_csi_nmse']
                if stage=='fine_predicted':
                    model.eval();report=evaluate(val,store,coarse,simplifier,model,cfg,args,device)
                    dump_json(stage_dir/'val_metrics_last.json',report);score=(report.get('all_path_metrics') or report)['groups']['all']['f1'] or 0.
                    metrics['val']['pipeline_f1']=score
                    if moment_mode(args):
                        score=report['mean_full_clean_csi_nmse'];metrics['val']['full_csi_nmse']=score;improved=score<best
                    else:improved=score>best
                else:score=metrics['val']['loss'];improved=score<best
                if improved:best=score
                if getattr(args,'lr_schedule','constant')=='cosine':
                    import math
                    for group in optimizer.param_groups:group['lr']=args.lr*(.1+.9*(1+math.cos(math.pi*(epoch+1)/args.epochs))/2)
                row={'epoch':epoch,'seconds':time.time()-before,**metrics};line=json.dumps(row);history.write(line+'\n');history.flush();logfile.write(line+'\n');logfile.flush();print(stage,line,flush=True)
                state={'cluster_mode':True,'stage':stage,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'args':vars(args),
                       'channel_config':cfg.to_dict(),'data_index_sha256':train.manifest['index_sha256'],'epoch':epoch,'best_score':best,'pipeline_dir':str(out),
                       'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
                torch.save(state,stage_dir/'last.pt')
                if improved:torch.save(state,stage_dir/'best.pt')
        if not (stage_dir/'best.pt').exists():shutil.copy2(stage_dir/'last.pt',stage_dir/'best.pt')
        flow['stages'][stage].update(status='complete',checkpoint=f'{stage}/best.pt',best_score=best);saveflow()
        loaded=freeze(load_model(stage_dir/'best.pt',device)[0])
        if stage=='simplify':simplifier=loaded
        elif stage=='coarse':coarse=loaded
        if stage=='coarse' and stage_callback:stage_callback(coarse,simplifier,val,store,cfg,args,device,out)
        if stage.startswith('fine'):
            fine=loaded;flow['final_stage']=stage;saveflow()
    if getattr(args,'parallel_worker',False):store.close()
    if hasattr(train.los_estimator,'db'):train.los_estimator.db.close()
    flow['status']='complete';flow['completed_through']=stages[-1];saveflow();print(f'Cluster pipeline: {out}')


def run_inference(args):
    device=device_for(args.device)
    if args.pipeline_dir:root=Path(args.pipeline_dir).resolve()
    else:
        ck=relocate(torch.load(args.checkpoint,map_location='cpu',weights_only=False));root=Path(ck['pipeline_dir'])
    flow=relocate(json.loads((root/'workflow.json').read_text()));saved=SimpleNamespace(**flow['args']);set_seed(saved.seed,args.threads)
    def path(stage):return root/flow['stages'][stage]['checkpoint']
    final_stage=flow.get('final_stage')
    selected_state=relocate(torch.load(args.checkpoint,map_location='cpu',weights_only=False)) if args.checkpoint else None
    selected_stage=selected_state['stage'] if selected_state else (final_stage or 'coarse')
    mode=args.inference_stage
    if mode=='auto':mode='fine' if selected_stage.startswith('fine') else 'coarse'
    if selected_state and ((mode=='coarse' and selected_stage!='coarse') or (mode=='fine' and not selected_stage.startswith('fine'))):
        raise ValueError('Checkpoint stage conflicts with --inference-stage')
    args.inference_stage=mode
    if moment_mode(saved) and mode=='coarse':
        if getattr(args,'fit_complex_gain_explicit',False) and args.fit_complex_gain:raise ValueError('Coarse centers are regions, not equivalent rays; use fine inference for gain LS')
        args.fit_complex_gain=False
    if mode=='coarse' and args.region_source=='truth':raise ValueError('Coarse inference predicts regions; truth-region diagnostic applies to fine only')
    if mode=='fine' and not final_stage:raise ValueError('No fine model; use --inference-stage coarse')
    if 'coarse' not in flow['stages']:raise ValueError('Pipeline does not yet contain a coarse model')
    coarse,coarse_state=load_model(args.checkpoint if mode=='coarse' and args.checkpoint else path('coarse'),device)
    cfg=ChannelConfig(**coarse_state['channel_config'])
    fine=load_model(args.checkpoint or path(final_stage),device)[0] if mode=='fine' else None
    simplifier=load_model(path('simplify'),device)[0] if saved.cluster_route=='simplify' else None
    if args.data_dir:
        saved.data_dir=args.data_dir
        if getattr(saved,'disk_cache',False):saved.cluster_label_dir='' 
    if args.los_checkpoint:saved.los_checkpoint=args.los_checkpoint
    if args.los_source:
        if saved.model_role!='nlos':raise ValueError('LOS source requires a NLOS pipeline')
        saved.los_mode=saved.los_source=args.los_source
    if args.pipeline and (args.pipeline=='cancel')!=(saved.model_role=='nlos'):
        raise ValueError('Requested pipeline does not match trained cluster role')
    if args.los_mode is not None:raise ValueError('Use --los-source for cluster cancellation diagnostics')
    saved.delay_tol_ns=args.delay_tol_ns;saved.spatial_tol_bins=args.spatial_tol_bins
    if args.noise_snr_db!='checkpoint':
        from multipath.common import optional_float
        saved.noise_snr_db=optional_float(args.noise_snr_db)
    saved.coarse_conf_thres=args.conf_thres;saved.coarse_nms_distance=args.nms_distance;saved.coarse_max_detections=args.max_detections
    if args.fine_conf_thres is not None:saved.fine_conf_thres=args.fine_conf_thres
    data=dataset_from_args(saved,cfg,args.split,sample_num=args.sample_num);attach_estimator(data,saved.los_checkpoint,device)
    from .los_table import prepare_los_table
    prepare_los_table(data,saved.los_checkpoint,getattr(saved,'los_prepare_batch_size',128))
    if data.manifest['index_sha256']!=flow['data_index_sha256']:raise ValueError('Dataset split differs from pipeline')
    if not len(data):raise ValueError('No eligible inference samples')
    store=LabelStore(data,saved);args.array=cfg.array;args.scene_tag=args.scene_tag or saved.scene_tag;args.method=args.method or saved.method
    if mode=='coarse':args.method+='_coarse'
    if args.region_source=='truth':args.method+='_truth_region'
    out=Path(args.run_dir) if getattr(args,'managed_run',False) else run_output_dir(args,'test')
    if not getattr(args,'managed_run',False):start_run_log(out)
    dump_json(out/'run_args.json',{'inference':vars(args),'effective_data_view':vars(saved),'channel_config':cfg.to_dict(),'pipeline_dir':str(root),'checkpoints':{s:str(path(s)) for s in flow['stages']}})
    with (out/'predictions.jsonl').open('w') as stream:
        if mode=='coarse':report=evaluate_coarse(data,store,coarse,simplifier,cfg,saved,device,stream,args.fit_complex_gain)
        else:report=evaluate(data,store,coarse,simplifier,fine,cfg,saved,device,args.fit_complex_gain,stream,args.region_source)
    dump_json(out/'metrics.json',report);print(json.dumps(report['groups']['all'],indent=2))
