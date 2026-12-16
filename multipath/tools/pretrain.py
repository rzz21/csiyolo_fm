"""Prepare LWM true-grid raw paths, train a cluster pipeline, and delete owned temporary data."""
import argparse,json,shutil,signal,subprocess,sys,tempfile,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.paths import scenario_root, temp_root, output_root, relocate
from multipath.common import run_output_dir,start_run_log,dump_json
from multipath.data.adapters.pretrain_v3 import SCENARIOS
from multipath.data.pretrain_storage import prepare_pretrain

ROOT=Path(__file__).resolve().parents[1]


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    from multipath.equivalent.config import add_args
    add_args(p)
    p.add_argument('--cluster-route',choices=['direct','simplify'],default='direct')
    p.add_argument('--simplify-epochs',type=int,default=10)
    p.add_argument('--simplify-batch-size',type=int,default=None)
    p.add_argument('--slots',type=int,default=2)
    p.add_argument('--cluster-delay-bins',type=float,default=1.)
    p.add_argument('--cluster-spatial-bins',type=float,default=1.)
    p.add_argument('--delay-window-policy',choices=['input','target'],default='target')
    p.add_argument('--cluster-label',choices=['strongest_ls','medoid_ls','virtual_ls','power_weighted'],default='medoid_ls')
    p.add_argument('--pipeline',choices=['all-path','estimated'],default='all-path',help='estimated trains a dataset-matched LOS detector before NLOS coarse/fine.')
    p.add_argument('--los-epochs',type=int,default=10)
    p.add_argument('--los-lr',type=float,default=.001)
    p.add_argument('--los-batch-size',type=int,default=32)
    p.add_argument('--scenario-root',default=str(scenario_root()))
    p.add_argument('--scenarios',nargs='+',choices=list(SCENARIOS),default=list(SCENARIOS))
    p.add_argument('--temp-root',default=str(temp_root()))
    p.add_argument('--output-dir',default=str(output_root()))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--coarse-batch-size',type=int,default=None,help='Overrides batch-size for coarse.')
    p.add_argument('--fine-batch-size',type=int,default=None,help='Overrides batch-size for both fine stages.')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--coarse-epochs',type=int,default=10)
    p.add_argument('--fine-truth-epochs',type=int,default=5)
    p.add_argument('--fine-predicted-epochs',type=int,default=5)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--lr-schedule',choices=['constant','cosine'],default='cosine')
    p.add_argument('--fine-max-paths',type=int,default=8)
    p.add_argument('--fine-width',type=int,default=32)
    p.add_argument('--fine-conf-thres',type=float,default=.5)
    p.add_argument('--val-sample-num',type=int,default=-1,help='-1: full validation set every epoch and coarse sweep.')
    p.add_argument('--stop-after',choices=['simplify','coarse','fine_truth','fine_predicted'],default='fine_predicted')
    p.add_argument('--prepare-only',action='store_true',help='Write persistent counts/IDs, then remove temporary data without training.')
    p.add_argument('--test-after',action='store_true',help='Fixed-threshold full-CSI LS test after training; not a test sweep.')
    p.add_argument('--input-device',choices=['cpu','gpu'],default='cpu',help='Coarse and fine input synthesis backend.')
    p.add_argument('--gpu-input-batch-size',type=int,default=32)
    p.add_argument('--los-prepare-batch-size',type=int,default=128)
    p.add_argument('--coarse-eval-every',type=int,default=5)
    p.add_argument('--coarse-eval-batch-size',type=int,default=128)
    p.add_argument('--fine-truth-eval-every',type=int,default=5)
    p.add_argument('--fine-padding-ratio',type=float,default=2.)
    p.add_argument('--fine-padded-cells',type=int,default=262144)
    p.add_argument('--fine-sample-cache',type=int,default=128)
    p.add_argument('--progress-batches',type=int,default=200)
    p.add_argument('--resume-run',type=Path,help='Continue an existing run in place using its saved configuration.')
    p.add_argument('--evaluate-run',type=Path,help='Regenerate data from a completed run and evaluate its best model, then clean data.')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--shard-size',type=int,default=512)
    a=p.parse_args()
    from multipath.equivalent.config import configure as configure_moment
    configure_moment(a,sys.argv[1:])
    if a.simplify_epochs<1 or a.slots<1 or (a.simplify_batch_size is not None and a.simplify_batch_size<1):p.error("Invalid simplify/slots settings")
    if a.resume_run and a.evaluate_run:p.error('Choose resume-run or evaluate-run')
    if a.gpu_input_batch_size<1 or a.los_prepare_batch_size<1 or a.fine_truth_eval_every<1 or a.fine_padding_ratio<1 or a.fine_padded_cells<1 or a.fine_sample_cache<0 or a.progress_batches<0:p.error('Invalid fine acceleration settings')
    if min(a.coarse_eval_every,a.coarse_eval_batch_size,a.los_epochs,a.los_batch_size,a.batch_size,a.threads,a.coarse_epochs,a.fine_truth_epochs,a.fine_predicted_epochs,a.fine_max_paths,a.shard_size)<=0:p.error('Counts must be positive')
    if any(v is not None and v<=0 for v in [a.coarse_batch_size,a.fine_batch_size]):p.error('Batch sizes must be positive')
    if not 0<=a.fine_conf_thres<=1 or a.lr<=0 or a.los_lr<=0:p.error('Invalid threshold/lr')
    return a


def configure(a):
    # Shared train parser keeps the existing model/data conventions and CLI defaults.
    from multipath.tools.train import parse_args as train_args
    argv=sys.argv;sys.argv=['train.py','--cluster-mode','--cluster-route','direct','--model-role','all-path',
        '--array','ula','--bs-shape','64','1','--bandwidth-hz','102400000','--n-sc','1024','--n-delay','128',
        '--path-sector','all','--input-power-threshold-db','none','--target-power-threshold-db','20']
    try:b=train_args()
    finally:sys.argv=argv
    for k in ['device','batch_size','threads','lr','fine_max_paths','fine_width','fine_conf_thres','val_sample_num','stop_after','seed','output_dir']:setattr(b,k,getattr(a,k))
    b.delay_window_policy=getattr(a,'delay_window_policy','target')
    from multipath.equivalent.config import KEYS,configure as configure_moment
    for k in KEYS:
        if hasattr(a,k):setattr(b,k,getattr(a,k))
    for k in ['cluster_route','slots','cluster_delay_bins','cluster_spatial_bins']:
        if hasattr(a,k):setattr(b,k,getattr(a,k))
    b.moment_configured=getattr(a,'moment_configured',False)
    configure_moment(b)
    b.cluster_label=getattr(a,'cluster_label','medoid_ls');b.disk_cache=True;b.managed_run=True;b.lr_schedule=a.lr_schedule
    b.stage_batch_sizes=dict(coarse=getattr(a,'coarse_batch_size',None) or a.batch_size, fine_truth=getattr(a,'fine_batch_size',None) or a.batch_size, fine_predicted=getattr(a,'fine_batch_size',None) or a.batch_size)
    b.stage_epochs=dict(coarse=a.coarse_epochs,fine_truth=a.fine_truth_epochs,fine_predicted=a.fine_predicted_epochs)
    if b.cluster_route=='simplify':
        b.stage_epochs['simplify']=getattr(a,'simplify_epochs',10)
        b.stage_batch_sizes['simplify']=getattr(a,'simplify_batch_size',None) or a.batch_size
    b.scene_tag='deepmimov3_true_grid15' if len(a.scenarios)==15 else 'deepmimov3_subset'
    estimated=getattr(a,'pipeline','all-path')=='estimated'
    b.model_role='nlos' if estimated else 'all-path'
    b.los_mode='estimated' if estimated else 'direct'
    b.los_source='estimated' if estimated else None
    b.method='cluster_param_estimated_medoid_pretrain' if estimated else 'cluster_param_allpath_medoid_pretrain'
    if b.cluster_label!='medoid_ls':b.method=b.method.replace('medoid',b.cluster_label)
    if b.cluster_route=='simplify':b.method=b.method.replace('cluster_param','cluster_simplify')
    from multipath.equivalent import enabled
    if enabled(b):b.method=f'cluster_{b.cluster_route}_{a.pipeline}_moment{b.moment_order}_{b.moment_selection}_regions'
    b.run_id=None
    b.coarse_eval_every=getattr(a,'coarse_eval_every',1)
    b.coarse_eval_batch_size=getattr(a,'coarse_eval_batch_size',1)
    for k in ['input_device','gpu_input_batch_size','los_prepare_batch_size','fine_truth_eval_every','fine_padding_ratio','fine_padded_cells','fine_sample_cache','progress_batches']:
        setattr(b,k,getattr(a,k,{'input_device':'cpu','gpu_input_batch_size':32,'los_prepare_batch_size':128,'fine_truth_eval_every':5,'fine_padding_ratio':2.,'fine_padded_cells':262144,'fine_sample_cache':128,'progress_batches':200}[k]))
    b.execution_version='batched_fine_v1'
    return b


def tune_coarse(model,simplifier,val,store,cfg,args,device,out):
    from multipath.clusters.engine_fast import evaluate_coarse
    from multipath.resume import sweep_rows
    previous=sweep_rows(out) if getattr(args,'resume_run',False) else {}
    rows=[]
    missing=[(c,n) for c in [.1,.3,.5] for n in [.5,.75,1.] if (c,n) not in previous]
    shared={}
    if missing and hasattr(args,'coarse_eval_batch_size'):
        from multipath.clusters.coarse_sweep import sweep
        shared=sweep(model,simplifier,val,store,cfg,args,device,out,missing)
    for conf in [.1,.3,.5]:
        for nms in [.5,.75,1.]:
            args.coarse_conf_thres=conf;args.coarse_nms_distance=nms
            if (conf,nms) in previous:
                rows.append(previous[conf,nms]);print(f'Reusing coarse sweep conf={conf} nms={nms}',flush=True);continue
            if shared:
                row=shared[conf,nms]
            else:
                m=evaluate_coarse(val,store,model,simplifier,cfg,args,device)
                row=dict(conf=conf,nms=nms,metrics=m['groups']['all'],coverage=m['overall_member_coverage'])
            rows.append(row);print('coarse validation sweep',json.dumps(row),flush=True)
    best=max(rows,key=lambda r:r['metrics']['f1'] or 0)
    args.coarse_conf_thres=best['conf'];args.coarse_nms_distance=best['nms']
    dump_json(out/'coarse_selection.json',dict(rows=rows,selected=best,checkpoint='coarse/best.pt',split='val'))
    (out/'coarse'/'sweep_progress.json').unlink(missing_ok=True)


def main():
    a=parse_args();existing=None
    if a.resume_run:
        from multipath.resume import run_existing
        return run_existing(a.resume_run, overrides={k:getattr(a,k) for k in ['coarse_eval_every','coarse_eval_batch_size','input_device','gpu_input_batch_size','los_prepare_batch_size','fine_truth_eval_every','fine_padding_ratio','fine_padded_cells','fine_sample_cache','progress_batches']} | ({'fine_batch_size':a.fine_batch_size} if a.fine_batch_size else {}))
    if a.evaluate_run:
        existing=a.evaluate_run.resolve()
        original=relocate(json.loads((existing/'launch_args.json').read_text()))
        for k in ['scenario_root','scenarios','seed','shard_size']:setattr(a,k,original[k])
        a.pipeline=original.get('pipeline','all-path')
        a.delay_window_policy=original.get('delay_window_policy','input')
        from multipath.equivalent.config import KEYS
        for k in KEYS+['cluster_route','fine_max_paths','moment_configured']:
            if k in original:setattr(a,k,original[k])
    b=configure(a)
    if existing:
        b.method+='_evaluation'
    out=run_output_dir(b,'train' if not existing else 'test');start_run_log(out)
    dump_json(out/'launch_args.json',vars(a)|{'evaluate_run':str(existing) if existing else None})
    artifacts=out/'data';artifacts.mkdir()
    tmpbase=Path(a.temp_root);tmpbase.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix=b.run_id+'_',dir=tmpbase))
    b.data_dir=str(temporary/'paths');b.proposal_dir=str(temporary/'proposals');b.run_dir=str(out)
    b.bandwidth_hz=102400000.;b.n_delay=128
    a.bandwidth_hz=b.bandwidth_hz;a.n_delay=b.n_delay;a.target_power_threshold_db=b.target_power_threshold_db;a.delay_window_policy=b.delay_window_policy
    status={'temporary_dir':str(temporary),'status':'running','cleanup_complete':False}
    dump_json(out/'lifecycle.json',status)
    print(f'Temporary data: {temporary}; free={shutil.disk_usage(temporary).free/2**30:.1f} GiB',flush=True)
    previous={s:signal.getsignal(s) for s in [signal.SIGTERM,signal.SIGINT]}
    def stop(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    for s in previous:signal.signal(s,stop)
    try:
        manifest=prepare_pretrain(a,b.data_dir,artifacts)
        if not a.prepare_only and not existing:
            if a.pipeline=='estimated':
                import copy
                from multipath.tools.train import run_training as train_los
                los=copy.deepcopy(b)
                los.cluster_mode=False;los.model_role='los';los.los_mode='direct';los.los_source=None;los.los_checkpoint=''
                los.slots=1;los.enable_amp_pred=False;los.epochs=a.los_epochs;los.lr=a.los_lr;los.batch_size=a.los_batch_size
                los.target_power_threshold_db=None # train every real LOS, even if below the NLOS target threshold
                los.run_dir=str(out/'los');los.method='los'
                print('Training multi-scene LOS detector',flush=True)
                train_los(los)
                b.los_checkpoint=str(out/'los/best.pt')
                dump_json(out/'los_training.json',dict(checkpoint=b.los_checkpoint,epochs=a.los_epochs,selection='validation loss',known_los_presence=True))
            from multipath.clusters.engine_fast import run_training
            run_training(b,stage_callback=tune_coarse)
        if existing or (a.test_after and not a.prepare_only):
            pipeline=existing or out
            from multipath.tools.infer import parse_args as infer_args
            from multipath.clusters.engine_fast import run_inference
            saved=relocate(json.loads((pipeline/'workflow.json').read_text()))['args']
            argv=sys.argv
            sys.argv=['infer.py','--pipeline-dir',str(pipeline),'--data-dir',b.data_dir,'--split','test',
                '--device',a.device,'--threads',str(a.threads),'--conf-thres',str(saved['coarse_conf_thres']),
                '--nms-distance',str(saved['coarse_nms_distance']),'--fine-conf-thres',str(a.fine_conf_thres),
                '--output-dir',a.output_dir]
            try:inference=infer_args()
            finally:sys.argv=argv
            if existing:inference.managed_run=True;inference.run_dir=str(out)
            run_inference(inference)
        status['status']='complete'
    except BaseException as e:
        status.update(status='failed',error=repr(e));raise
    finally:
        status['temporary_bytes']=sum(p.stat().st_size for p in temporary.rglob('*') if p.is_file())
        shutil.rmtree(temporary)
        status['cleanup_complete']=not temporary.exists();dump_json(out/'lifecycle.json',status)
        for s,h in previous.items():signal.signal(s,h)
        print(f'Temporary data removed: {temporary}',flush=True)


if __name__=='__main__':main()
