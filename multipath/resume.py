"""Resume an existing pretraining run without changing its experiment settings."""
from multipath.paths import relocate
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace


def trim_history(path, completed):
    """Keep only epochs backed by the last saved checkpoint."""
    if not path.exists():return
    rows=[]
    for line in path.read_text().splitlines():
        try:row=relocate(json.loads(line))
        except json.JSONDecodeError:continue
        if row['epoch']<completed:rows.append(line)
    path.write_text(''.join(line+'\n' for line in rows))


def sweep_rows(out):
    rows={}
    selection=out/'coarse_selection.json'
    if selection.exists():
        for row in relocate(json.loads(selection.read_text()))['rows']:rows[row['conf'],row['nms']]=row
    for log in (out/'run.log',out/'scheduler/coarse/process.log'):
        if not log.exists():continue
        for line in log.read_text().splitlines():
            if not line.startswith('coarse validation sweep '):continue
            try:row=relocate(json.loads(line[len('coarse validation sweep '):]))
            except json.JSONDecodeError:continue
            rows[row['conf'],row['nms']]=row
    return rows


def run_existing(directory, overrides=None):
    import signal
    import torch
    from multipath.common import dump_json,start_run_log
    from multipath.tools.pretrain import configure,tune_coarse
    from multipath.data.pretrain_storage import prepare_pretrain
    from multipath.clusters.engine_fast import run_training
    out=Path(directory).resolve()
    a=SimpleNamespace(**relocate(json.loads((out/'launch_args.json').read_text())))
    b=configure(a)
    saved=relocate(json.loads((out/'run_args.json').read_text()))
    # Keep all saved physical/model/data settings, not today's parser defaults.
    vars(b).update(saved)
    overrides=dict(overrides or {})
    fine_batch=overrides.pop('fine_batch_size',None)
    vars(b).update(overrides);b.execution_version='batched_fine_v1'
    if fine_batch:
        b.stage_batch_sizes.update(fine_truth=fine_batch,fine_predicted=fine_batch)
    status=relocate(json.loads((out/'lifecycle.json').read_text()))
    temporary=Path(status['temporary_dir'])
    b.resume_run=True;b.managed_run=True;b.run_dir=str(out);b.run_id=out.name
    b.resume='';b.coarse_checkpoint='';b.simplify_checkpoint=''
    b.data_dir=str(temporary/'paths');b.proposal_dir=str(temporary/'proposals')
    start_run_log(out);print(f'Resuming original run: {out}',flush=True)
    print('Execution: batched_fine_v1; options='+json.dumps(overrides)+'; stage_batch_sizes='+json.dumps(b.stage_batch_sizes),flush=True)
    expected=relocate(json.loads((out/'data/data_summary.json').read_text()))['index_sha256']
    manifest_path=Path(b.data_dir)/'manifest.json'
    if manifest_path.exists():
        manifest=relocate(json.loads(manifest_path.read_text()))
        hasher=hashlib.sha256()
        with (Path(b.data_dir)/'index.jsonl').open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):hasher.update(chunk)
        digest=hasher.hexdigest()
        if digest!=expected or manifest['index_sha256']!=expected:raise ValueError('Resume dataset index mismatch')
        if not all((Path(b.data_dir)/f'paths_{i:05d}.npz').exists() for i in range(manifest['shards'])):
            raise ValueError('Temporary dataset is incomplete; retain it for inspection before rebuilding')
        print('Reusing existing temporary dataset',flush=True)
    else:
        temporary.mkdir(parents=True,exist_ok=True)
        a.bandwidth_hz=b.bandwidth_hz;a.n_delay=b.n_delay;a.target_power_threshold_db=b.target_power_threshold_db;a.delay_window_policy=b.delay_window_policy
        manifest=prepare_pretrain(a,b.data_dir,out/'data')
        if manifest['index_sha256']!=expected:raise ValueError('Regenerated dataset differs from original')
        b.cluster_label_dir=None
    status.update(status='running',cleanup_complete=False);dump_json(out/'lifecycle.json',status)
    previous={s:signal.getsignal(s) for s in [signal.SIGTERM,signal.SIGINT]}
    def stop(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    for s in previous:signal.signal(s,stop)
    try:
        if a.pipeline=='estimated':
            los_dir=out/'los';last=los_dir/'last.pt'
            ck=relocate(torch.load(last,map_location='cpu',weights_only=False)) if last.exists() else None
            if ck is None or ck['epoch']+1<a.los_epochs:
                from multipath.tools.train import run_training as train_los
                los=SimpleNamespace(**relocate(json.loads((los_dir/'run_args.json').read_text())))
                los.resume_run=True;los.resume=str(last) if ck else '';los.data_dir=b.data_dir;los.run_dir=str(los_dir)
                train_los(los)
            elif not (los_dir/'best.pt').exists():raise ValueError('Missing LOS best.pt')
            else:print('LOS training already complete; skipping',flush=True)
            b.los_checkpoint=str(los_dir/'best.pt')
        run_training(b,stage_callback=tune_coarse)
        if a.test_after:
            import sys
            from multipath.tools.infer import parse_args as infer_args
            from multipath.clusters.engine_fast import run_inference
            saved=relocate(json.loads((out/'workflow.json').read_text()))['args']
            argv=sys.argv
            sys.argv=['infer.py','--pipeline-dir',str(out),'--data-dir',b.data_dir,'--split','test',
                '--device',a.device,'--threads',str(a.threads),'--conf-thres',str(saved['coarse_conf_thres']),
                '--nms-distance',str(saved['coarse_nms_distance']),'--fine-conf-thres',str(a.fine_conf_thres),
                '--output-dir',a.output_dir]
            try:inference=infer_args()
            finally:sys.argv=argv
            run_inference(inference)
        status['status']='complete'
    except BaseException as e:
        status.update(status='failed',error=repr(e));raise
    finally:
        # Retain data on an interrupted recovery so the same command can continue.
        if status['status']=='complete':
            shutil.rmtree(temporary);status['cleanup_complete']=True;status.pop('error',None)
        dump_json(out/'lifecycle.json',status)
        for s,h in previous.items():signal.signal(s,h)
