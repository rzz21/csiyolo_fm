"""Fixed-GPU coarse/sweep and fine_truth workers. Sequential entrypoint remains available.

All training arguments are inherited from pretrain.py. Each invocation owns one GPU
visibility setting, one pipeline directory and one temporary dataset.
"""
import copy,json,os,signal,subprocess,sys,tempfile,time,shutil
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.paths import relocate
from multipath.common import dump_json,start_run_log,run_output_dir
from multipath.tools import pretrain as sequential


def worker(config,stage):
    settings=relocate(json.loads(Path(config).read_text()));a=SimpleNamespace(**settings['launch']);b=SimpleNamespace(**settings['training']);root=Path(b.run_dir)
    if stage=='prepare':
        from multipath.data.pretrain_storage import prepare_pretrain
        from multipath.common import config_from_args
        from multipath.data.dataset import dataset_from_args
        from multipath.clusters.labels import LabelStore
        from collections import Counter
        if not (Path(b.data_dir)/'manifest.json').exists():
            # A previously interrupted preparation has no finished manifest.
            if Path(b.data_dir).exists():shutil.rmtree(b.data_dir)
            a.bandwidth_hz=b.bandwidth_hz;a.n_delay=b.n_delay;a.target_power_threshold_db=b.target_power_threshold_db;a.delay_window_policy=b.delay_window_policy
            artifacts=Path(b.data_dir).parent if hasattr(b,'resume_index') else root/'data'
            prepare_pretrain(a,b.data_dir,artifacts)
        if hasattr(b,'resume_index'):
            manifest=json.loads((Path(b.data_dir)/'manifest.json').read_text())
            if manifest['index_sha256']!=b.resume_index:
                raise ValueError('Rebuilt index differs from original run; training stopped before loading weights')
            print('Rebuilt index matches original:',b.resume_index,flush=True)
        cfg=config_from_args(b);train=dataset_from_args(b,cfg,'train');val=dataset_from_args(b,cfg,'val',sample_num=b.val_sample_num)
        store=LabelStore(train,b);counts=Counter()
        for data in [train,val]:
            for i in range(len(data)):
                record=store.get(data,i)
                for group in record['groups']:counts[group.get('equivalent',{}).get('rank',group['num_paths'])]+=1
                if (i+1)%10000==0:print(f'Preparing shared labels: {i+1}/{len(data)}',flush=True)
        store.rows.close()
        dump_json(root/'scheduler/prepared.json',dict(cluster_label_dir=str(store.path),counts=dict(counts),index_sha256=train.manifest['index_sha256']))
        dump_json(root/'data_view_counts.json',dict(train=dict(train.counts),val=dict(val.counts)))
        return
    if stage=='test':
        from multipath.tools.infer import parse_args
        from multipath.clusters.engine_fast import run_inference
        sys.argv=['infer','--pipeline-dir',str(root),'--data-dir',b.data_dir,'--split','test','--device',b.device,'--threads',str(b.threads),
            '--conf-thres',str(b.coarse_conf_thres),'--nms-distance',str(b.coarse_nms_distance),'--fine-conf-thres',str(b.fine_conf_thres),'--output-dir',b.output_dir]
        run_inference(parse_args());return
    from multipath.clusters.engine_fast import run_training
    b.parallel_worker=True;b.parallel_metadata_dir=str(root/'scheduler'/stage)
    b.cluster_stage='fine' if stage.startswith('fine_') else stage
    b.region_source='truth' if stage=='fine_truth' else 'predicted';b.stop_after=None
    b.resume_run=(root/stage/'last.pt').exists();b.resume=''
    b.simplify_checkpoint=str(root/'simplify/best.pt') if b.cluster_route=='simplify' and stage!='simplify' else ''
    b.coarse_checkpoint=str(root/'coarse/best.pt') if stage=='fine_predicted' else ''
    b.init_checkpoint=str(root/'fine_truth/best.pt') if stage=='fine_predicted' else ''
    run_training(b,stage_callback=sequential.tune_coarse if stage=='coarse' else None)


class Coordinator:
    def __init__(self,a,b,out,temporary,state=None,flow=None):
        self.a=a;self.b=b;self.out=Path(out);self.temporary=Path(temporary);self.children={}
        self.state=state or dict(execution='parallel_fixed_gpu_v1',temporary_dir=str(temporary),status='running',cleanup_complete=False,stages={})
        self.flow=flow or dict(cluster_mode=True,route=b.cluster_route,args=vars(b),stages={})
    def save(self):
        self.flow['args']=vars(self.b)
        dump_json(self.out/'run_args.json',vars(self.b));dump_json(self.out/'workflow.json',self.flow);dump_json(self.out/'lifecycle.json',self.state)
    def launch(self,stage):
        if self.state['stages'].get(stage)=='complete':return
        self.state['stages'][stage]='running';self.save()
        config=self.out/'scheduler'/f'{stage}_launch.json';dump_json(config,dict(launch=vars(self.a),training=vars(self.b)))
        folder=self.out/'scheduler'/stage;folder.mkdir(parents=True,exist_ok=True)
        log=(folder/'process.log').open('a',buffering=1)
        proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',str(config),stage],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        self.children[stage]=(proc,log);print(f'Started {stage}: pid={proc.pid}; log={folder/"process.log"}',flush=True)
    def wait(self):
        while self.children:
            for stage,(proc,log) in list(self.children.items()):
                code=proc.poll()
                if code is None:continue
                log.close();del self.children[stage]
                if code:
                    self.state['stages'][stage]='failed';self.save()
                    raise RuntimeError(f'{stage} exited {code}; see {self.out/"scheduler"/stage/"process.log"}')
                if stage not in ('prepare','test'):
                    wf=json.loads((self.out/'scheduler'/stage/'workflow.json').read_text())
                    self.flow['stages'][stage]=wf['stages'][stage]
                    if stage.startswith('fine_'):self.flow['final_stage']=stage
                if stage=='coarse':
                    selected=json.loads((self.out/'coarse_selection.json').read_text())['selected']
                    self.b.coarse_conf_thres=selected['conf'];self.b.coarse_nms_distance=selected['nms']
                self.state['stages'][stage]='complete';self.save();print(f'Completed {stage}',flush=True)
            if self.children:time.sleep(.5)
    def stop_children(self):
        for proc,log in self.children.values():
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for proc,log in self.children.values():
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            log.close()
        self.children.clear()
    def run(self):
        old={s:signal.getsignal(s) for s in [signal.SIGTERM,signal.SIGINT]}
        def stop(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
        for s in old:signal.signal(s,stop)
        self.state.update(status='running',cleanup_complete=False);self.save()
        try:
            self.launch('prepare');self.wait()
            prepared=json.loads((self.out/'scheduler/prepared.json').read_text())
            self.b.cluster_label_dir=prepared['cluster_label_dir'];self.b.prepared_cluster_counts=prepared['counts']
            self.flow.update(label_dir=self.b.cluster_label_dir,data_index_sha256=prepared['index_sha256'])
            if not self.a.prepare_only:
                if self.b.cluster_route=='simplify':self.launch('simplify');self.wait()
                if self.a.stop_after!='simplify':
                    self.launch('coarse')
                    if self.a.stop_after!='coarse':self.launch('fine_truth')
                    self.wait()
                    if self.a.stop_after=='fine_predicted':self.launch('fine_predicted');self.wait()
                if self.a.test_after and self.a.stop_after!='simplify':self.launch('test');self.wait()
            self.state['status']='complete';self.flow.update(status='complete',completed_through=self.a.stop_after)
        except BaseException as e:
            self.stop_children();self.state.update(status='failed',error=repr(e));self.save();raise
        finally:
            self.stop_children()
            if self.state['status']=='complete':
                shutil.rmtree(self.temporary);self.state['cleanup_complete']=True;self.state.pop('error',None)
            self.save()
            for s,h in old.items():signal.signal(s,h)
            print(f'Pipeline: {self.out}; temporary cleanup={self.state["cleanup_complete"]}',flush=True)


def resume_options(cli, saved, argv):
    explicit={arg.split('=',1)[0] for arg in argv}
    changes={}
    for name in ('input_device','gpu_input_batch_size','coarse_eval_every','coarse_eval_batch_size','progress_batches'):
        flag='--'+name.replace('_','-')
        old=getattr(saved,name,None)
        if old is None or flag in explicit:
            value=getattr(cli,name)
            setattr(saved,name,value)
            if old!=value:changes[name]=dict(previous=old,current=value)
    return changes


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':return worker(sys.argv[2],sys.argv[3])
    a=sequential.parse_args()
    if a.evaluate_run:return sequential.main()
    if a.resume_run:
        out=a.resume_run.resolve();state=relocate(json.loads((out/'lifecycle.json').read_text()))
        if state.get('execution')!='parallel_fixed_gpu_v1':raise ValueError('Use pretrain.py to resume sequential runs; parallel entry resumes its own runs only')
        if state['status']=='complete':print(f'Already complete: {out}');return
        cli=a
        a=SimpleNamespace(**relocate(json.loads((out/'launch_args.json').read_text())))
        b=SimpleNamespace(**relocate(json.loads((out/'run_args.json').read_text())))
        flow=relocate(json.loads((out/'workflow.json').read_text()));temporary=Path(state['temporary_dir'])
        if Path(b.run_dir).resolve()!=out or hasattr(b,'resume_index'):
            if Path(b.run_dir).resolve()!=out:
                parent=Path(cli.temp_root)
                parent.mkdir(parents=True,exist_ok=True)
                temporary=Path(tempfile.mkdtemp(prefix=out.name+'_',dir=parent))
                state['temporary_dir']=str(temporary)
                state['stages']['prepare']='pending'
                b.resume_index=flow['data_index_sha256']
                b.run_dir=str(out)
                b.data_dir=str(temporary/'paths')
                b.proposal_dir=str(temporary/'proposals')
                b.cluster_label_dir=None
                b.output_dir=str(cli.output_dir)
            a.index_scenario_root=json.loads((out/'launch_args.json').read_text())['scenario_root']
            a.scenario_root=str(cli.scenario_root)
            a.temp_root=str(temporary.parent)
            a.output_dir=b.output_dir
        changes=resume_options(cli,b,sys.argv[1:])
        if changes:
            state.setdefault('resume_options',[]).append(dict(time=time.time(),changes=changes))
        start_run_log(out)
        print('Resume acceleration overrides:',changes,flush=True)
        Coordinator(a,b,out,temporary,state,flow).run();return
    if a.pipeline!='all-path':raise ValueError('Initial fixed-GPU parallel scheduler supports --pipeline all-path')
    if a.stop_after=='simplify' and a.cluster_route!='simplify':raise ValueError('simplify stop requires simplify route')
    b=sequential.configure(a);b.method+='_parallel'
    out=run_output_dir(b,'train');start_run_log(out);dump_json(out/'launch_args.json',vars(a));(out/'data').mkdir();(out/'scheduler').mkdir()
    Path(a.temp_root).mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix=b.run_id+'_',dir=a.temp_root))
    b.data_dir=str(temporary/'paths');b.proposal_dir=str(temporary/'proposals');b.run_dir=str(out)
    Coordinator(a,b,out,temporary).run()

if __name__=='__main__':main()
