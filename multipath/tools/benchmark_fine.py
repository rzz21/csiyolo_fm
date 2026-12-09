"""Short real-region legacy/fast comparison; does not write to or stop the training run."""
import argparse,json,sys,time,tempfile,sqlite3,gc
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.paths import relocate
from multipath.common import config_from_args,run_output_dir,dump_json,set_seed,stable_seed
from multipath.data.dataset import PathDataset
from multipath.data.disk_cache import JsonRows
from multipath.clusters import engine,engine_fast
from multipath.clusters.fast import CachedLOS,SampleCache
from multipath.clusters.patches import crop,local_target
from multipath.data.physics import to_grid
from multipath.inference.los import attach_estimator

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--batches',type=int,default=3);p.add_argument('--device',default='cuda:0')
    p.add_argument('--input-device',choices=['cpu','gpu'],default='cpu')
    p.add_argument('--profile-prepare',action='store_true',help='Write CPU call profile for input preparation; adds timing overhead.')
    a=p.parse_args();root=a.run.resolve();saved=relocate(json.loads((root/'run_args.json').read_text()));args=SimpleNamespace(**saved)
    args.device=a.device;args.run_id=None;args.method+='_'+ 'fine_benchmark';args.batch_size=a.batch_size
    out=run_output_dir(args,'benchmark');dump_json(out/'run_args.json',dict(source_run=str(root),batch_size=a.batch_size,batches=a.batches,device=a.device,input_device=a.input_device,scope='real fine_truth regions; repeated batches measure cache-warm upper bound, not a full-epoch ETA'))
    set_seed(args.seed,args.threads);cfg=config_from_args(args);device=torch.device(a.device)
    temporary=Path(relocate(json.loads((root/'lifecycle.json').read_text()))['temporary_dir'])
    # Reuse an existing train view read-only; no million-channel view regeneration.
    candidates=sorted((temporary/'paths/views').glob('*.jsonl'),key=lambda p:p.stat().st_size,reverse=True)
    rows=JsonRows(candidates[0]);entries=JsonRows(temporary/'proposals/fine_truth_train_regions.jsonl')
    db=sqlite3.connect('file:'+str(Path(args.cluster_label_dir)/'labels.sqlite')+'?mode=ro',uri=True)
    class Store:
        def get(self,data,i):return relocate(json.loads(db.execute('SELECT value FROM labels WHERE id=?',(data.rows[i]['id'],)).fetchone()[0]))
    store=Store();order=np.random.default_rng(args.seed).choice(len(entries),min(len(entries),a.batch_size*a.batches),replace=False)
    chosen=[entries[int(i)] for i in order]
    for e in chosen:
        if rows[e['index']]['id']!=e['id']:raise ValueError('Existing train view does not match region indices')
    def dataset():
        d=PathDataset.__new__(PathDataset);d.root=temporary/'paths';d.config=cfg;d.rows=rows;d.shards=OrderedDict()
        d.mode=args.los_mode;d.role=args.model_role;d.snr=args.noise_snr_db;d.seed=args.seed;d.epoch=0;d.path_sector=args.path_sector
        d.manifest=relocate(json.loads((d.root/'manifest.json').read_text()));d.los_estimator=None
        attach_estimator(d,args.los_checkpoint,device);return d
    results=[]
    if a.profile_prepare:
        import cProfile
        profiler=cProfile.Profile()
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    with tempfile.TemporaryDirectory(prefix='fine_benchmark_') as temp:
        for mode in (['fast','gpu'] if a.input_device=='gpu' else ['legacy','fast']):
            set_seed(args.seed,args.threads);module=engine if mode=='legacy' else engine_fast
            data=dataset();model=module.create_model('fine_truth',args,cfg).to(device).train()
            if mode!='legacy':
                data.fine_sample_cache=SampleCache(128);data.loss_input=True
                if data.los_estimator is not None and data.snr is None:
                    import copy
                    from multipath.clusters.los_table import prepare_los_table
                    indices=list(dict.fromkeys(e['index'] for e in chosen));mapping={v:i for i,v in enumerate(indices)}
                    subset=copy.copy(data);subset.rows=[data.rows[i] for i in indices]
                    subset.root=Path(temp);subset.read_raw=data.read_raw
                    before=time.perf_counter();table=prepare_los_table(subset,args.los_checkpoint,128)
                    dump_json(out/f'los_preparation_{mode}.json',dict(seconds=time.perf_counter()-before,channels=len(indices),batch_size=128,scope='only selected benchmark channels, not full training dataset'))
                    class MappedTable:
                        def at(self,index):return table.at(mapping[index])
                    data.los_table=MappedTable()
            optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
            # Tiny warmup initializes kernels and optimizer without traversing the dataset.
            dim=len(cfg.grid_shape);patch=torch.zeros(2,*([6]*dim),device=device);coords=torch.zeros(6**dim,dim,device=device)
            loss,_=module.fine_loss(model([patch],[coords],engine.spacing(cfg,device)),[dict(coord=np.zeros((1,dim)),log_amp=np.zeros(1))]);loss.backward();optimizer.step();optimizer.zero_grad(set_to_none=True);sync()
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            for repeat in range(2):
                for offset in range(0,len(chosen),a.batch_size):
                    batch=chosen[offset:offset+a.batch_size];sync();start=time.perf_counter();patches=[];coordinates=[];targets=[]
                    if a.profile_prepare:profiler.enable()
                    gpu_samples=None
                    if mode=='gpu':
                        from multipath.clusters.gpu_input import samples as gpu_prepare
                        gpu_samples=gpu_prepare(data,store,[e['index'] for e in batch],cfg,device)
                    for e in batch:
                        image,o,t=gpu_samples[e['index']] if gpu_samples is not None else module.sample(data,store,e['index']);image=image.to(device)
                        rng=np.random.default_rng(stable_seed(e['id']+str(e['group']),args.seed))
                        patch,coord,window=crop(image,e['region'],cfg,args.patch_context_bins,args.region_jitter_bins,rng)
                        members=t['groups'][e['group']]['members'];pp=to_grid(o['params'],cfg)[members];aa=np.log(np.maximum(abs(o['gain'][members])/o['scale'],1e-30))
                        target,_=local_target(pp,aa,window,cfg);patches.append(patch);coordinates.append(coord);targets.append(target)
                    sync()
                    if a.profile_prepare:profiler.disable()
                    prepared=time.perf_counter()
                    output=model(patches,coordinates,engine.spacing(cfg,device));sync();forward=time.perf_counter()
                    loss,_=module.fine_loss(output,targets);sync();matched=time.perf_counter()
                    optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();sync();end=time.perf_counter()
                    row=dict(mode=mode,pass_index=repeat,batch=offset//a.batch_size,regions=len(batch),prepare_s=prepared-start,forward_s=forward-prepared,loss_match_s=matched-forward,backward_step_s=end-matched,total_s=end-start,peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None,patch_cells=sum(p[0].numel() for p in patches))
                    results.append(row);print(json.dumps(row),flush=True);dump_json(out/'timings.json',results)
            if hasattr(data.los_estimator,'db'):data.los_estimator.db.close()
            del data,model,optimizer,loss,output,patches,coordinates,targets;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
    if a.profile_prepare:
        import pstats
        with (out/'prepare_profile.txt').open('w') as stream:pstats.Stats(profiler,stream=stream).strip_dirs().sort_stats('cumulative').print_stats(60)
    db.close();rows.close();entries.close();print(f'Benchmark saved: {out}',flush=True)
if __name__=='__main__':main()
