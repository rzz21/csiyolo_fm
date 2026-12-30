"""Streaming raw-ray preparation with exact seeded 70/20/10 split and durable IDs."""
import gzip,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
from .disk_cache import JsonRows
from .adapters.pretrain_v3 import iter_true_grid,scenario_info
from ..common import dump_json


def prepare_pretrain(args, output, artifacts):
    output=Path(output);output.mkdir(parents=True)
    records=output/'unsplit.jsonl';chunk=[];shard=0;counts={};carrier={};all_counts=Counter()
    with records.open('w') as stream:
        def flush():
            nonlocal shard
            if not chunk:return
            raw=[x.pop('raw') for x in chunk];offsets=np.cumsum([0]+[len(x) for x in raw])
            name=f'paths_{shard:05d}.npz'
            np.savez_compressed(output/name,raw=np.concatenate(raw),offsets=offsets)
            for i,item in enumerate(chunk):stream.write(json.dumps(dict(item,shard=name,row=i))+'\n')
            chunk.clear();shard+=1
        for scenario in args.scenarios:
            meta,ids,bs,_=scenario_info(args.scenario_root,scenario);carrier[scenario]=float(meta['carrier_freq'])
            if not np.isclose(carrier[scenario],3.5e9,rtol=1e-5):raise ValueError(f'{scenario}: carrier {carrier[scenario]} differs from requested 3.5 GHz')
            c=Counter(selected_grid_users=len(ids));print(f'Preparing {scenario}: BS{bs}, {len(ids)} true-grid users',flush=True)
            for item in iter_true_grid(args.scenario_root,scenario):
                # Source is provenance in the hashed index, never the path used to load rays.
                if getattr(args,'index_scenario_root',None):
                    rel=Path(item['source']).relative_to(Path(args.scenario_root).resolve())
                    item['source']=str(Path(args.index_scenario_root)/rel)
                c['source_channels']+=1;raw=item['raw']
                if not len(raw):c['empty_channels']+=1;continue
                c['nonempty_channels']+=1;c['raw_paths']+=len(raw)
                if not np.isfinite(raw[:,:8]).all() or np.any(raw[:,1]<0):raise ValueError(f'Invalid rays: {item["id"]}')
                target=np.ones(len(raw),bool) if args.target_power_threshold_db is None else raw[:,2]>=raw[:,2].max()-args.target_power_threshold_db
                outside=raw[:,1]*args.bandwidth_hz>=args.n_delay
                policy=getattr(args,'delay_window_policy','target')
                if np.any(outside if policy=='input' else outside & target):c['excluded_delay_window']+=1;continue
                c['retained_weak_outside_paths']+=int((outside & ~target).sum())
                c['retained_weak_outside_channels']+=int(np.any(outside & ~target))
                c['retained_alias_period_paths']+=int(np.sum(raw[:,1]>=1024/args.bandwidth_hz))
                c['effective_channels']+=1;c['retained_input_paths']+=len(raw)
                c['target_paths']+=int(target.sum())
                chunk.append(item)
                if len(chunk)>=args.shard_size:flush()
            counts[scenario]=dict(c);all_counts.update(c);print(json.dumps(dict(scenario=scenario,**c)),flush=True)
        flush()
    rows=JsonRows(records);n=len(rows)
    if not n:raise ValueError('No channels remain after delay-window filtering')
    order=np.random.default_rng(args.seed).permutation(n);split=np.empty(n,dtype=np.uint8)
    nt=int(n*.7);nv=int(n*.2);split[order[:nt]]=0;split[order[nt:nt+nv]]=1;split[order[nt+nv:]]=2
    index=output/'index.jsonl';digest=hashlib.sha256()
    with index.open('wb') as f,gzip.open(Path(artifacts)/'sample_ids.jsonl.gz','wt') as keep:
        for i,m in enumerate(rows):
            m['split']=['train','val','test'][split[i]];line=(json.dumps(m)+'\n').encode();f.write(line);digest.update(line)
            keep.write(json.dumps({k:m[k] for k in ['id','split','source','user_id','scenario','bs']})+'\n')
    rows.close();records.unlink()
    manifest=dict(schema_version=2,source_adapter='deepmimo_v3',scenarios=args.scenarios,stored_links=n,shards=shard,
        index_sha256=digest.hexdigest(),counts=dict(all_counts),scenario_counts=counts,carrier_hz=carrier,
        delay_window_policy=getattr(args,'delay_window_policy','target'),split_counts=dict(train=nt,val=nv,test=n-nt-nv),splits=dict(mode='random',ratios=[.7,.2,.1],seed=args.seed),
        notes='LWM ADPL true-grid users; all source rays retained, no 20-path cap; nonempty and declared delay-window policy applied; ULA yaw=0, unlike LWM yaw=-135.')
    dump_json(output/'manifest.json',manifest);dump_json(Path(artifacts)/'data_summary.json',manifest)
    print(f'After {args.n_delay}-bin window: {n} effective channels; split={manifest["split_counts"]}',flush=True)
    return manifest
