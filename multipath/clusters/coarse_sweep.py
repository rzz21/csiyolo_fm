"""One validation pass for all coarse thresholds, with bounded, resumable statistics."""
import json
import math
import time

import numpy as np
import torch

from multipath.common import dump_json
from multipath.data.physics import to_grid
from multipath.metrics.paths import Accumulator, match
from .patches import local_target, region_window


SAVE_INTERVAL = 5000


class Errors:
    def __init__(self, count=0, absolute=0., square=0.):
        self.count, self.absolute, self.square = count, absolute, square

    def append(self, value):
        self.count += 1
        self.absolute += abs(value)
        self.square += value * value


class SweepMetrics(Accumulator):
    """Only the all-group and overall coverage are used in coarse_selection.json."""
    def __init__(self, cfg, args, saved=None):
        super().__init__(cfg, getattr(args,'delay_tol_ns',10.), getattr(args,'spatial_tol_bins',1.))
        self.context = args.patch_context_bins
        saved = saved or {}
        self.hits = saved.get('hits', 0)
        self.total = saved.get('total', 0)
        self.row = self.groups['all']
        for key, value in self.row.items():
            old = saved.get('row', {}).get(key)
            self.row[key] = Errors(**(old or {})) if isinstance(value,list) else (old or 0)

    def state(self):
        return dict(hits=self.hits,total=self.total,
                    row={k:vars(v) if isinstance(v,Errors) else v for k,v in self.row.items()})

    def add_channel(self, pred, target, coords):
        p,t = pred['params'],target['params']
        pairs = match(p,t,self.config,self.delay_tol_ns,self.spatial_tol_bins)
        self._add('all',pred,target,pairs,range(len(p)),range(len(t)))
        self.total += len(coords)
        for i,j in pairs:
            members = target['groups'][j]['members']
            window = region_window(pred['regions'][i],self.config,self.context)
            _,hits = local_target(coords[members],np.zeros(len(members)),window,self.config)
            self.hits += hits

    def result(self, conf, nms):
        r = {k:v for k,v in self.row.items() if not isinstance(v,Errors)}
        tp,fp,fn = r['tp'],r['fp'],r['fn']
        r.update(precision=tp/(tp+fp) if tp+fp else None,
                 recall=tp/(tp+fn) if tp+fn else None,
                 f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
        for k,v in self.row.items():
            if not isinstance(v,Errors):
                continue
            mae = v.absolute/v.count if v.count else None
            if k=='count_abs_error':
                r['count_mae'] = mae
            else:
                r[k+'_mae'] = mae
                r[k+'_rmse'] = math.sqrt(v.square/v.count) if v.count else None
        return dict(conf=conf,nms=nms,metrics=r,coverage=self.hits/self.total if self.total else None)


@torch.no_grad()
def sweep(model,simplifier,val,store,cfg,args,device,out,keys):
    from .engine_fast import coarse_batches,decode_coarse,moment_mode
    decoder = decode_coarse
    if moment_mode(args):
        from multipath.equivalent.coarse import decode as decoder
    path = out/'coarse'/'sweep_progress.json'
    checkpoint = out/'coarse'/'best.pt'
    identity = [checkpoint.stat().st_mtime_ns, val.manifest['index_sha256'],len(val)]
    saved = {}
    if getattr(args,'resume_run',False) and path.exists():
        previous = json.loads(path.read_text())
        if previous['identity']==identity and previous['keys']==list(map(list,keys)):
            saved = previous
    start = saved.get('processed',0)
    states = saved.get('states',[None]*len(keys))
    stats = {key:SweepMetrics(cfg,args,state) for key,state in zip(keys,states)}
    processed = start
    before = time.monotonic()
    print(f'Coarse sweep: starting at {start}/{len(val)}, combinations={len(keys)}',flush=True)
    for items,outputs in coarse_batches(val,store,model,simplifier,cfg,args,device,start):
        coords = [to_grid(o['params'],cfg) for _,o,_ in items]
        for nms in sorted({n for _,n in keys}):
            thresholds = sorted(c for c,n in keys if n==nms)
            # Score-ordered greedy NMS and top-k cannot be affected by lower scores.
            predictions = decoder(outputs,cfg,thresholds[0],nms,args.coarse_max_detections)
            for pred,(_,_,target),coord in zip(predictions,items,coords):
                for conf in thresholds:
                    count = int(np.count_nonzero(pred['confidence']>=conf))
                    prefix = {k:v[:count] if isinstance(v,(np.ndarray,list)) else v for k,v in pred.items()}
                    stats[conf,nms].add_channel(prefix,target,coord)
        processed += len(items)
        if processed//SAVE_INTERVAL != (processed-len(items))//SAVE_INTERVAL or processed==len(val):
            tmp = path.with_suffix('.tmp')
            dump_json(tmp,dict(identity=identity,keys=keys,processed=processed,
                               states=[s.state() for s in stats.values()]))
            tmp.replace(path)
            print(f'Coarse sweep: {processed}/{len(val)} elapsed_s={time.monotonic()-before:.1f}',flush=True)
    return {key:s.result(*key) for key,s in stats.items()}
