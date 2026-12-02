"""Batch precompute frozen LOS parameters; indexed, resumable temporary arrays."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from multipath.inference.los import channel_image,top_los
from multipath.data.physics import parameters,gains,synthesize,fit_gains

class LOSTable:
    def __init__(self,values,status,dim):
        self.values=values;self.status=status;self.dim=dim;self.index=None
    def at(self,index):
        state=int(self.status[index]);dim=self.dim
        if state==0:raise RuntimeError(f'LOS table row {index} is not prepared')
        if state==1:return dict(params=np.empty((0,dim)),gain=np.empty(0,complex),confidence=np.empty(0))
        v=self.values[index]
        return dict(params=np.array(v[:dim])[None],gain=np.array([complex(v[dim],v[dim+1])]),confidence=np.array([v[dim+2]]))
    def __call__(self,observed,scale):return self.at(self.index)


def prepare_los_table(data,checkpoint,batch_size=128):
    if data.mode!='estimated':return None
    if data.snr is not None:
        print('LOS table disabled: observation noise changes between epochs',flush=True);return None
    if batch_size<1:raise ValueError('LOS preparation batch size must be positive')
    estimator=data.los_estimator
    identity=hashlib.sha256()
    with Path(checkpoint).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):identity.update(chunk)
    spec=dict(config=data.config.to_dict(),dataset=data.manifest['index_sha256'],rows=len(data))
    identity.update(json.dumps(spec,sort_keys=True).encode())
    for m in data.rows:identity.update((json.dumps([m['id'],m['input_ids']])+'\n').encode())
    folder=data.root/'los_tables'/identity.hexdigest()[:24];folder.mkdir(parents=True,exist_ok=True)
    dim=len(data.config.grid_shape);n=len(data);vp=folder/'values.npy';sp=folder/'status.npy'
    # status is committed after values; unfinished rows are recomputed on resume.
    if not vp.exists() or not sp.exists():
        values=np.lib.format.open_memmap(vp,mode='w+',dtype='float64',shape=(n,dim+3))
        status=np.lib.format.open_memmap(sp,mode='w+',dtype='uint8',shape=(n,));status[:]=0;status.flush();values.flush()
    else:
        values=np.load(vp,mmap_mode='r+');status=np.load(sp,mmap_mode='r+')
    before=time.time();initial=int(np.count_nonzero(status));pending=[]
    print(f'LOS table: {folder}; ready={initial}/{n}; batch={batch_size}',flush=True)
    def flush():
        if not pending:return
        images=torch.stack([item[2] for item in pending]).to(estimator.device)
        with torch.no_grad():predictions=top_los(estimator.model(images),data.config)
        states=[]
        for (index,full,_),prediction in zip(pending,predictions):
            p=prediction['params']
            if len(p):
                g,_=fit_gains(full,p,data.config)
                values[index]=np.r_[p[0],g[0].real,g[0].imag,prediction['confidence'][0]];states.append(2)
            else:states.append(1)
        values.flush()
        for (index,_,_),state in zip(pending,states):status[index]=state
        status.flush();pending.clear()
    for index in range(n):
        if not status[index]:
            m=data.rows[index]
            if not m['effective_has_los']:status[index]=1
            else:
                raw=data.read_raw(m)[m['input_ids']]
                full=synthesize(parameters(raw,data.config),gains(raw,m['tx_power_dbm']),data.config,allow_delay_alias=True)
                scale=max(np.sqrt(float(np.mean(np.abs(full.astype(np.complex128))**2))),1e-30)
                pending.append((index,full,channel_image(full,scale,data.config)))
                if len(pending)>=batch_size:flush()
        if (index+1)%10000==0:print(f'LOS preparation: scanned={index+1}/{n} elapsed_s={time.time()-before:.1f}',flush=True)
    flush();status.flush()
    (folder/'manifest.json').write_text(json.dumps(dict(spec,ready=int(np.count_nonzero(status)),seconds=time.time()-before,batch_size=batch_size),indent=2)+'\n')
    table=LOSTable(values,status,dim);data.los_table=table;data.los_estimator=table
    original=data.observation
    def observation(index):
        table.index=index;return original(index)
    data.observation=observation
    print(f'LOS table complete: {n}/{n}; reused={initial}; elapsed_s={time.time()-before:.1f}',flush=True)
    return table
