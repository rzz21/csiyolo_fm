"""Train downstream heads from fixed feedback; keep training targets separate."""
import json
import numpy as np
import torch
from torch import nn
from multipath.data.physics import synthesize, parameters, gains
from .models.networks import UNet, DeepSets, features, batch_inputs
from .bs.reconstruction import ad
from .bs.geometry import local_xy, restore_xy
from .feedback import known_side, height_prior


def model(task,method,width,extra=0):
    return UNet(width) if method=='unet' else DeepSets(width,2 if task=='localization' else 1, extra)


def xy_label(m,config):
    xy = np.array(m['rx'][:2],float)
    if config['position_target']=='local':
        xy = local_xy(m['tx'],m.get('bs_yaw_deg',0),xy)
        if config['side_information']=='known':
            xy[0] = abs(xy[0])
    return xy


def extra_features(m,config):
    if config['task']!='localization':
        return []
    values = []
    if config.get('use_height_difference',False):
        values.append(config['ue_height_m']-m['tx'][2])
    if config.get('side_information')=='known':
        values.append(known_side(m))
    return values


def reference(m,raw,cfg):
    return synthesize(parameters(raw,cfg),gains(raw,m['tx_power_dbm']),cfg)[:,0]


def target(a,m,raw,cfg,x,center,scale,config):
    if a.method=='unet':
        y = ad(reference(m,raw,cfg),cfg)
        return np.stack([y.real,y.imag])/x[1]
    if a.task=='localization':
        return (xy_label(m,config)-center)/scale
    return [float(m['original_has_los'])]


def train(a,out,data,*,compact_best=None):
    position = {}
    if a.task=='localization':
        position = dict(position_target=a.position_target,side_information=a.side_information,
                        use_height_difference=a.use_height_difference,
                        ue_height_m=height_prior(data['train'],a.ue_height_m) if a.use_height_difference else None)
    extra = len(extra_features(data['train'][0][1],dict(task=a.task,**position)))
    net = model(a.task,a.method,a.hidden_width,extra).to(a.device)
    opt = torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs) if a.lr_schedule=='cosine' else None
    loss_fn = nn.BCEWithLogitsLoss() if a.task=='losnlos' else nn.MSELoss()
    train_data = data['train']
    subset = np.random.default_rng(a.seed).permutation(len(train_data))[:max(1,int(a.train_ratio*len(train_data)))]
    center,scale = 0.,1.
    if a.task=='localization':
        xy = np.array([xy_label(train_data.ds.rows[train_data.indices[i]],position) for i in subset])
        center,scale = xy.mean(0),xy.std(0).clip(min=1.)
    config = dict(task=a.task,method=a.method,width=a.hidden_width,center=center,scale=scale,
                  index=train_data.info['index_sha256'],epochs=a.epochs,schedule=a.lr_schedule,**position)
    start,best = 0,float('inf')
    if a.resume_run:
        ck = torch.load(out/'last.pt',map_location=a.device,weights_only=False)
        if any(ck[k]!=config[k] for k in ('index','task','method','epochs','schedule')):
            raise ValueError('Resume requires the original dataset, task and schedule')
        if any(ck.get(k)!=v for k,v in position.items()):
            raise ValueError('Resume requires the original localization settings')
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        if sched:
            sched.load_state_dict(ck['scheduler'])
        start,best = ck['epoch'],ck['best']
        center,scale = ck['center'],ck['scale']
        config.update(center=center,scale=scale)
    # Small sweeps reuse immutable BS features across epochs, never full SF CSI.
    cache = {}
    for epoch in range(start,a.epochs):
        log = dict(epoch=epoch+1,lr=opt.param_groups[0]['lr'])
        for split,ds in data.items():
            training = split=='train'
            net.train(training)
            order = np.random.default_rng(a.seed+epoch).permutation(subset) if training else np.arange(len(ds))
            if a.method=='unet':
                order = [idx for idx in order if len(ds.feedback[ds.ds.rows[ds.indices[idx]]['id']].gain)]
                if not order:
                    raise ValueError(f'No nonempty feedback for U-Net {split}')
                log[split+'_nonempty'] = len(order)
            total = 0.
            for j in range(0,len(order),a.batch_size):
                xs,ys = [],[]
                for idx in order[j:j+a.batch_size]:
                    key = (split, idx)
                    if key in cache:
                        x, y_label = cache[key]
                    else:
                        rays,m,raw = ds[idx]
                        x = features(rays,ds.cfg,a.method,extra_features(m,config))
                        y_label = np.asarray(target(a,m,raw,ds.cfg,x,center,scale,config),dtype=np.float32)
                        if compact_best is not None:
                            cache[key] = (x, y_label)
                    xs.append(x)
                    ys.append(y_label)
                y = torch.as_tensor(np.array(ys),dtype=torch.float32,device=a.device)
                with torch.set_grad_enabled(training):
                    loss = loss_fn(net(*batch_inputs(xs,a.device)),y)
                    if training:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                total += loss.item()*len(xs)
            log[split] = total/len(order)
        if sched:
            sched.step()
        improved = log['val'] < best
        best = min(best,log['val'])
        if compact_best is not None:
            if improved:
                tmp = compact_best.with_suffix('.tmp')
                torch.save(dict(config,model=net.state_dict(),epoch=epoch+1,best=best),tmp)
                tmp.replace(compact_best)
            with (out/'run.log').open('a') as f:
                print(json.dumps(log),file=f)
            print(a.task,a.method,log,flush=True)
            continue
        ck = dict(config,model=net.state_dict(),optimizer=opt.state_dict(),
                  scheduler=sched.state_dict() if sched else None,epoch=epoch+1,best=best)
        for name in (['last','best'] if improved else ['last']):
            torch.save(ck,out/'stage.tmp')
            (out/'stage.tmp').replace(out/(name+'.pt'))
        print(log,flush=True)
        with (out/'history.jsonl').open('a') as f:
            f.write(json.dumps(log)+'\n')


@torch.inference_mode()
def predict(a,ds):
    ck = torch.load(a.checkpoint,map_location=a.device,weights_only=False)
    if (ck['task'],ck['method']) != (a.task,a.method):
        raise ValueError('Checkpoint and task differ')
    if a.task=='localization' and ck.get('use_height_difference'):
        ck['ue_height_m'] = height_prior(ds,a.ue_height_m)
    extra = len(extra_features(ds[0][1],ck))
    net = model(a.task,a.method,ck['width'],extra).to(a.device)
    net.load_state_dict(ck['model'])
    net.eval()
    for start in range(0,len(ds),a.batch_size):
        batch = [ds[i] for i in range(start,min(start+a.batch_size,len(ds)))]
        xs = [features(r,ds.cfg,a.method,extra_features(m,ck)) for r,m,_ in batch]
        y = net(*batch_inputs(xs,a.device))
        if a.task=='losnlos':
            y = y.sigmoid()
        for row,x,(r,m,_) in zip(y.cpu().numpy(),xs,batch):
            if a.method=='unet':
                yield (row[0]+1j*row[1])*x[1] if len(r.gain) else np.zeros_like(row[0],dtype=complex)
            elif a.task=='localization':
                side = known_side(m) if ck.get('side_information')=='known' else None
                yield restore_xy(m['tx'],m.get('bs_yaw_deg',0),row*ck['scale']+ck['center'],
                                 ck.get('position_target','global'),side)
            else:
                yield float(row[0])
