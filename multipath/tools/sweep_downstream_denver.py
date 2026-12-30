"""Denver pilot. One shared payload at a time, summary CSV and inference weights only."""
import argparse
import csv
import json
from pathlib import Path
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from multipath.common import dump_json, infer_scene, set_seed, start_run_log
from multipath.paths import output_root
from multipath.downstream.cli import directory
from multipath.downstream.feedback import Evaluation, generate
from multipath.downstream.learning import train
from multipath.downstream.metrics import evaluate


def groups():
    for gain in ['ls','refine-ridge']:
        full = [('reconstruction','physical'), ('frequency-extrapolation','physical'),
                ('spatial-extrapolation','physical'), ('su-beam','strongest'),
                ('su-beam','codebook'), ('mu-precoding','mrt'), ('mu-precoding','zf'),
                ('mu-precoding','rzf'), ('losnlos','first-power'), ('losnlos','delay-spread')]
        full.append(('losnlos','deepsets'))
        for method in ('geometry','deepsets'):
            for side in ('unknown','known'):
                full.append(('localization',method+'_'+side))
        yield gain,'full',None,full
        for snr in (10,0,20):
            methods = [('estimation','physical')]
            if snr == 10:
                methods.append(('estimation','unet'))
            yield gain,'noisy',snr,methods
        yield gain,'masked',None,[('interpolation','physical'),('interpolation','unet')]


def write_table(out, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = out/'summary.tmp'
    with tmp.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out/'summary.csv')


def run_group(a,out,rows,gain,obs,snr,methods):
    key = f'{gain}_{obs}' + (str(snr) if snr is not None else '')
    jobs = [(f'{key}_{t}_{m}',t,m) for t,m in methods]
    complete = {r['group'] for r in rows if r['split']=='test'}
    jobs = [j for j in jobs if j[0] not in complete]
    if not jobs:
        return
    a.gain_method,a.observation,a.snr_db = gain,obs,snr
    a.link_filter = 'all'
    splits = ['val','test']
    if any(m.split('_')[0] in ('unet','deepsets') for _,_,m in jobs):
        splits.insert(0,'train')
    # Only the current feedback payload is temporary.
    with TemporaryDirectory(prefix='denver_') as tmp:
        folder = Path(tmp)
        print('Encoding',key,splits,flush=True)
        set_seed(a.seed,2)
        generate(a,folder,splits)
        data = {s:Evaluation(a,folder,s) for s in splits}
        for name,task,method in jobs:
            a = SimpleNamespace(**vars(a))
            for field in ('plan','hidden_width','checkpoint','split'):
                vars(a).pop(field,None)
            print('Running',name,flush=True)
            method,_,side = method.partition('_')
            a.task,a.method = task,method
            a.side_information = side or 'unknown'
            a.link_filter = ('los' if side=='known' else 'front-los') if method=='geometry' else 'all'
            sets = {s:Evaluation(a,folder,s) for s in ('val','test')} if method=='geometry' else data
            epoch = None
            learned = method in ('unet','deepsets')
            mapping = out/'directories.json'
            paths = json.loads(mapping.read_text()) if mapping.exists() else {}
            if name not in paths:
                paths[name] = {kind:str(directory(a,kind).resolve())
                               for kind in (['train','test'] if learned else ['test'])}
                dump_json(out/'directories.tmp',paths)
                (out/'directories.tmp').replace(mapping)
            test_dir = Path(paths[name]['test'])
            train_dir = Path(paths[name]['train']) if learned else None
            a.sweep_dir = str(out.resolve())
            if method in ('unet','deepsets'):
                set_seed(a.seed,2)
                a.hidden_width = 16 if method=='unet' else 128
                a.checkpoint = train_dir/'best.pt'
                dump_json(train_dir/'run_args.json',dict(vars(a),splits=['train','val']))
                train(a,train_dir,{s:sets[s] for s in ('train','val')},compact_best=a.checkpoint)
                epoch = torch.load(a.checkpoint,map_location='cpu',weights_only=False)['epoch']
            dump_json(test_dir/'run_args.json',dict(vars(a),splits=['val','test']))
            pair = []
            for a.split in ('val','test'):
                metrics = evaluate(a,test_dir,sets)
                filename = 'metrics.json' if a.split=='test' else 'val_metrics.json'
                dump_json(test_dir/filename,metrics)
                with (test_dir/'run.log').open('a') as log:
                    print(name,a.split,metrics,file=log)
                for key,stats in metrics.pop('by_link',{}).items():
                    if key=='all':
                        continue
                    for field,value in stats.items():
                        if field=='success':
                            metrics.update({f'{key}_success_{k}m':v for k,v in value.items()})
                        else:
                            metrics[key+'_'+field] = value
                if 'success' in metrics:
                    metrics.update({f'success_{k}m':v for k,v in metrics.pop('success').items()})
                pair.append(dict(group=name,gain=gain,observation=obs,snr_db=snr,
                                 link_filter=a.link_filter,side_information=side,best_epoch=epoch,train_dir=train_dir,test_dir=test_dir,**metrics))
            rows.extend(pair)
            write_table(out,rows)
            print('Finished',len(rows)//2,'groups',name,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path)
    p.add_argument('--data-dir',type=Path)
    p.add_argument('--output-root',type=Path,default=output_root())
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--sample-num',type=int,default=-1)
    p.add_argument('--fine-conf-thres',type=float,default=.45)
    p.add_argument('--channel-normalization',choices=['element','total'],default='element')
    p.add_argument('--resume-run',type=Path)
    opts = p.parse_args()
    if opts.resume_run:
        out = opts.resume_run
        config = json.loads((out/'run_args.json').read_text())
        for k in ('data_dir','run','output_root'):
            config[k] = Path(config[k])
        if config.get('version')!=2:
            p.error('Choose a new sweep directory to avoid mixing old metric definitions')
        config['device'] = opts.device
        a = SimpleNamespace(**config)
    else:
        if not opts.run or not opts.data_dir:
            p.error('Supply --run and --data-dir')
        a = SimpleNamespace(**vars(opts),version=2,position_target="local",use_height_difference=True,seed=42,fine_stage='fine_truth',
            coarse_conf_thres=None,coarse_nms_distance=None,ridge_alpha=.001,
            refine_steps=5,refine_radius_bins=.5,antenna_stride=4,subcarrier_stride=4,
            extra_subcarriers=512,extra_antennas=32,codebook_size=64,num_users=4,
            tx_snr_db=10,rzf_alpha=None,los_threshold=None,ue_height_m=None,
            save_predictions=False,lr=.001,lr_schedule='cosine',weight_decay=.0001,
            train_ratio=1.)
        sel = json.loads((a.run/'coarse_selection.json').read_text())['selected']
        a.coarse_conf_thres,a.coarse_nms_distance = sel['conf'],sel['nms']
        parent = a.output_root/'downstream'/'sweeps'/infer_scene(a.data_dir)/'ula'
        now = datetime.now(ZoneInfo('Asia/Shanghai'))
        while True:
            out = parent/now.strftime('%Y%m%d_%H%M%S')
            try:
                out.mkdir(parents=True)
                break
            except FileExistsError:
                now += timedelta(seconds=1)
        dump_json(out/'run_args.json',dict(vars(a),plan=list(groups())))
    start_run_log(out)
    rows = []
    if (out/'summary.csv').exists():
        with (out/'summary.csv').open() as f:
            rows = list(csv.DictReader(f))
    print('Planned groups:',sum(len(g[-1]) for g in groups()),'device:',a.device,flush=True)
    for group in groups():
        run_group(a,out,rows,*group)
    print('Complete:',out/'summary.csv',flush=True)


if __name__=='__main__':
    main()
