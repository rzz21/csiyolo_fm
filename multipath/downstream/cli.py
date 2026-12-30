"""Shared CLI for offline feedback, downstream fitting and evaluation."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo
import torch
from multipath.paths import output_root
from multipath.common import dump_json, infer_scene, set_seed, start_run_log
from .feedback import generate, Evaluation

METHODS = {
    'reconstruction': ['physical'], 'estimation': ['physical','unet'],
    'interpolation': ['physical','unet'], 'frequency-extrapolation':['physical'],
    'spatial-extrapolation':['physical'], 'su-beam':['codebook','strongest'],
    'mu-precoding':['rzf','mrt','zf'], 'losnlos':['first-power','delay-spread','deepsets'],
    'localization':['geometry','deepsets'], 'reflector':['geometry-2d','vertical-wall']
}


def directory(a, kind):
    base = a.output_root/'downstream'/kind/infer_scene(a.data_dir)/'ula'
    parent = base/a.observation if kind == 'feedback' else base/a.task/a.method
    now = datetime.now(ZoneInfo('Asia/Shanghai'))
    while True:
        path = parent/now.strftime('%Y%m%d_%H%M%S')
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            now += timedelta(seconds=1)


def automatic(value):
    return None if value == 'auto' else float(value)


def parse(mode):
    p = argparse.ArgumentParser(description=__doc__)
    add = p.add_argument
    add('--data-dir', type=Path, required=True)
    add('--output-root', type=Path, default=output_root())
    add('--run',type=Path)
    add('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    add('--seed',type=int,default=42)
    add('--sample-num',type=int,default=-1)
    add('--fine-stage',choices=['fine_truth','fine_predicted'],default='fine_truth')
    add('--gain-method',choices=['network','ls','ridge','weighted-ridge','refine-ls','refine-ridge'],default='ls')
    for key,default in [('coarse-conf-thres',None),('coarse-nms-distance',None),
                        ('fine-conf-thres',.45),('ridge-alpha',.001),('refine-radius-bins',.5),('snr-db',10)]:
        add('--'+key,type=float,default=default)
    add('--refine-steps',type=int,default=5)
    add('--antenna-stride',type=int,default=4)
    add('--subcarrier-stride',type=int,default=4)
    if mode == 'encode':
        add('--observation',choices=['full','masked','noisy'],default='full')
        add('--split',choices=['train','val','test','all'],default='all')
    else:
        add('--feedback-dir',type=Path)
        add('--save-feedback',action='store_true')
        add('--task',choices=METHODS,required=True)
        add('--method',help=str(METHODS))
        add('--link-filter',choices=['all','los','nlos','front-los'])
        add('--batch-size',type=int,default=128)
        add('--ue-height-m',type=float)
        add('--position-target',choices=['local','global'],default='local')
        add('--side-information',choices=['known','unknown'],default='unknown')
        add('--use-height-difference',action=argparse.BooleanOptionalAction,default=True)
        add('--channel-normalization',choices=['element','total'],default='element')
    if mode == 'train':
        add('--epochs',type=int,default=50)
        add('--lr',type=float,default=.001)
        add('--lr-schedule',choices=['constant','cosine'],default='cosine')
        add('--weight-decay',type=float,default=.0001)
        add('--hidden-width',type=int)
        add('--train-ratio',type=float,default=1.)
        add('--resume-run',type=Path)
    if mode == 'infer':
        add('--split',choices=['train','val','test'],default='test')
        add('--checkpoint',type=Path)
        add('--save-predictions',action='store_true')
        for key,value in [('extra-subcarriers',512),('extra-antennas',32),('codebook-size',64),('num-users',4)]:
            add('--'+key,type=int,default=value)
        add('--tx-snr-db',type=float,default=10)
        add('--rzf-alpha',type=automatic,default=None,help='Default: users/SNR')
        add('--los-threshold',type=automatic,default=None,help='Default: select on validation')
        add('--los-delay-tol-ns',type=float,default=5)
        add('--los-direction-tol',type=float,default=.015625)
    if mode == 'train':
        # A resume can use the original inputs without repeating the full command.
        pre = argparse.ArgumentParser(add_help=False)
        pre.add_argument('--resume-run',type=Path)
        resume = pre.parse_known_args()[0].resume_run
        if resume:
            saved = json.loads((resume/'run_args.json').read_text())
            saved.pop('feedback_config',None)
            if saved.get('feedback_dir'):
                saved['run'] = None
            for key in ['data_dir','run','feedback_dir','output_root']:
                if saved.get(key):
                    saved[key] = Path(saved[key])
            p.set_defaults(**saved)
            for action in p._actions:
                if action.dest in saved:
                    action.required = False
    a = p.parse_args()
    if bool(a.run) == bool(getattr(a,'feedback_dir',None)):
        p.error('Specify one of --run or --feedback-dir')
    if min(a.antenna_stride,a.subcarrier_stride)<1 or min(a.ridge_alpha,a.refine_radius_bins)<0:
        p.error('Invalid sampling or regularization settings')
    if a.sample_num == 0:
        p.error('--sample-num must be positive or -1')
    if mode == 'encode':
        return a
    a.observation = {'estimation':'noisy','interpolation':'masked'}.get(a.task,'full')
    a.method = a.method or METHODS[a.task][-1 if mode=='train' else 0]
    if a.method not in METHODS[a.task]:
        p.error(f'{a.task} supports {METHODS[a.task]}')
    if a.method=='geometry':
        a.link_filter = a.link_filter or ('los' if a.side_information=='known' else 'front-los')
        if a.link_filter!='front-los' and not (a.link_filter=='los' and a.side_information=='known'):
            p.error('Geometry requires front-los or los with known side')
        if not a.use_height_difference:
            p.error('Geometry requires height difference')
    else:
        a.link_filter = a.link_filter or 'all'
    if mode=='infer' and a.task=='localization' and a.method=='deepsets' and a.checkpoint:
        ck = torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        a.position_target = ck.get('position_target','global')
        a.side_information = ck.get('side_information','unknown')
        a.use_height_difference = ck.get('use_height_difference',False)
    learned = a.method in ('deepsets','unet')
    if mode == 'train':
        if not learned or not 0<a.train_ratio<=1:
            p.error('Train unet or deepsets with 0 < train-ratio <= 1')
        a.hidden_width = a.hidden_width or (16 if a.method=='unet' else 128)
    elif learned and not a.checkpoint:
        p.error('Learned method requires --checkpoint')
    return a


@contextmanager
def feedback(a, splits):
    with tempfile.TemporaryDirectory(prefix='downstream_') as tmp:
        folder = a.feedback_dir
        if not folder:
            folder = directory(a,'feedback') if a.save_feedback else Path(tmp)
            print('Extracting feedback once:',folder,flush=True)
            generate(a,folder,splits)
        info = json.loads((folder/'manifest.json').read_text())
        if info['observation'] != a.observation:
            raise ValueError(f'{a.task} requires {a.observation} feedback')
        if a.feedback_dir:
            for key in ('gain_method','fine_conf_thres','snr_db','antenna_stride','subcarrier_stride'):
                setattr(a,key,info[key])
        if a.feedback_dir or a.save_feedback:
            a.feedback_dir = folder
        yield folder, info


def main(mode):
    a = parse(mode)
    set_seed(a.seed,2)
    category = {'encode':'feedback', 'train':'train', 'infer':'test'}[mode]
    out = getattr(a,'resume_run',None) or directory(a,category)
    start_run_log(out)
    if mode == 'encode':
        generate(a,out,['train','val','test'] if a.split=='all' else [a.split])
        return
    splits = ['train','val'] if mode=='train' else [a.split]
    if mode=='infer' and a.task=='losnlos' and a.method!='deepsets' and a.los_threshold is None:
        splits = list(dict.fromkeys(['val',a.split]))
    with feedback(a,splits) as (folder, info):
        dump_json(out/('resume_args.json' if getattr(a,'resume_run',None) else 'run_args.json'),
                  dict(vars(a),feedback_config=info))
        set_seed(a.seed,2)  # Same head initialization for cached and online UE runs.
        datasets = {s:Evaluation(a,folder,s) for s in splits}
        if mode=='train':
            from .learning import train
            train(a,out,datasets)
        else:
            from .metrics import evaluate
            report = evaluate(a,out,datasets)
            dump_json(out/'metrics.json',report)
            print(report)
