"""Export simple/complex sample patterns, labels and optional inference overlays."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multipath.common import add_data_args, config_from_args, add_output_args, run_output_dir, dump_json, start_run_log
from multipath.data.dataset import dataset_from_args
from multipath.visualization.plots import choose_samples, export_gallery
from multipath.inference.los import attach_estimator


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument('--los-checkpoint', type=str, default='', help='Frozen LOS checkpoint for estimated residuals; inferred from predictions if provided.')
    parser.add_argument('--split',choices=['all','train','val','test'],default='all')
    parser.add_argument('--plot-num',type=int,default=8)
    parser.add_argument('--sample-indices',type=int,nargs='*',default=None,help='Exact indices in this filtered view.')
    parser.add_argument('--predictions-file',type=str,default='',help='infer.py predictions.jsonl; IDs are matched exactly.')
    parser.add_argument('--plot-dpi',type=int,default=150)
    add_output_args(parser)
    args=parser.parse_args()
    if args.plot_num<1 or args.plot_dpi<30:parser.error('Invalid plotting settings')
    return args


def main():
    args=parse_args();cfg=config_from_args(args)
    predictions={}
    if args.predictions_file:
        settings=json.loads((Path(args.predictions_file).parent/'run_args.json').read_text())
        args.model_role=settings['effective_data_view'].get('model_role')
        args.los_checkpoint=args.los_checkpoint or settings['effective_data_view'].get('los_checkpoint','')
        old=settings['channel_config']
        if old['array']!=cfg.array or tuple(old['shape'])!=cfg.shape or old['bandwidth_hz']!=cfg.bandwidth_hz or old['n_delay']!=cfg.n_delay or old['n_sc']!=cfg.n_sc:
            raise ValueError('Prediction/plot channel configuration mismatch')
        for name in ['power_threshold_db','max_paths','separable_only','los_mode','noise_snr_db','seed']:
            if settings['effective_data_view'][name]!=getattr(args,name):
                raise ValueError(f'Prediction/plot data view mismatch: {name}')
        with open(args.predictions_file) as f:
            predictions={r['id']:r for r in map(json.loads,f)}
    data=dataset_from_args(args,cfg,args.split)
    attach_estimator(data,args.los_checkpoint)
    if not len(data):raise ValueError('No eligible samples')
    selection=[('selected',i) for i in args.sample_indices] if args.sample_indices is not None else choose_samples(data,args.plot_num)
    if any(i<0 or i>=len(data) for _,i in selection):raise ValueError('Sample index out of range')
    out=run_output_dir(args, 'visualize')
    start_run_log(out)
    samples=export_gallery(data,out,selection,predictions,args.plot_dpi)
    dump_json(out/'run_args.json',vars(args));dump_json(out/'samples.json',samples)
    print(f'Wrote {len(samples)} samples: {out}/index.html')


if __name__=='__main__':main()
