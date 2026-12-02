"""Describe an exact training/evaluation view before generating expensive CSI."""
import argparse
from collections import Counter
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multipath.common import add_data_args, config_from_args, dump_json, add_output_args, run_output_dir, start_run_log
from multipath.data.dataset import dataset_from_args


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument('--split', choices=['all', 'train', 'val', 'test'], default='all')
    add_output_args(parser)
    return parser.parse_args()


def main():
    args = parse_args(); cfg = config_from_args(args)
    data = dataset_from_args(args, cfg, args.split)
    out = run_output_dir(args, 'stats')
    start_run_log(out)
    groups = {}
    for label in ['all', 'LOS-present', 'NLOS-only']:
        rows = [r for r in data.rows if label == 'all' or r['effective_has_los'] == (label == 'LOS-present')]
        groups[label] = {'links': len(rows), 'paths': sum(r['num_paths'] for r in rows),
                         'path_count_histogram': dict(sorted(Counter(r['num_paths'] for r in rows).items())),
                         'links_with_near_pairs': sum(r['near_pairs'] > 0 for r in rows),
                         'near_pairs': sum(r['near_pairs'] for r in rows)}
    delays=[]; powers=[]
    for i in range(len(data)):
        _, p, g, _ = data.view(i)
        delays.extend(p[:, 0]*1e9); powers.extend(20*np.log10(abs(g)))
    report = {'config': cfg.to_dict(), 'view_filter_counts': dict(data.counts), 'groups': groups,
              'delay_ns_quantiles_0_50_95_99_100': np.percentile(delays, [0,50,95,99,100]).tolist() if delays else [],
              'gain_db_quantiles_0_50_95_99_100': np.percentile(powers, [0,50,95,99,100]).tolist() if powers else [],
              'split_counts': dict(Counter(r['split'] for r in data.rows)),
              'notes': 'No-path and back-only links excluded at preparation. Gap regions excluded. Near-pair screen is not an identifiability theorem.'}
    dump_json(out/'stats.json', report); dump_json(out/'run_args.json', vars(args))
    print(report)


if __name__ == '__main__':
    main()
