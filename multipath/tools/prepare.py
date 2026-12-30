"""Prepare reusable city path shards. No CSI or training is generated here."""
import argparse
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multipath.paths import scenario_root, temp_root, output_root, relocate
from multipath.common import ROOT, dump_json, add_output_args, run_output_dir, start_run_log
from multipath.data.storage import prepare


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario-root', type=str, default=str(scenario_root()))
    parser.add_argument('--scenario', type=str, nargs='+', default=['city_18_denver'])
    parser.add_argument('--bs', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--path-sector', choices=['front','all'], default='front')
    parser.add_argument('--shard-size', type=int, default=512)
    parser.add_argument('--split-mode', choices=['spatial', 'random', 'ue-random'], default='spatial', help='Spatial regions, random channels, or random UEs grouped across BS.')
    parser.add_argument('--split-ratios', type=float, nargs=3, default=[.7, .15, .15], metavar=('TRAIN', 'VAL', 'TEST'), help='Positive ratios summing to 1; spatial mode uses UE-position quantiles.')
    parser.add_argument('--split-seed', type=int, default=42, help='Random channel partition seed; stored independently of training seed.')
    parser.add_argument('--split-gap-m', type=float, default=2.5, help='Buffer width around spatial split boundaries; ignored in random mode.')
    add_output_args(parser)
    args = parser.parse_args()
    if args.shard_size <= 0 or not math.isfinite(args.split_gap_m) or args.split_gap_m < 0 or args.split_seed < 0:
        parser.error('Invalid shard size or split gap')
    if not all(math.isfinite(v) and v > 0 for v in args.split_ratios) or not math.isclose(sum(args.split_ratios), 1., rel_tol=0, abs_tol=1e-9):
        parser.error('--split-ratios requires three positive finite ratios summing to 1')
    return args


def main():
    args = parse_args()
    out = run_output_dir(args, 'data', create=False)
    result = prepare(args.scenario_root, args.scenario, sorted(set(args.bs)), str(out), args.shard_size, args.split_gap_m,
                     args.split_mode, args.split_ratios, args.split_seed, args.path_sector)
    start_run_log(out)
    dump_json(out/'prepare_args.json', vars(args))
    print(result)


if __name__ == '__main__':
    main()
