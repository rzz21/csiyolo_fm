"""Validation-only coarse sweep over completed workflows and best/last checkpoints."""
import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--array', choices=['ula', 'upa', 'all'], default='ula')
    parser.add_argument('--scene', choices=['deepmimov3_city18', 'sionna_munich', 'all'], default='all')
    parser.add_argument('--conf-thres', nargs='+', type=float, default=[.05, .1, .2, .3, .4, .5])
    parser.add_argument('--nms-distance', nargs='+', type=float, default=[.5, .75, 1.])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    arrays = ['ula', 'upa'] if args.array == 'all' else [args.array]
    scenes = ['deepmimov3_city18', 'sionna_munich'] if args.scene == 'all' else [args.scene]
    for scene in scenes:
        for array in arrays:
            runs = []
            for p in sorted((ROOT/'outputs/train'/scene/array).glob('cluster_*/*/workflow.json')):
                flow = json.loads(p.read_text())
                if flow.get('status') == 'complete' and flow['stages'].get('coarse', {}).get('status') == 'complete':
                    runs.append((p.parent, flow['args']))
            print(f'{scene}/{array}: {len(runs)} completed workflows, {len(runs)*2*len(args.conf_thres)*len(args.nms_distance)} evaluations', flush=True)
            if args.dry_run or not runs:
                continue
            stamp = datetime.now(ZoneInfo('Asia/Shanghai'))
            sweep = ROOT/'outputs/test'/scene/array/'cluster_coarse_search'/stamp.strftime('%Y%m%d_%H%M%S')
            sweep.mkdir(parents=True)
            (sweep/'search_args.json').write_text(json.dumps(dict(vars(args), workflows=[str(p) for p, _ in runs], split='val'), indent=2))
            rows = []
            for run, saved in runs:
                for checkpoint in ['best', 'last']:
                    for threshold in args.conf_thres:
                        for nms in args.nms_distance:
                            parent = ROOT/'outputs/test'/scene/array/(saved['method']+'_coarse')
                            stamp = datetime.now(ZoneInfo('Asia/Shanghai'))
                            while (parent/stamp.strftime('%Y%m%d_%H%M%S')).exists():
                                stamp += timedelta(seconds=1)
                            run_id = stamp.strftime('%Y%m%d_%H%M%S')
                            output = parent/run_id
                            cmd = [sys.executable, str(ROOT/'tools/infer.py'), '--checkpoint', str(run/'coarse'/f'{checkpoint}.pt'),
                                   '--inference-stage', 'coarse', '--split', 'val', '--sample-num', '-1',
                                   '--conf-thres', str(threshold), '--nms-distance', str(nms), '--max-detections', '50',
                                   '--no-fit-complex-gain', '--device', args.device, '--threads', '2',
                                   '--output-dir', str(ROOT/'outputs'), '--scene-tag', scene, '--method', saved['method'], '--run-id', run_id]
                            print(f'{run.name} {saved["cluster_label"]} {checkpoint} threshold={threshold} nms={nms}', flush=True)
                            subprocess.run(cmd, cwd=ROOT.parent, check=True, stdout=subprocess.DEVNULL)
                            m = json.loads((output/'metrics.json').read_text()); g = m['groups']['all']
                            row = dict(training_dir=str(run), label=saved['cluster_label'], method=saved['method'], checkpoint=checkpoint,
                                       threshold=threshold, nms=nms, output_dir=str(output), split='val')
                            row.update({k:g.get(k) for k in ['precision', 'recall', 'f1', 'tp', 'fp', 'fn']})
                            row.update({k:m.get(k) for k in ['overall_member_coverage', 'matched_region_member_coverage', 'mean_proposals_per_channel', 'duplicate_proposals', 'background_proposals']})
                            rows.append(row)
                            with (sweep/'summary.csv').open('w') as f:
                                writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader(); writer.writerows(rows)
                            # One pair of selections per trained workflow; never compare different label tasks as interchangeable.
                            selections = {}
                            for training_dir in dict.fromkeys(r['training_dir'] for r in rows):
                                candidates = [r for r in rows if r['training_dir'] == training_dir]
                                eligible = [r for r in candidates if r['recall'] is not None and r['recall'] >= .99 and r['overall_member_coverage'] is not None and r['overall_member_coverage'] >= .99]
                                selections[training_dir] = dict(best_f1=max(candidates, key=lambda r:r['f1'] or 0),
                                    fine_entry=min(eligible, key=lambda r:(r['mean_proposals_per_channel'], -(r['f1'] or 0))) if eligible else None,
                                    fine_entry_rule='recall >= .99 and overall_member_coverage >= .99; minimize proposals/channel; ties maximize F1')
                            (sweep/'selections.json').write_text(json.dumps(selections, indent=2))
            (sweep/'COMPLETE').write_text(f'{len(rows)} validation evaluations completed\n')
            print(f'Summary: {sweep}', flush=True)


if __name__ == '__main__':
    main()
