"""Compare paired direct/oracle runs without changing labels, noise or grouping."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.common import add_output_args, run_output_dir,dump_json, start_run_log


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direct-dir',type=str,required=True)
    parser.add_argument('--oracle-dir',type=str,required=True)
    add_output_args(parser)
    return parser.parse_args()


def main():
    args=parse_args();dirs=[Path(args.direct_dir),Path(args.oracle_dir)]
    settings=[json.loads((d/'run_args.json').read_text()) for d in dirs]
    if settings[0]['channel_config']!=settings[1]['channel_config']:raise ValueError('Different physical configuration')
    views=[s['effective_data_view'] for s in settings]
    if [v['los_mode'] for v in views]!=['direct','oracle']:raise ValueError('Expected direct then oracle')
    for key in ['power_threshold_db','max_paths','separable_only','noise_snr_db','seed']:
        if views[0][key]!=views[1][key]:raise ValueError(f'Unpaired view: {key}')
    for key in ['split','conf_thres','nms_distance','max_detections','delay_tol_ns','spatial_tol_bins']:
        if settings[0]['inference'][key]!=settings[1]['inference'][key]:raise ValueError(f'Unpaired evaluation: {key}')
    records=[]
    for d in dirs:
        with (d/'predictions.jsonl').open() as f:records.append({r['id']:r for r in map(json.loads,f)})
    if records[0].keys()!=records[1].keys():raise ValueError('Sample IDs differ')
    for key,a in records[0].items():
        b=records[1][key]
        if a['meta']['selected_ids']!=b['meta']['selected_ids'] or a['scale']!=b['scale']:
            raise ValueError(f'Unpaired path view or normalization: {key}')
        expected=[p for p,los in zip(a['truth_params'],a['truth_los']) if not los]
        if expected!=b['truth_params']:raise ValueError(f'NLOS targets changed: {key}')
    reports=[json.loads((d/'metrics.json').read_text()) for d in dirs]
    comparison={}
    for group in ['LOS-present/NLOS-paths','NLOS-only','LOS-present']:
        comparison[group]={'direct':reports[0]['groups'].get(group),'oracle':reports[1]['groups'].get(group)}
    from multipath.common import infer_scene
    args.array = settings[0]['channel_config']['array']
    args.scene_tag = args.scene_tag or infer_scene(views[0]['data_dir'])
    args.method = args.method or 'direct_oracle'
    out=run_output_dir(args, 'compare')
    start_run_log(out)
    dump_json(out/'comparison.json',{'paired_samples':len(records[0]),'groups':comparison,
              'notes':'Primary comparison is LOS-present/NLOS-paths. LOS-present all-path totals differ by design. Oracle subtraction uses truth and is not deployable. Separately trained checkpoints may have different optimization outcomes.'})
    print(f'Validated {len(records[0])} paired samples; {out}/comparison.json')


if __name__=='__main__':main()
