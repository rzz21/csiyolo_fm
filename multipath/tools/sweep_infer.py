"""Validation-only confidence/NMS grid search on existing checkpoints; never retrain."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.common import ROOT,add_output_args,run_output_dir,dump_json,infer_scene,method_name,start_run_log


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints',nargs='+',required=True)
    p.add_argument('--conf-thresholds',type=float,nargs='+',default=[.05,.10,.15,.20,.30,.40,.50])
    p.add_argument('--nms-distances',type=float,nargs='+',default=[.5,.75,1.,1.5])
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--sample-num',type=int,default=-1)
    p.add_argument('--max-detections',type=int,default=50)
    p.add_argument('--fit-complex-gain',action=argparse.BooleanOptionalAction,default=False,help='Default skip final LS; LOS cancellation still fits its coefficient.')
    add_output_args(p,include_method=False)
    a=p.parse_args()
    if any(not 0<=x<=1 for x in a.conf_thresholds) or any(x<0 for x in a.nms_distances):p.error('Invalid thresholds/NMS distances')
    return a


def main():
    args=parse_args();specs=[]
    for checkpoint in args.checkpoints:
        path=Path(checkpoint).resolve();ck=torch.load(path,map_location='cpu',weights_only=False)
        saved=SimpleNamespace(**ck['args']);cfg=ck['channel_config']
        specs.append(dict(checkpoint=str(path),method=method_name(saved),scene=infer_scene(saved.data_dir),array=cfg['array'],fingerprint=ck['data_index_sha256']))
    if len({(s['scene'],s['array'],s['fingerprint']) for s in specs})!=1:
        raise ValueError('Sweep checkpoints must use the same scene, array and data split')
    args.scene_tag=args.scene_tag or specs[0]['scene'];args.array=specs[0]['array'];args.method='threshold_nms'
    out=run_output_dir(args,'test');start_run_log(out);dump_json(out/'run_args.json',vars(args))
    rows=[]
    def save():
        dump_json(out/'summary.json',rows)
        if rows:
            with (out/'summary.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for spec in specs:
        for threshold in dict.fromkeys(args.conf_thresholds):
            for nms in dict.fromkeys(args.nms_distances):
                child=SimpleNamespace(output_dir=args.output_dir,scene_tag=args.scene_tag,array=args.array,method=spec['method'],run_id=None)
                result=run_output_dir(child,'test',create=False)
                command=[sys.executable,str(ROOT/'tools/infer.py'),'--checkpoint',spec['checkpoint'],
                         '--split','val','--conf-thres',str(threshold),'--nms-distance',str(nms),
                         '--device',args.device,'--batch-size',str(args.batch_size),'--sample-num',str(args.sample_num),
                         '--max-detections',str(args.max_detections),'--output-dir',args.output_dir,
                         '--scene-tag',args.scene_tag,'--method',spec['method'],'--run-id',child.run_id,
                         '--fit-complex-gain' if args.fit_complex_gain else '--no-fit-complex-gain']
                subprocess.run(command,check=True)
                report=json.loads((result/'metrics.json').read_text())
                primary=report['groups']['all'];full=(report['all_path_metrics'] or report)['groups']['all']
                row={'method':spec['method'],'checkpoint':spec['checkpoint'],'split':'val',
                     'conf_thres':threshold,'nms_distance':nms,'samples':report['samples'],
                     **{k:full[k] for k in ['tp','fp','fn','precision','recall','f1']},
                     'primary_f1':primary['f1'],'primary_fp':primary['fp'],'primary_recall':primary['recall'],
                     **{k: report.get(k) for k in ['mean_clean_csi_nmse', 'mean_full_clean_csi_nmse', 'mean_los_response_nmse']},
                     'result_dir':str(result)}
                rows.append(row);save()
                dump_json(result/'sweep.json',{'summary_directory':str(out),'command':command})
    best=[]
    for spec in specs:
        candidates=[r for r in rows if r['checkpoint']==spec['checkpoint']]
        winner=max(candidates,key=lambda r:(r['f1'] or 0,r['recall'] or 0,-r['fp']))
        best.append(winner)
    dump_json(out/'best.json',{'selection':'Highest validation full-path micro F1, tie: recall then fewer FP. Oracle includes true LOS. No test set evaluated.','runs':best})
    lines=['# 验证集阈值/NMS扫描','',
           '只使用val，不训练、不访问test。按合并全路径micro F1选参，同分优先召回率，再优先更少FP；oracle合并真值LOS，仅作理想参考。',
           ('本次开启最终复数LS，summary.csv/json及各metrics.json保存CSI NMSE。' if args.fit_complex_gain else '本次关闭最终复数LS，不评价CSI重建NMSE。') + 'estimated LOS消除前的必要LS仍执行；选参标准仍为全路径F1。',
           'summary.csv/json保存每个配置和结果目录；best.json保存各模型最佳配置。下一步应固定参数再独立测试，不在test上选参。','',
           '| 方法 | 阈值 | NMS格距 | P | R | 全路径F1 | FP | 顶层任务F1 |','|---|---|---|---|---|---|---|---|']
    for r in best:lines.append(f'| {r["method"]} | {r["conf_thres"]} | {r["nms_distance"]} | {r["precision"]:.4f} | {r["recall"]:.4f} | {r["f1"]:.4f} | {r["fp"]} | {r["primary_f1"]:.4f} |')
    lines+=['','完整扫描（仅val）：','', '| 方法 | 阈值 | NMS格距 | P | R | F1 | FP |','|---|---|---|---|---|---|---|']
    for r in rows:lines.append(f'| {r["method"]} | {r["conf_thres"]} | {r["nms_distance"]} | {r["precision"]:.4f} | {r["recall"]:.4f} | {r["f1"]:.4f} | {r["fp"]} |')
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(f'Sweep summary: {out}')


if __name__=='__main__':main()
