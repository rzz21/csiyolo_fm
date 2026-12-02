"""Sweep fine confidence on validation; all NLOS models use estimated LOS removal."""
import argparse,csv,json,subprocess,sys
from pathlib import Path
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--scene',choices=['all','deepmimov3_city18','sionna_munich'],default='all')
p.add_argument('--thresholds',nargs='+',type=float,default=[.05,.1,.2,.3,.4,.5,.6,.7,.8])
p.add_argument('--dry-run',action='store_true')
a=p.parse_args()
for scene in (['deepmimov3_city18','sionna_munich'] if a.scene=='all' else [a.scene]):
 runs=[]
 for f in sorted((ROOT/'outputs/train'/scene/'ula').glob('cluster_*/*/workflow.json')):
  flow=json.loads(f.read_text());s=flow['args']
  if flow.get('status')=='complete' and flow.get('final_stage')=='fine_predicted' and s.get('stop_after')=='fine_predicted':runs.append((f.parent,s))
 print(scene,len(runs),'workflows',len(runs)*len(a.thresholds),'validation evaluations',flush=True)
 if a.dry_run or not runs:continue
 stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
 summary=ROOT/'outputs/test'/scene/'ula/fine_estimated_search'/stamp;summary.mkdir(parents=True)
 (summary/'search_args.json').write_text(json.dumps(dict(vars(a),split='val',runs=[str(r) for r,s in runs]),indent=2))
 rows=[]
 for run,s in runs:
  los=ROOT/'outputs/train'/scene/'ula/los'/('20261027_172347' if scene=='deepmimov3_city18' else '20261028_202431')/'best.pt'
  nlos=s['model_role']=='nlos';method=s['method']+'_fine'+('_eval_estimated' if nlos else '')
  for threshold in a.thresholds:
   stamp=datetime.now(ZoneInfo('Asia/Shanghai'));parent=ROOT/'outputs/test'/scene/'ula'/method
   while (parent/stamp.strftime('%Y%m%d_%H%M%S')).exists():stamp+=timedelta(seconds=1)
   rid=stamp.strftime('%Y%m%d_%H%M%S');out=parent/rid
   cmd=[sys.executable,str(ROOT/'tools/infer.py'),'--checkpoint',str(run/'fine_predicted/best.pt'),'--inference-stage','fine','--split','val',
    '--conf-thres',str(s['coarse_conf_thres']),'--nms-distance',str(s['coarse_nms_distance']),'--max-detections',str(s['coarse_max_detections']),
    '--fine-conf-thres',str(threshold),'--no-fit-complex-gain','--device','cuda:0','--threads','2','--scene-tag',scene,'--method',method,'--run-id',rid,'--output-dir',str(ROOT/'outputs')]
   if nlos:cmd+=['--los-source','estimated','--los-checkpoint',str(los)]
   print(run.name,s['cluster_label'],s['los_mode'],'->',('estimated' if nlos else 'direct'),'fine_conf',threshold,flush=True)
   subprocess.run(cmd,cwd=ROOT.parent,check=True,stdout=subprocess.DEVNULL)
   m=json.loads((out/'metrics.json').read_text());g=m['groups']['all'];full=(m.get('all_path_metrics') or m)['groups']['all']
   row=dict(training_dir=str(run),route=s['cluster_route'],label=s['cluster_label'],model_role=s['model_role'],train_los_source=s['los_mode'],eval_los_source='estimated' if nlos else 'direct',fine_threshold=threshold,coarse_threshold=s['coarse_conf_thres'],coarse_nms=s['coarse_nms_distance'],output_dir=str(out),split='val')
   for prefix,group in [('primary',g),('full',full)]:
    for k in ['precision','recall','f1']:row[prefix+'_'+k]=group[k]
   rows.append(row)
   with (summary/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
   best={key:max((r for r in rows if r['training_dir']==key),key=lambda r:r['full_f1'] or 0) for key in dict.fromkeys(r['training_dir'] for r in rows)}
   (summary/'best.json').write_text(json.dumps(best,indent=2))
 (summary/'COMPLETE').write_text(f'{len(rows)} evaluations\n')
 print(summary,flush=True)
