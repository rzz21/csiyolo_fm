"""Continue every ULA workflow using its highest validation-F1 coarse configuration."""
import argparse,csv,json,sys,subprocess
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.paths import relocate
from multipath.clusters.engine import run_training
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--scene',choices=['all','deepmimov3_city18','sionna_munich'],default='all')
p.add_argument('--epochs',type=int,default=100)
p.add_argument('--batch-size',type=int,default=32)
p.add_argument('--fine-max-paths',type=int,default=8)
p.add_argument('--fine-width',type=int,default=32)
p.add_argument('--lr',type=float,default=.001)
p.add_argument('--fine-conf-thres',type=float,default=.5)
p.add_argument('--test-after',action='store_true',help='Fixed-threshold test inference after training; no test parameter selection.')
p.add_argument('--dry-run',action='store_true')
a=p.parse_args()
for scene in (['deepmimov3_city18','sionna_munich'] if a.scene=='all' else [a.scene]):
 rows=list(csv.DictReader((ROOT/'outputs/test'/scene/'CLUSTER_COARSE_ALL.csv').open()))
 for training in sorted(set(r['training_dir'] for r in rows)):
  if Path(training).parts[-3]!='ula':continue
  r=max((r for r in rows if r['training_dir']==training),key=lambda r:float(r['f1']))
  root=Path(training);saved=relocate(json.loads((root/'workflow.json').read_text()))['args']
  saved.update(cluster_stage='all',stop_after='fine_predicted',coarse_checkpoint=str(root/'coarse'/(r['checkpoint']+'.pt')),
    simplify_checkpoint=str(root/'simplify/best.pt') if saved['cluster_route']=='simplify' else '',
    coarse_conf_thres=float(r['threshold']),coarse_nms_distance=float(r['nms']),epochs=a.epochs,batch_size=a.batch_size,
    fine_max_paths=a.fine_max_paths,fine_width=a.fine_width,fine_conf_thres=a.fine_conf_thres,lr=a.lr,
    patch_context_bins=2,region_jitter_bins=1,device='cuda:0',run_id=None,resume='',init_checkpoint='',
    output_dir=str(ROOT/'outputs'))
  print(scene,saved['cluster_route'],saved['cluster_label'],saved['model_role'],saved['los_source'],r['checkpoint'],r['threshold'],r['nms'],flush=True)
  if a.dry_run:continue
  args=SimpleNamespace(**saved);run_training(args)
  out=Path(args.run_dir)
  (out/'coarse_selection.json').write_text(json.dumps(r,indent=2))
  if a.test_after:
   subprocess.run([sys.executable,str(ROOT/'tools/infer.py'),'--pipeline-dir',str(out),'--inference-stage','fine','--split','test',
     '--conf-thres',r['threshold'],'--nms-distance',r['nms'],'--fine-conf-thres',str(a.fine_conf_thres),'--device','cuda:0'],check=True,cwd=ROOT.parent)
