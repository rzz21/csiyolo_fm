"""Create truth-complexity-selected ULA coarse galleries in existing validation runs."""
import sys,json,csv,shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.data.dataset import dataset_from_args
from multipath.data.physics import ChannelConfig,synthesize,angle_delay,to_grid,grid_distance
from multipath.inference.los import attach_estimator
from multipath.clusters.engine import load_model
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)
for scene in ['deepmimov3_city18','sionna_munich']:
 rows=list(csv.DictReader((ROOT/'outputs/test'/scene/'CLUSTER_COARSE_ALL.csv').open()))
 selected=[]
 for route in ['param','simplify']:
  for mode in ['direct','oracle','cancel']:
   candidates=[r for r in rows if r['method']==f'cluster_{route}_{mode}']
   selected.append(max(candidates,key=lambda r:float(r['f1'])))
 links=[]
 for r in selected:
  root=Path(r['output_dir']);s=json.loads((root/'run_args.json').read_text());a=SimpleNamespace(**s['effective_data_view']);cfg=ChannelConfig(**dict(s['channel_config'],shape=tuple(s['channel_config']['shape'])))
  data=dataset_from_args(a,cfg,'val',sample_num=-1);attach_estimator(data,a.los_checkpoint,torch.device('cpu'))
  ids={m['id']:i for i,m in enumerate(data.rows)}
  records=[json.loads(x) for x in (root/'predictions.jsonl').read_text().splitlines()]
  profiles={}
  for rec in records:
   _,rawp,_,_=data.view(ids[rec['id']]);grid=to_grid(rawp,cfg);dist=grid_distance(grid,grid,cfg.grid_shape)
   near=[(j,k) for j in range(len(grid)) for k in range(j+1,len(grid)) if np.all(dist[j,k]<1)]
   profiles[rec['id']]=(near,len(grid))
  records=[x for x in records if profiles[x['id']][0]]
  records.sort(key=lambda x:(-len(profiles[x['id']][0]),-profiles[x['id']][1],x['id']))
  simplifier=load_model(Path(r['training_dir'])/'simplify/best.pt','cpu')[0] if 'simplify' in r['method'] else None
  out=root/'gallery_coarse'
  if out.exists():shutil.rmtree(out)
  out.mkdir();manifest=[]
  for k,rec in enumerate(records[:3]):
   o=data.observation(ids[rec['id']]);p=np.array(rec['truth_params']).reshape(-1,2);gain=np.array(rec['truth_gain_real'])+1j*np.array(rec['truth_gain_imag'])
   full=abs(angle_delay(o['full_observed'],cfg));inp=angle_delay(o['observed'],cfg);eq=abs(angle_delay(synthesize(p,gain,cfg),cfg));ref=max(full.max(),1e-30)
   panels=[(full,'Original full channel'),(abs(inp),'Coarse input / LOS residual'),(eq,'Equivalent label'),(abs(inp),'Coarse detections on input')]
   if simplifier is not None:
    z=inp/o['scale'];t=torch.from_numpy(np.stack([z.real,z.imag]).astype('float32'))
    with torch.no_grad():v=simplifier(t[None])[0].numpy()
    panels.insert(3,(abs(v[0]+1j*v[1])*o['scale'],'Predicted simplified channel'))
   fig,axs=plt.subplots(1,len(panels),figsize=(5*len(panels),5),constrained_layout=True)
   for ax,(im,title) in zip(axs,panels):
    plot=ax.imshow(20*np.log10(np.maximum(im/ref,1e-4)),origin='lower',aspect='auto',vmin=-60,vmax=0,cmap='magma');ax.set(title=title,xlabel='Delay bin',ylabel='uy bin')
   tg=to_grid(p,cfg);pg=to_grid(np.array(rec['prediction']['params']).reshape(-1,2),cfg);pairs=rec['matched_indices'];mt={t for pr,t in pairs};mp={pr for pr,t in pairs}
   raw=to_grid(np.array(rec['member_truth_params']).reshape(-1,2),cfg)
   fullgrid=to_grid(o['full_params'],cfg)
   for j,q in enumerate(fullgrid):
    color='orange' if o['full_los'][j] else 'cyan'
    axs[0].scatter(q[1],q[0],s=55,facecolors='none',edgecolors=color)
    axs[0].annotate(f'R{j}',(q[1],q[0]),color=color,fontsize=7)
   axs[1].scatter(raw[:,1],raw[:,0],s=20,c='cyan',marker='.')
   for j,q in enumerate(tg):
    axs[2].scatter(q[1],q[0],facecolors='none',edgecolors='lime',s=65)
    axs[-1].scatter(q[1],q[0],facecolors='none',edgecolors='lime' if j in mt else 'red',s=90)
    axs[-1].annotate(f'T{j}',(q[1],q[0]),color='lime' if j in mt else 'red',fontsize=7)
   for j,q in enumerate(pg):axs[-1].scatter(q[1],q[0],marker='x' if j in mp else '+',c='white' if j in mp else 'yellow',s=65)
   fig.colorbar(plot,ax=list(axs),label='dB relative to original full channel peak')
   fig.suptitle(f'{rec["id"]} | {r["label"]} | {a.model_role}/{a.los_source} | conf={r["threshold"]}, NMS={r["nms"]}\nGreen circle=matched equivalent truth; red circle=miss; white x=matched prediction; yellow +=FP; cyan dot=original target ray')
   name=f'{k:02d}_cluster';fig.savefig(out/(name+'.png'),dpi=140);fig.savefig(out/(name+'.pdf'));plt.close(fig)
   manifest.append(dict(sample_id=rec['id'],near_pairs=profiles[rec['id']][0],full_truth_params=o['full_params'].tolist(),full_truth_los=o['full_los'].tolist(),file=name+'.png',matched_indices=pairs,groups=rec['groups'],prediction=rec['prediction']))
  (out/'samples.json').write_text(json.dumps(manifest,indent=2))
  (out/'README.md').write_text('验证集图集；非测试集结果。模型目录按各方法/LOS设置的最高验证 F1 选择，样本按完整信道中近邻径对数降序、总径数降序、ID排序选择；近邻要求时延和方向每个轴都严格相差不到一个原生格点（空间轴按周期距离），同一数据集各方法使用相同规则，不按单样本检出成绩挑选。\n\n绿色空心圈：匹配等效真值；红圈：漏检等效真值；白色 x：匹配预测；黄色 +：误检；青色点：输入中的原始目标径。原始完整信道面板青色空心圈为 NLOS，橙色空心圈为 LOS，R 为原始径编号，与 T 无直接编号对应关系。T 为等效标签编号，匹配预测编号见 samples.json 的 [prediction, truth] 配对。所有面板共享原始完整信道峰值作为 dB 参考。方法二没有简化网络输出面板。\n')
  links.append(f'- {r["method"]} / {r["label"]}: [{len(manifest)} 个样本]({out.relative_to(ROOT/"outputs/test"/scene)}/README.md)')
  print(out,flush=True)
 doc=ROOT/'outputs/test'/scene/'CLUSTER_RESULTS.md';text=doc.read_text();text=text.replace('| direct |','| all-path / 无消除 |').replace('| oracle |','| nlos / oracle |').replace('| cancel |','| nlos / estimated |')
 text=text.split('\n## 控制参数')[0]
 text+='\n## 控制参数与训练流程说明\n\n目录后缀 direct/oracle/cancel 是历史命名。实际控制为 model-role=all-path，或 model-role=nlos 配合 los-source=oracle/estimated。本轮 estimated 的 coarse 直接在冻结 LOS 网络消除后的残差上训练，没有旧版 cancel 的 oracle NLOS 预训练→estimated 微调过程。方法一仍先训练 simplify 再训练 coarse。候选/信道是阈值与 NMS 后留下的候选簇总数除以评价信道数，包括正确、重复和背景候选。\n\n## 可视化\n\n'+ '\n'.join(links)+'\n';doc.write_text(text)
