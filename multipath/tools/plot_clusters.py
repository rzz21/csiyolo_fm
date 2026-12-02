"""Plot close-angle/close-delay test samples, including final merged predictions."""
import argparse
import csv
import html
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.data.dataset import dataset_from_args
from multipath.data.physics import ChannelConfig,to_grid,grid_distance,synthesize,angle_delay
from multipath.metrics.paths import match


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dirs',nargs='+',required=True)
    parser.add_argument('--plot-num',type=int,default=4)
    args=parser.parse_args()
    for directory in args.result_dirs:
        root=Path(directory);settings=json.loads((root/'run_args.json').read_text())
        cfg=ChannelConfig(**settings['channel_config']);saved=SimpleNamespace(**settings['effective_data_view'])
        data=dataset_from_args(saved,cfg,'test',sample_num=-1,model_role='all-path',los_mode='direct')
        predictions={r['id']:r for r in map(json.loads,(root/'predictions.jsonl').read_text().splitlines())}
        profiles=[]
        for i in range(len(data)):
            meta,p,g,los=data.view(i)
            if meta['id'] not in predictions or len(p)<2:continue
            dist=grid_distance(to_grid(p,cfg),to_grid(p,cfg),cfg.grid_shape)
            near=[(j,k) for j in range(len(p)) for k in range(j+1,len(p)) if np.all(dist[j,k]<1)]
            if near:profiles.append((i,near,len(p),meta['id']))
        # Selection uses only truth: highest near-pair count, then path count and ID.
        profiles.sort(key=lambda x:(-len(x[1]),-x[2],x[3]))
        out=root/'gallery_clusters';out.mkdir(exist_ok=True)
        summary=[];body=['<meta charset="utf-8"><h1>Close angle / close delay: final detections</h1>',
            '<p>Truth-selected samples; T=truth, P=prediction. Green/cyan=matched NLOS/LOS; red=missed truth; white x=matched prediction; yellow +=false positive. Matching tolerances do not prove physical resolvability.</p>']
        for number,(i,near,_,uid) in enumerate(profiles[:args.plot_num]):
            meta,p,g,los=data.view(i);record=predictions[uid]
            pp=np.asarray(record.get('final_prediction',record['prediction'])['params']).reshape(-1,p.shape[1])
            pairs=match(pp,p,cfg,settings['inference']['delay_tol_ns'],settings['inference']['spatial_tol_bins'])
            stored=np.asarray(record.get('full_matched_indices',record['matched_indices'])).reshape(-1,2)
            assert np.array_equal(pairs,stored),'Plot matching differs from inference'
            matched={int(t):int(pr) for pr,t in pairs};matched_pred=set(matched.values())
            prefix='final_fitted_gain_' if 'final_prediction' in record else 'fitted_gain_'
            gain=np.asarray(record[prefix+'real'])+1j*np.asarray(record[prefix+'imag'])
            clean=synthesize(p,g,cfg);recon=synthesize(pp,gain,cfg)
            ad=abs(angle_delay(clean,cfg));rd=abs(angle_delay(recon,cfg));ref=max(ad.max(),1e-30)
            # Native Fourier coordinates preserve the actual displayed bin spacing.
            tg=to_grid(p,cfg);pg=to_grid(pp,cfg)
            dims=[(-1,0)] if cfg.array=='ula' else [(-1,0),(-1,1),(1,0)]
            names=['delay bin','u_y bin'] if cfg.array=='ula' else ['delay / u_y','delay / u_z','u_z / u_y']
            planes=lambda a:[a] if cfg.array=='ula' else [a.max(axis=1),a.max(axis=0),a.max(axis=2)]
            fig,axes=plt.subplots(3,len(dims),figsize=(7*len(dims),14),squeeze=False,constrained_layout=True)
            closest=min(near,key=lambda jk:np.linalg.norm(grid_distance(tg[jk[0]:jk[0]+1],tg[jk[1]:jk[1]+1],cfg.grid_shape)))
            cluster=sorted(set(closest))
            def marks(ax,x,y,annotate=False):
                for j in range(len(p)):
                    color=('cyan' if los[j] else 'lime') if j in matched else 'red'
                    ax.scatter(tg[j,x],tg[j,y],s=85,facecolors='none',edgecolors=color,linewidths=1.7)
                    if annotate:ax.annotate(f'T{j}',(tg[j,x],tg[j,y]),xytext=(4,7),textcoords='offset points',color=color,fontsize=9)
                for j in range(len(pp)):
                    color='white' if j in matched_pred else 'yellow'
                    ax.scatter(pg[j,x],pg[j,y],marker='x' if j in matched_pred else '+',c=color,s=70)
                    if annotate:ax.annotate(f'P{j}',(pg[j,x],pg[j,y]),xytext=(4,-12),textcoords='offset points',color=color,fontsize=9)
            for col,((x,y),a,b) in enumerate(zip(dims,planes(ad),planes(rd))):
                for row,plane in enumerate([a,b,a]):
                    ax=axes[row,col];im=ax.imshow(20*np.log10(np.maximum(plane/ref,1e-4)),origin='lower',aspect='auto',vmin=-60,vmax=0,cmap='magma')
                    marks(ax,x,y,row==2)
                    ax.set(title=['True full channel + final detections','Final detected paths + fitted gains','Closest truth pair: zoom'][row],xlabel='Delay bin' if x==-1 else 'u_z bin',ylabel='u_y bin' if y==0 else 'u_z bin')
                    if row==2:
                        xx=tg[cluster,x];yy=tg[cluster,y]
                        ax.set_xlim(xx.min()-2,xx.max()+2);ax.set_ylim(yy.min()-2,yy.max()+2)
                    fig.colorbar(im,ax=ax,label='dB relative to true channel peak')
            tp=len(pairs);fp=len(pp)-tp;fn=len(p)-tp
            both=sum(j in matched and k in matched for j,k in near)
            fig.suptitle(f'{uid}\n{cfg.array.upper()} {root.parent.name}: conf={settings["inference"]["conf_thres"]}, NMS={settings["inference"]["nms_distance"]}; TP/FP/FN={tp}/{fp}/{fn}\nNear truth pairs={len(near)}, both members matched={both}\nGreen/cyan=matched truth, red=miss; white x=TP, yellow +=FP')
            tag=f'{number:02d}_close_angle_close_delay';fig.savefig(out/(tag+'.png'),dpi=140,bbox_inches='tight');fig.savefig(out/(tag+'.pdf'),bbox_inches='tight');plt.close(fig)
            pathrows=[]
            for j in range(len(p)):
                pathrows.append(dict(kind='truth',index=j,delay_ns=p[j,0]*1e9,uy=p[j,1],uz=p[j,2] if cfg.array=='upa' else '',los=bool(los[j]),matched_index=matched.get(j,''),relative_gain_db=float(20*np.log10(abs(g[j])/max(abs(g))))))
            reverse={pr:t for t,pr in matched.items()}
            for j in range(len(pp)):
                pathrows.append(dict(kind='prediction',index=j,delay_ns=pp[j,0]*1e9,uy=pp[j,1],uz=pp[j,2] if cfg.array=='upa' else '',los='',matched_index=reverse.get(j,''),relative_gain_db=float(20*np.log10(max(abs(gain[j]),1e-30)/max(abs(g))))))
            with (out/(tag+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(pathrows[0]));w.writeheader();w.writerows(pathrows)
            delta=grid_distance(tg,tg,cfg.grid_shape)
            item=dict(id=uid,tag=tag,truth_count=len(p),prediction_count=len(pp),tp=tp,fp=fp,fn=fn,near_pairs=[dict(truth_indices=[j,k],axis_distances_bins=delta[j,k].tolist(),matched_predictions=[matched.get(j),matched.get(k)],both_matched=j in matched and k in matched) for j,k in near],near_pair_count=len(near),both_matched_pairs=both,zoom_truth_indices=list(closest))
            (out/(tag+'.json')).write_text(json.dumps(item,indent=2));summary.append(item)
            body += [f'<h2>{html.escape(uid)}</h2><p>TP/FP/FN={tp}/{fp}/{fn}; close pairs both matched: {both}/{len(near)}</p>',f'<img style="max-width:100%" src="{tag}.png"><p><a href="{tag}.pdf">PDF</a> | <a href="{tag}.csv">Truth / prediction table</a> | <a href="{tag}.json">Close-pair matches</a></p>']
        (out/'index.html').write_text('\n'.join(body))
        (out/'samples.json').write_text(json.dumps(dict(selection='Truth only: descending near-pair count, path count, then ID. Same selection for direct/cancel.',near_definition='All native periodic spatial bin distances and delay bin distance < 1. ULA is effective uy, not full 3D angle.',result_dir=str(root),eligible_samples=len(profiles),samples=summary),indent=2))
        (out/'README.md').write_text('图集直接生成在对应test时间戳目录内。\n\n上排：真实完整信道幅度图及最终预测；中排：最终预测参数和保存的联合LS系数重建；下排：最近真实径对的局部放大（仍叠加全部真实径与预测）。UPA三列为delay–uy、delay–uz、uz–uy最大幅度投影，不是积分或切片；请结合CSV/JSON核对三维坐标，投影重叠不代表三维重合。\n\nT为真实径编号，P为预测编号。绿色/青色空圈为匹配成功NLOS/LOS，红圈为漏检；白叉为匹配预测，黄加号为误检。原生格点：时延9.765625ns；uy ULA64为0.03125、UPA32为0.0625，uz为0.0625。空间周期边界附近的近邻可能显示在图的两端。\n\n近邻定义为所有参数轴间隔均小于1个原生格点；不是严格物理不可分定理。两径均matched只表示在当前10ns/1空间格点容差下一对一匹配成功，不能保证幅相恢复或连续位置充分分辨。cancel使用合并LOS后的final_prediction，不只画NLOS头输出。样本只按真实复杂度排序，不按检测好坏挑选；每张CSV记录全部径及对应关系，JSON列出每对近邻是否两径都检出。\n')
        print(out,flush=True)

if __name__=='__main__':main()
