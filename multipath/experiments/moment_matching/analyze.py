"""Additional paired diagnostics and reused K1 per-cluster baselines."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.stats import spearmanr
from run import make_labels,ChannelConfig,dense

def analyze(out):
    rr=[json.loads(x) for x in (out/'clusters.jsonl').read_text().splitlines()];report=[];diagnostics={}
    for order in [1,2]:
        rows=[r for r in rr if r['order']==order and r['compressed'] and r['rank']==(3 if order==1 else 6)]
        by={(r['channel'],r['cluster'],r['method']):r for r in rows};nm=[r for r in rows if r['method']=='nmse']
        report+=['',f'## {order}阶：满秩且实际压缩的簇（{len(nm)}个）']
        d={}
        if nm:
            for method in ['qr','max_volume']:
                pairs=[(by[r['channel'],r['cluster'],method]['nmse'],r['nmse']) for r in nm]
                d[method+'_over_nmse_mean_ratio']=float(np.mean([x for x,y in pairs])/np.mean([y for x,y in pairs]))
                d[method+'_strict_improvement_count']=sum(y<x*(1-1e-8) for x,y in pairs)
            d['worst_nmse']=max(r['nmse'] for r in nm);d['max_condition_all_methods']=max(r['condition'] for r in rows)
            d['max_gain_l1_ratio_all_methods']=max(r['gain_l1_ratio'] for r in rows)
            ratios=[r['normalized_bound']/np.sqrt(r['nmse']) for r in rows if r['nmse']>1e-24];d['median_bound_over_actual_norm']=float(np.median(ratios))
            d['median_spread_nmse_minus_qr']=float(np.median([r['spread']-by[r['channel'],r['cluster'],'qr']['spread'] for r in nm]))
            d['max_original_cancellation_ratio']=max(np.sqrt(64)*np.sum(np.abs(np.array(r['original_gain_real'])+1j*np.array(r['original_gain_imag'])))/np.sqrt(r['energy']) for r in nm)
            d['nmse_over_one_count']=sum(r['nmse']>1 for r in rows)
            for key in ['condition','gain_l1_ratio','spread']:
                vals=[r[key] for r in rows];v=spearmanr(vals,[r['nmse'] for r in rows]).statistic if len(rows)>2 and np.ptp(vals)>0 else None
                d['spearman_'+key+'_vs_nmse']=float(v) if v is not None and np.isfinite(v) else None
            report+=['','```json',json.dumps(d,indent=2),'```','', '这里的相关性混合三种选基策略，仅作描述，不说明因果。条件数/体积改善不保证信道误差改善。spread是所选点在展开原生格点中的平均两两距离。']
        if nm:
            report += ['',f'直接NMSE选基相对QR的平均簇误差降低约{d["qr_over_nmse_mean_ratio"]:.2f}倍；相对Max-volume降低约{d["max_volume_over_nmse_mean_ratio"]:.2f}倍。最差NMSE={d["worst_nmse"]:.6g}。',f'上界/实际相对范数误差的中位比值为{d["median_bound_over_actual_norm"]:.1f}，因此上界主要提供保守保证，不宜作为精确误差预测。',f'最大等效增益L1/真实增益L1为{d["max_gain_l1_ratio_all_methods"]:.3g}，本样本没有严重增益爆炸；这不排除更退化几何中的风险。', '散布程度须做同簇配对比较；不能由跨簇相关性推断最优基必然更分散。相消也会让参考信道能量较低，抬高相对NMSE。']
        diagnostics[str(order)]=d
    cfg=ChannelConfig();baselines=[]
    for r in rr:
        if r['order']!=1 or r['method']!='qr' or r['L']<=1:continue
        p=np.array(r['original_params']);g=np.array(r['original_gain_real'])+1j*np.array(r['original_gain_imag']);truth=dense(p,g,cfg);energy=float(np.linalg.norm(truth)**2)
        for method in ['virtual_ls','medoid_ls','strongest_ls']:
            labels=make_labels(p,g,np.zeros(len(g),bool),cfg,SimpleNamespace(cluster_delay_bins=1.,cluster_spatial_bins=1.,cluster_label=method))
            q=np.array([x['params'] for x in labels]);b=np.array([complex(x['gain_real'],x['gain_imag']) for x in labels]);error=float(np.linalg.norm(truth-dense(q,b,cfg))**2)
            baselines.append(dict(channel=r['channel'],cluster=r['cluster'],L=r['L'],method=method,K=len(b),nmse=error/energy))
    (out/'baseline_clusters.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in baselines))
    (out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    path=out/'report.md';text=path.read_text().split('\n## 选基诊断')[0];path.write_text(text+'\n## 选基诊断\n'+'\n'.join(report))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run_dir',type=Path);analyze(p.parse_args().run_dir)
