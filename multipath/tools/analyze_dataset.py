"""Analyze saved path shards and write reports/galleries inside the same dataset folder."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.common import dump_json
from multipath.data.dataset import PathDataset
from multipath.data.physics import ChannelConfig,directions
from multipath.visualization.plots import choose_samples,export_gallery


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',required=True)
    p.add_argument('--plot-num',type=int,default=8)
    return p.parse_args()


def main():
    args=parse_args();root=Path(args.data_dir).resolve()
    rows=[json.loads(l) for l in (root/'index.jsonl').open()]
    shards={}
    cohorts={name:[] for name in ['raw','front','front_20db']}
    power=[];delay=[];back=[];fractions=[];relative=[];doppler=[]
    yaw={str(a):{'paths':0,'nonempty_channels':0,'power_sum':0.} for a in range(0,360,30)}
    total_power=0.;vertices=[]
    for m in rows:
        if m['shard'] not in shards:
            with np.load(root/m['shard']) as f:shards[m['shard']]=(f['raw'],f['offsets'])
        raw,offset=shards[m['shard']];raw=raw[offset[m['row']]:offset[m['row']+1]]
        u=directions(raw);front=u[:,0]>=0
        keep=front & (raw[:,2]>=raw[front,2].max()-20)
        for key,mask in [('raw',np.ones(len(raw),bool)),('front',front),('front_20db',keep)]:
            cohorts[key].append({'paths':int(mask.sum()),'los':bool(np.any(raw[mask,7]==1))})
        p=10**((raw[:,2]-m['tx_power_dbm'])/10)
        total_power+=p.sum();back.extend((~front).tolist());fractions.append(float(p[~front].sum()/p.sum()))
        power.extend(raw[:,2]);delay.extend(raw[:,1]*1e9);relative.extend(raw[front,2]-raw[front,2].max())
        if raw.shape[1]>=15:
            doppler.extend(raw[:,13]);vertices.extend(raw[raw[:,11]!=0,8:11].tolist())
        for az,h in yaw.items():
            phi=np.deg2rad(float(az));mask=u[:,0]*np.cos(phi)+u[:,1]*np.sin(phi)>=0
            h['paths']+=int(mask.sum());h['nonempty_channels']+=int(mask.any());h['power_sum']+=float(p[mask].sum())
    report={'stored_channels':len(rows),'cohorts':{},'array_views':{}}
    for name,group in cohorts.items():
        hist=Counter(x['paths'] for x in group);los=sum(x['los'] for x in group)
        report['cohorts'][name]={'channels':len(group),'los_present':los,'nlos_only':len(group)-los,
                                'paths':sum(x['paths'] for x in group),'histogram':dict(sorted(hist.items()))}
    report.update(back_path_fraction=float(np.mean(back)),back_power_fraction_quantiles=np.percentile(fractions,[0,50,90,100]).tolist(),
                  received_power_dbm_quantiles=np.percentile(power,[0,10,50,90,100]).tolist(),
                  delay_ns_quantiles=np.percentile(delay,[0,50,95,99,100]).tolist(),
                  front_relative_power_db_quantiles=np.percentile(relative,[0,10,50,90,100]).tolist(),
                  max_abs_doppler_hz=float(np.max(abs(np.array(doppler)))) if doppler else None,
                  reflection_vertices=len(vertices),unique_reflection_vertices_rounded_mm=len(np.unique(np.round(vertices,3),axis=0)) if vertices else 0)
    for h in yaw.values():h['power_fraction']=h.pop('power_sum')/total_power
    report['yaw_sweep_on_stored_cohort']=yaw
    lines=['## 保存的2000条信道：统一分母分析','',
           '本节三种路径视图均以实际保存的信道为分母；前面的生成统计还包含额外采样的空信道、后向全空信道，不能混用。','',
           '| 路径视图 | 信道数 | LOS-present | NLOS-only | 总径数 |','|---|---|---|---|---|']
    for name,g in report['cohorts'].items():lines.append(f'| {name} | {g["channels"]} | {g["los_present"]} | {g["nlos_only"]} | {g["paths"]} |')
    lines+=['','| 径数 | 原始路径 | 前向路径 | 前向+20dB |','|---|---|---|---|']
    for n in sorted({n for g in report['cohorts'].values() for n in g['histogram']}):
        lines.append('| '+str(n)+' | '+' | '.join(f'{g["histogram"].get(n,0)} ({g["histogram"].get(n,0)/len(rows):.2%})' for g in report['cohorts'].values())+' |')
    for array,shape in [('ula',(64,1)),('upa',(32,32))]:
        data=PathDataset(root,ChannelConfig(array,shape),split='all')
        view={'filter_counts':dict(data.counts),'splits':dict(Counter(m['split'] for m in data.rows)),
              'histogram':dict(sorted(Counter(m['num_paths'] for m in data.rows).items())),
              'los_present':sum(m['effective_has_los'] for m in data.rows),
              'channels_with_near_pairs':sum(m['near_pairs']>0 for m in data.rows),
              'near_pairs':sum(m['near_pairs'] for m in data.rows)}
        report['array_views'][array]=view
        selected=choose_samples(data,args.plot_num)
        gallery=root/'gallery'/array
        samples=export_gallery(data,gallery,selected,dpi=120)
        dump_json(gallery/'samples.json',samples)
        dump_json(gallery/'config.json',{'channel_config':data.config.to_dict(),'split':'all','power_threshold_db':20,'noise_snr_db':None})
        lines+=['',f'### {array.upper()} {shape} 训练视图','',
                f'102.4MHz、1024子载波、前128时延格点（1.25μs），20dB筛选，无噪声。保留{len(data)}条，LOS-present={view["los_present"]}。',
                f'划分：{view["splits"]}；过滤：{view["filter_counts"]}。',
                f'有近邻径对的信道：{view["channels_with_near_pairs"]} ({view["channels_with_near_pairs"]/len(data):.2%})；近邻径对数：{view["near_pairs"]}。',
                '近邻指时延及每个空间方向余弦轴均不足一个原生傅里叶格点，不是严格的不可辨识定理。',
                f'[简单/复杂样本图集](gallery/{array}/index.html)：{len(samples)}例，含真值路径和oracle消除对照，没有网络预测。']
    lines+=['','### 功率、时延、后向与几何','',
            f'已保存信道中后向路径比例：{report["back_path_fraction"]:.2%}；每信道后向功率比例0/50/90/100分位：{report["back_power_fraction_quantiles"]}。',
            f'全部原始路径接收功率dBm的0/10/50/90/100分位：{report["received_power_dbm_quantiles"]}。',
            f'绝对时延ns的0/50/95/99/100分位：{report["delay_ns_quantiles"]}。',
            f'反射路径共{report["reflection_vertices"]}条，按毫米取整的不同反射点{report["unique_reflection_vertices_rounded_mm"]}个；这些是路径交互点，不是独立物体数。最大绝对Doppler：{report["max_abs_doppler_hz"]} Hz。',
            '原始路径仍保留在分片内。当前前向筛选会舍弃部分路径，但CSI与标签一起重新合成，不会残留未标注的后向分量。',
            'yaw扫描保存在analysis.json，仅针对已经按+x筛选后保留的样本，具有选择偏差，不能据此认定整个城市的最佳天线朝向。若要降低损失，可在全体候选上评估固定扇区朝向，或使用多个独立固定扇区；不能逐路径翻转方向。']
    dump_json(root/'analysis.json',report)
    p=root/'ANALYSIS.md';body=p.read_text().split('\n## 保存的2000条信道：统一分母分析')[0]
    p.write_text(body.rstrip()+'\n\n'+'\n'.join(lines)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
