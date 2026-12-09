"""Compare K=1 equivalent labels on identical true clusters; no network training."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.common import add_data_args,add_output_args,config_from_args,run_output_dir,start_run_log,dump_json
from multipath.data.dataset import dataset_from_args
from multipath.data.physics import synthesize
from multipath.clusters.config import add_cluster_args,validate
from multipath.clusters.labels import make_labels
METHODS=['virtual_ls','medoid_ls','strongest_ls','power_weighted']
def summary(rows):
    valid=[r['nmse'] for r in rows if r['nmse'] is not None];energy=sum(r['energy'] for r in rows)
    return dict(count=len(rows),defined_nmse_count=len(valid),mean_nmse=float(np.mean(valid)) if valid else None,nmse_quantiles=np.quantile(valid,[0,.5,.9,1]).tolist() if valid else [],sum_group_error_over_sum_group_energy=sum(r['error'] for r in rows)/energy if energy else None)
def main():
    p=argparse.ArgumentParser(description=__doc__);add_data_args(p);add_output_args(p);add_cluster_args(p)
    p.add_argument('--split',choices=['train','val','test'],default='test');p.add_argument('--model-role',choices=['all-path','nlos'],default='all-path')
    a=p.parse_args();validate(a);cfg=config_from_args(a);data=dataset_from_args(a,cfg,a.split)
    a.method=a.method or 'cluster_label_comparison';out=run_output_dir(a,'test');start_run_log(out)
    dump_json(out/'run_args.json',dict(vars(a),channel_config=cfg.to_dict(),data_index_sha256=data.manifest['index_sha256']))
    records={m:[] for m in METHODS};channels={m:[] for m in METHODS};hist={};boundary=0;checked=0;max_difference=0.
    with (out/'groups.jsonl').open('w') as stream:
        for i in range(len(data)):
            meta,params,gain,los=data.view(i)
            if a.model_role=='nlos':keep=~los;params,gain,los=params[keep],gain[keep],los[keep]
            truth=synthesize(params,gain,cfg).astype(complex);truth_energy=float(np.sum(abs(truth)**2))
            for method in METHODS:
                labels=make_labels(params,gain,los,cfg,SimpleNamespace(**(vars(a)|{'cluster_label':method})))
                for j,g in enumerate(labels):
                    row=dict(channel=meta['id'],cluster=j,method=method,size=g['num_paths'],error=g['equivalent_error'],energy=g['energy'],nmse=g['equivalent_nmse'],params=g['params'],gain_real=g['gain_real'],gain_imag=g['gain_imag'])
                    records[method].append(row);stream.write(json.dumps(row)+'\n')
                    if method=='power_weighted':
                        hist[g['num_paths']]=hist.get(g['num_paths'],0)+1
                        pp=params[g['members']]
                        boundary+=int(np.any(np.ptp(pp[:,1:],axis=0)>1))
                        if checked<64 and g['num_paths']>1:
                            h=synthesize(pp,gain[g['members']],cfg).astype(complex)
                            approx=synthesize(np.array(g['params'])[None],np.array([complex(g['gain_real'],g['gain_imag'])]),cfg).astype(complex)
                            direct=float(np.sum(abs(h-approx)**2));max_difference=max(max_difference,abs(direct-g['equivalent_error'])/max(g['energy'],1e-30));checked+=1
                q=np.array([g['params'] for g in labels]).reshape(-1,len(cfg.grid_shape));z=np.array([complex(g['gain_real'],g['gain_imag']) for g in labels])
                recon=synthesize(q,z,cfg).astype(complex);error=float(np.sum(abs(truth-recon)**2))
                channels[method].append(dict(energy=truth_energy,error=error,nmse=error/truth_energy if truth_energy>1e-30 else None))
            if (i+1)%50==0:print(f'Compared {i+1}/{len(data)} channels',flush=True)
    result=dict(channels=len(data),split=a.split,group_size_histogram=hist,spatial_wrap_boundary_clusters=boundary,dense_check_groups=checked,max_dense_error_difference_over_energy=max_difference,methods={m:dict(all_clusters=summary(r),multipath_clusters=summary([x for x in r if x['size']>1]),target_channel_reconstruction=summary(channels[m])) for m,r in records.items()},scope='Ground-truth K=1 approximation, not learned detection F1. Same groups/selected target rays; no LS refit of power_weighted. Channel reference excludes non-target input paths. Spatial center is arithmetic, never circular.')
    dump_json(out/'metrics.json',result)
    lines=['# K=1真实簇等效径比较','',f'配置见run_args.json；{a.split}，{len(data)}信道；多径簇{sum(v for k,v in hist.items() if k>1)}个；跨空间周期边界簇{boundary}个。','', '| 方法 | 多径簇平均NMSE | 多径簇能量加权NMSE | 全部目标径信道平均NMSE |','|---|---:|---:|---:|']
    for m in METHODS:
        r=result['methods'][m];v=r['multipath_clusters'];lines.append(f"| {m} | {v['mean_nmse']:.6g} | {v['sum_group_error_over_sum_group_energy']:.6g} | {r['target_channel_reconstruction']['mean_nmse']:.6g} |" if v['mean_nmse'] is not None else f'| {m} | 无多径簇 | — | — |')
    lines+=['','NMSE为线性值，越小越好。这里比较标签的重构能力，不是训练后检测性能。完整目标信道NMSE包含簇间交叉项，不能用各簇NMSE平均代替。power_weighted严格保留复数增益相干和，不进行二次LS。']
    (out/'README.md').write_text('\n'.join(lines)+'\n');print(out)
if __name__=='__main__':main()
