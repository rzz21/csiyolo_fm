"""Generate 2000 Munich single-bounce channels in an isolated Sionna RT environment."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.paths import scenario_root, temp_root, output_root, relocate


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-env',action='store_true',help='Check packages/backend without generating data.')
    parser.add_argument('--backend',choices=['auto','cpu','cuda'],default='auto',help='Use CUDA_VISIBLE_DEVICES to select GPU.')
    parser.add_argument('--scene',choices=['munich','etoile','florence','san_francisco'],default='munich')
    parser.add_argument('--scenario-root',default=str(scenario_root()),help='Built-in geometry copied to ROOT/sionna/SCENE.')
    parser.add_argument('--frequency-hz',type=float,default=28e9)
    parser.add_argument('--tx-position',type=float,nargs=3,default=[8.5,21.,27.],help='Munich tutorial BS; change when selecting another city.')
    parser.add_argument('--bs-yaw-deg',type=float,default=0.,help='Local +x boresight azimuth; AoD stored in this frame.')
    parser.add_argument('--tx-power-dbm',type=float,default=0.)
    parser.add_argument('--rx-bounds',type=float,nargs=4,default=[-150.,150.,-150.,150.],metavar=('XMIN','XMAX','YMIN','YMAX'))
    parser.add_argument('--ue-height-m',type=float,default=1.5)
    parser.add_argument('--ground-z',type=float,default=0.)
    parser.add_argument('--ground-tolerance-m',type=float,default=1.,help='Exclude roof/building XY samples by downward ray intersection.')
    parser.add_argument('--num-samples',type=int,default=2000,help='Requested nonempty front-facing source channels, before power/delay view filters.')
    parser.add_argument('--max-candidates',type=int,default=50000)
    parser.add_argument('--batch-size',type=int,default=64,help='Candidate UE positions per tracing batch.')
    parser.add_argument('--samples-per-src',type=int,default=1000000)
    parser.add_argument('--max-num-paths-per-src',type=int,default=1000000,help='Solver budget per source, not top-K per channel.')
    parser.add_argument('--shard-size',type=int,default=512)
    parser.add_argument('--split-mode',choices=['random','spatial'],default='random')
    parser.add_argument('--split-ratios',type=float,nargs=3,default=[.8,.1,.1])
    parser.add_argument('--split-gap-m',type=float,default=2.5)
    parser.add_argument('--seed',type=int,default=42)
    # Keep --check-env usable even in an environment without NumPy.
    parser.add_argument('--output-dir',default=str(Path(__file__).resolve().parents[1]/'outputs'))
    parser.add_argument('--scene-tag',default=None)
    parser.add_argument('--method',default='paths')
    parser.add_argument('--run-id',default=None)
    args=parser.parse_args()
    if min(args.num_samples,args.max_candidates,args.batch_size,args.shard_size,args.samples_per_src,args.max_num_paths_per_src)<=0:
        parser.error('Counts must be positive')
    return args


def check_environment(backend):
    result={'python':sys.executable,'packages':{},'missing':[]}
    for name in ['sionna-rt','mitsuba','drjit','numpy','scipy','matplotlib']:
        try: result['packages'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result['missing'].append(name)
    if not result['missing']:
        try:
            import mitsuba as mi
            if backend!='auto':mi.set_variant({'cpu':'llvm_ad_mono_polarized','cuda':'cuda_ad_mono_polarized'}[backend])
            import sionna.rt
            result['variant']=mi.variant()
        except (ImportError,RuntimeError) as exc:result['backend_error']=str(exc)
    result['ready']=not result['missing'] and 'backend_error' not in result
    return result


def write_report(out,report,sampler):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lines=['# Sionna 城市单跳数据统计','',f'配置：{sampler.args.scene}，{sampler.args.frequency_hz/1e9:g} GHz；单BS，静态，LOS+一次镜面反射。',
           '关闭漫散射、透射和绕射；各向同性V极化参考单天线，后续按保存的AoD合成ULA/UPA。',
           f'目标{sampler.args.num_samples}条，实际保存{report["counts"]["stored_channels"]}条；完成：{report["complete"]}。','',
           '## 样本与LOS','', '```json',json.dumps(report['counts'],ensure_ascii=False,indent=2),'```',
           'LOS计数：`'+json.dumps(report['los_channels'])+'`。raw_nonempty包含后向全空、未保存的非空信道；retained_front为保存样本筛前向后的LOS状态。','',
           '## 径数分布','', '| 径数 | 原始已统计信道 | 前向筛选 | 前向+20dB |','|---|---|---|---|']
    hist=report['path_count_histograms']
    for n in sorted({int(k) for h in hist.values() for k in h}):
        lines.append('| '+str(n)+' | '+' | '.join(str(hist[k].get(n,0)) for k in ['raw','front','front_20db'])+' |')
    lines+=['','## 功率与后向路径','',f'后向路径比例：{report["back_path_fraction"]:.2%}。',
            '每信道后向路径功率和占比的0/50/90/100分位：'+str(report['back_power_fraction_quantiles_0_50_90_100']),
            '路径接收功率dBm的0/10/50/90/100分位：'+str(report['path_received_power_dbm_quantiles_0_10_50_90_100']),
            '这些是路径功率和，不等于包含交叉项的相干CSI能量。原始分片保留所有方向；训练Dataset筛前向并重合成CSI。',
            '减少后向损失可调整固定BS朝向或选择合适覆盖区域；不能将后向路径的标签简单翻转，也不能只删标签而保留其CSI。','',
            '## 速度与一致性','',f'总耗时{report["total_seconds"]:.2f}s，有效信道{report["valid_channels_per_second"]:.2f}/s。首batch含JIT预热；具体batch耗时见JSON。',
            f'原生Sionna参考单天线CFR对照最大NMSE：{report["max_reference_cfr_nmse"]:.3g}。',
            f'几何折线路径长度与c×时延最大差：{report["max_geometry_length_error_m"]:.3g}m。',
            '参考CFR验证覆盖所有原始径；不代表已经验证原生Sionna大阵列阵元排序。后续采用项目统一的正空间指数和1/sqrt(K)幅度约定。']
    (out/'ANALYSIS.md').write_text('\n'.join(lines)+'\n')
    fig,ax=plt.subplots(1,3,figsize=(15,4))
    for name,h in hist.items():ax[0].plot(list(h),list(h.values()),'o-',label=name)
    ax[0].set(xlabel='Path count',ylabel='Channels');ax[0].legend()
    ax[1].hist(sampler.power,bins=40);ax[1].set(xlabel='Path received power (dBm)',ylabel='Paths')
    p=np.array(sampler.positions);ax[2].scatter(p[:,0],p[:,1],c=sampler.los_flags,s=5,cmap='coolwarm')
    ax[2].scatter(*sampler.args.tx_position[:2],marker='*',c='black',s=100)
    ax[2].set(xlabel='x (m)',ylabel='y (m)',title='Stored UE: red LOS / blue NLOS');ax[2].set_aspect('equal')
    fig.tight_layout();fig.savefig(out/'overview.png',dpi=150);plt.close(fig)


def main():
    args=parse_args();env=check_environment(args.backend)
    print(json.dumps(env,indent=2))
    if not env['ready']:
        print('Use a separate Python 3.11 environment and install requirements-sionna.txt; existing DeepMIMO environments need no changes.')
        raise SystemExit(2)
    if args.check_env:return
    from multipath.common import run_output_dir,dump_json,start_run_log
    from multipath.data.storage import prepare_records
    from multipath.data.adapters.sionna_rt import CitySampler,EXTRA_FIELDS
    args.scene_tag=args.scene_tag or 'sionna_'+args.scene
    out=run_output_dir(args,'data',create=False)
    sampler=CitySampler(args)
    def records():
        start_run_log(out)
        dump_json(out/'prepare_args.json',vars(args));dump_json(out/'environment.json',env)
        yield from sampler
    manifest=prepare_records(records(),[args.scene],out,args.shard_size,args.split_gap_m,
                             args.split_mode,args.split_ratios,args.seed,'sionna_rt',EXTRA_FIELDS)
    manifest['angle_convention']='AoA global; AoD local with azimuth = global azimuth - bs_yaw_deg; global AoD retained in extra column.'
    manifest['gain_convention']='cir(normalize_delays=False) baseband gain; carrier phase included once; reference antenna at BS origin. No Doppler motion.'
    dump_json(out/'manifest.json',manifest)
    report=sampler.summary();dump_json(out/'generation_stats.json',report);write_report(out,report,sampler)
    print(json.dumps(report,indent=2))
    if not sampler.complete:print('Candidate limit reached: partial dataset saved and explicitly marked incomplete.')


if __name__=='__main__':main()
