import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_report(out,rows,s):
    dest=out/'figures';dest.mkdir(exist_ok=True)
    colors={'qr':'tab:blue','max_volume':'tab:orange','nmse':'tab:green'}
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for order,ax in zip([1,2],axes):
        for method,color in colors.items():
            r=[x for x in rows if x['order']==order and x['method']==method and x['compressed']]
            v=np.sort([x['nmse_db'] for x in r]);ax.plot(v,np.arange(1,len(v)+1)/max(len(v),1),label=method,color=color)
        ax.set(title=f'Order {order}: compressed clusters',xlabel='Full CFR NMSE (dB)',ylabel='CDF');ax.legend()
    fig.tight_layout();fig.savefig(dest/'nmse_comparison.png');plt.close(fig)
    rr=[r for r in rows if r['compressed']]
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for method,color in colors.items():
        r=[x for x in rr if x['method']==method]
        for ax,key in zip(axes[:2],['condition','gain_l1_ratio']):
            ax.scatter([x[key] for x in r],[max(x['nmse'],1e-30) for x in r],s=8,alpha=.5,label=method,color=color);ax.set(xscale='log',yscale='log',xlabel=key,ylabel='NMSE')
        axes[2].scatter([max(x['normalized_bound'],1e-30) for x in r],[max(np.sqrt(x['nmse']),1e-30) for x in r],s=8,color=color,label=method)
    axes[2].set(xscale='log',yscale='log',xlabel='Normalized bound',ylabel='Actual relative norm error');axes[2].plot([1e-12,1e4],[1e-12,1e4],'k--');axes[0].legend()
    fig.tight_layout();fig.savefig(dest/'conditioning_gain_bound.png');plt.close(fig)
    candidates=sorted([r for r in rr if r['method']=='nmse'],key=lambda r:r['nmse'])
    selected=[]
    if candidates:
        selected=[candidates[i] for i in sorted(set([0,len(candidates)//2,len(candidates)-1]))]
    for i,r in enumerate(selected):
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,method in zip(axes,colors):
            v=next(x for x in rows if x['channel']==r['channel'] and x['cluster']==r['cluster'] and x['order']==r['order'] and x['method']==method)
            p=np.array(v['original_params']);q=np.array(v['selected_params']);g=np.array(v['original_gain_real'])+1j*np.array(v['original_gain_imag'])
            ax.scatter(p[:,0]*1e9,p[:,1],s=20+100*abs(g)/max(abs(g)),label='True rays',c='gray');ax.scatter(q[:,0]*1e9,q[:,1],marker='x',s=90,c=colors[method],label='Equivalent positions')
            ax.set(xlabel='Delay (ns)',ylabel='uy',title=f'{method}: {v["nmse_db"]:.1f} dB');ax.legend()
        fig.suptitle(f'{r["channel"]} cluster={r["cluster"]}, L={r["L"]}, order={r["order"]}');fig.tight_layout();fig.savefig(dest/f'example_{i}.png');plt.close(fig)
    lines=['# 离线复矩匹配评测','', '所有已存储有效路径参与分簇：不筛前向、不筛功率、不裁128时延窗。簇阈值沿用1个时延/空间格点。完整CFR使用64天线×1024子载波、102.4 MHz。','', '先按场景固定种子抽样元数据，仅评测最大簇径数达到min-cluster-paths的信道（默认4，配置见run_args.json）；因此完整CSI统计是复杂信道条件样本，不代表数据集总体。小簇保留实际秩条径；压缩簇统计单独列出。','', '| 阶/方法 | 压缩簇数 | Mean NMSE | Median | P90 |','|---|---:|---:|---:|---:|']
    for k,v in s['groups'].items():
        v=v['compressed'];lines.append(f'| {k} | {v["count"]} | {v["mean"]} | {v["median"]} | {v["p90"]} |')
    lines+=['','## 完整CSI（各簇响应相加，包含簇间交叉项）','','| 阶/方法 | 信道数 | Mean NMSE | Median | P90 |','|---|---:|---:|---:|---:|']
    for k,v in s['channels'].items():lines.append(f'| {k} | {v["count"]} | {v["mean"]} | {v["median"]} | {v["p90"]} |')
    lines+=['',f'最大矩方程后向相对误差：{s["max_moment_backward"]:.3g}；上界违反数：{s["bound_violations"]}；最大等效/原始增益L1比：{s["max_gain_l1_ratio"]:.3g}。','', 'K1三种基线复用已有实现，其增益采用原有信道LS；仅作为不同预算参考。矩匹配A/B/C绝不采用信道LS。数值秩阈值为全矩阵最大奇异值的1e-12；候选需通过矩残差检查。','', '搜索目标使用完整CFR Gram矩阵，最终指标用complex128显式完整CFR计算。穷举上限/随机起点见run_args.json；非穷举只保证多起点局部搜索结果，不声称全局最优。运行时间为每簇阶段增量时间，NMSE搜索复用前序候选缓存。','', '物理公式：H[n,k]=sum beta/sqrt(Nf)*exp(j*pi*n*uy)*exp(-j*2*pi*k*B/Nf*tau)。空间周期展开与已有中心定义一致。上界前因子sqrt(Nt)/(P+1)!，相位使用f*x-n*y/2。上界与相对范数误差比较，不与NMSE直接比较。','', '灰点：真实径（大小表示幅度）；彩色叉：所选真实位置上的等效径。']
    (out/'report.md').write_text('\n'.join(lines))
