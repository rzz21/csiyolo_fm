"""Diagnose saved FP gains and reconstruction without running a network or dense CSI."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multipath.common import dump_json
from multipath.data.physics import ChannelConfig, to_grid, grid_distance


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', required=True)
    parser.add_argument('--truth-result-dir', required=True, help='Paired direct result with full true complex gains.')
    return parser.parse_args()


def gram(a,b,cfg):
    """Exact finite sums of the existing half-wave/OFDM basis, including 1/sqrt(K)."""
    delta=b[None,:,:]-a[:,None,:]
    def geometric(x,n):
        x=(x+.5)%1-.5
        return n*np.exp(1j*np.pi*(n-1)*x)*np.sinc(n*x)/np.sinc(x)
    result=geometric(delta[...,1]/2,cfg.shape[0])
    if cfg.array=='upa': result*=geometric(delta[...,2]/2,cfg.shape[1])
    return result*geometric(-delta[...,0]*cfg.bandwidth_hz/cfg.n_sc,cfg.n_sc)/cfg.n_sc


def diagnostic(record,truth,cfg,delay_tol,spatial_tol):
    combined='final_prediction' in record
    pred=record['final_prediction'] if combined else record['prediction']
    p=np.array(pred['params']).reshape(-1,3 if cfg.array=='upa' else 2)
    t=np.array(truth['truth_params']).reshape(-1,p.shape[1])
    prefix='final_fitted_gain_' if combined else 'fitted_gain_'
    g=np.array(record[prefix+'real'])+1j*np.array(record[prefix+'imag'])
    gt=np.array(truth['truth_gain_real'])+1j*np.array(truth['truth_gain_imag'])
    pairs=np.array(record['full_matched_indices'] if combined else record['matched_indices'],dtype=int).reshape(-1,2)
    tp=np.zeros(len(p),bool);tp[pairs[:,0]]=True;fp=~tp
    gpp=gram(p,p,cfg);gpt=gram(p,t,cfg);gtt=gram(t,t,cfg)
    power=float(np.vdot(gt,gtt@gt).real)
    def error(ids,coef):
        return max(0.,float((np.vdot(coef,gpp[np.ix_(ids,ids)]@coef)-2*np.vdot(coef,gpt[ids]@gt)).real+power)/power)
    ids=np.flatnonzero(tp)
    fitted=np.linalg.lstsq(gpp[np.ix_(ids,ids)]+1e-8*np.prod(cfg.shape)*np.eye(len(ids)),gpt[ids]@gt,rcond=None)[0]
    relative=20*np.log10(np.maximum(abs(g),1e-30)/max(abs(gt)))
    net=20/np.log(10)*np.array(pred['log_amp'])+20*np.log10(record['scale']/max(abs(gt)))
    distance=grid_distance(to_grid(p,cfg),to_grid(t,cfg),cfg.grid_shape)
    inside=np.any((np.abs(p[:,None,0]-t[None,:,0])*1e9<=delay_tol)&np.all(distance[...,:-1]<=spatial_tol,axis=-1),axis=1)
    fn=set(range(len(t)))-set(pairs[:,1]);fn_power=sum(abs(gt[list(fn)])**2)/sum(abs(gt)**2)
    result={'id':record['id'],'tp':int(tp.sum()),'fp':int(fp.sum()),'nmse_saved':record.get('full_clean_csi_nmse',record.get('clean_csi_nmse')),
            'nmse_analytic':error(np.arange(len(p)),g),'nmse_tp_only_fixed_gains':error(ids,g[ids]),
            'nmse_tp_only_refit':error(ids,fitted),'fp_inside_any_truth_gate':int((fp&inside).sum()),
            'fp_ls_relative_db':relative[fp].tolist(),'tp_ls_relative_db':relative[tp].tolist(),
            'fp_network_relative_db':net[fp].tolist(),'fp_confidence':np.array(pred['confidence'])[fp].tolist(),
            'fp_coefficient_power_fraction':float(sum(abs(g[fp])**2)/sum(abs(g)**2)) if len(g) else 0.,
            'fn_true_coefficient_power_fraction':float(fn_power)}
    return result


def main():
    args=parse_args();root=Path(args.result_dir)
    settings=json.loads((root/'run_args.json').read_text());cfg=ChannelConfig(**settings['channel_config'])
    truth={r['id']:r for r in map(json.loads,(Path(args.truth_result_dir)/'predictions.jsonl').open())}
    rows=[diagnostic(r,truth[r['id']],cfg,settings['inference']['delay_tol_ns'],settings['inference']['spatial_tol_bins']) for r in map(json.loads,(root/'predictions.jsonl').open())]
    fp=np.array([v for r in rows for v in r['fp_ls_relative_db']]);tp=np.array([v for r in rows for v in r['tp_ls_relative_db']]);net=np.array([v for r in rows for v in r['fp_network_relative_db']])
    summary={'samples':len(rows),'tp':sum(r['tp'] for r in rows),'fp':len(fp),
             'fp_ls_relative_db_quantiles_10_50_90':np.percentile(fp,[10,50,90]).tolist() if len(fp) else [],
             'tp_ls_relative_db_median':float(np.median(tp)) if len(tp) else None,
             'fp_network_relative_db_median':float(np.median(net)) if len(net) else None,
             'fp_below_minus10_db_fraction':float(np.mean(fp < -10)) if len(fp) else None,
             'fp_below_minus20_db_fraction':float(np.mean(fp < -20)) if len(fp) else None,
             'fp_inside_truth_gate_fraction':sum(r['fp_inside_any_truth_gate'] for r in rows)/len(fp) if len(fp) else None,
             'max_nmse_recompute_difference':max(abs(r['nmse_saved']-r['nmse_analytic']) for r in rows),
             'mean_nmse_all':float(np.mean([r['nmse_analytic'] for r in rows])),
             'mean_nmse_tp_only_fixed_gains':float(np.mean([r['nmse_tp_only_fixed_gains'] for r in rows])),
             'mean_nmse_tp_only_refit':float(np.mean([r['nmse_tp_only_refit'] for r in rows])),
             'median_fp_coefficient_power_fraction':float(np.median([r['fp_coefficient_power_fraction'] for r in rows])),
             'notes':'Full-path matching. Relative dB referenced to strongest true path in each channel. Coefficient power sums exclude cross terms, not CSI energy. TP-only removal uses truth, diagnostic only; no detection settings changed.'}
    dump_json(root/'fp_analysis.json',{'summary':summary,'samples':rows})
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
