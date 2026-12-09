"""Standalone stage-one inference and grouped evaluation from a saved checkpoint."""
import argparse
import json
import sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multipath.paths import relocate
from multipath.common import add_output_args, run_output_dir, dump_json, set_seed, optional_float, start_run_log
from multipath.data.physics import ChannelConfig, fit_gains, synthesize
from multipath.data.dataset import dataset_from_args, collate
from multipath.models.detector import Detector
from multipath.inference.decode import decode
from multipath.inference.los import attach_estimator, top_los, response_error
from multipath.metrics.paths import Accumulator
from multipath.metrics.weak_paths import classify_weak
from collections import Counter


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--pipeline-dir', default='', help='Cluster workflow directory; loads its saved stages.')
    parser.add_argument('--cluster-mode', action=argparse.BooleanOptionalAction, default=None, help='Default auto-detect from checkpoint/pipeline.')
    parser.add_argument('--inference-stage', choices=['auto','coarse','fine'], default='auto', help='Cluster mode: auto uses the selected checkpoint, otherwise latest available coarse/fine stage.')
    parser.add_argument('--fine-conf-thres', type=float, default=None)
    parser.add_argument('--region-source', choices=['predicted','truth'], default='predicted', help='Truth is a clearly labelled diagnostic only.')
    add_output_args(parser)
    parser.add_argument('--data-dir', type=str, default='', help='Optional replacement path; dataset fingerprint must match checkpoint.')
    parser.add_argument('--split', choices=['train','val','test'], default='test')
    parser.add_argument('--sample-num', type=int, default=-1)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--conf-thres', type=float, default=.05, help='AP is truncated below this threshold; lower for full PR sweeps.')
    parser.add_argument('--nms-distance', type=float, default=.5, help='Grid-distance duplicate suppression; 0 disables for cluster experiments.')
    parser.add_argument('--max-detections', type=int, default=50)
    parser.add_argument('--delay-tol-ns', type=float, default=10.)
    parser.add_argument('--spatial-tol-bins', type=float, default=1.)
    parser.add_argument('--fit-complex-gain', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--pipeline', choices=['direct', 'cancel'], default=None, help='Default derived from checkpoint role: NLOS uses cancel.')
    parser.add_argument('--los-source', choices=['oracle', 'estimated'], default=None, help='Cancellation source; defaults to checkpoint setting.')
    parser.add_argument('--los-checkpoint', type=str, default='', help='Override frozen LOS checkpoint for estimated cancellation.')
    parser.add_argument('--los-mode', choices=['direct','oracle'], default=None, help='Override only for explicitly cross-distribution diagnostics.')
    parser.add_argument('--noise-snr-db', type=str, default='checkpoint', help='checkpoint, none, or a numeric SNR.')
    args = parser.parse_args()
    args.fit_complex_gain_explicit = any(v in sys.argv[1:] for v in ["--fit-complex-gain","--no-fit-complex-gain"])
    if not args.checkpoint and not args.pipeline_dir:
        parser.error("Provide --checkpoint or --pipeline-dir")
    if args.fine_conf_thres is not None and not 0 <= args.fine_conf_thres <= 1:
        parser.error("Invalid fine threshold")
    if not 0 <= args.conf_thres <= 1 or min(args.batch_size, args.threads, args.max_detections, args.delay_tol_ns, args.spatial_tol_bins) <= 0 or args.nms_distance < 0:
        parser.error('Invalid inference settings')
    return args


def main():
    args = parse_args()
    cluster = bool(args.pipeline_dir)
    if args.checkpoint:
        cluster = cluster or relocate(torch.load(args.checkpoint, map_location='cpu', weights_only=False)).get('cluster_mode', False)
    if args.cluster_mode is False and cluster:
        raise ValueError('Cluster checkpoint requires cluster inference')
    if cluster or args.cluster_mode:
        from multipath.clusters.engine import run_inference
        return run_inference(args)
    if args.inference_stage != 'auto':
        raise ValueError('--inference-stage applies to cluster models only')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    ckpt = relocate(torch.load(args.checkpoint, map_location='cpu', weights_only=False))
    saved = SimpleNamespace(**ckpt['args']); set_seed(saved.seed, args.threads)
    if args.data_dir:
        saved.data_dir = args.data_dir
    role = getattr(saved, 'model_role', 'nlos' if saved.los_mode != 'direct' else 'all-path')
    if args.los_mode is not None and role != 'los':
        role = 'nlos' if args.los_mode == 'oracle' else 'all-path'
    pipeline = args.pipeline or ('cancel' if role == 'nlos' else 'direct')
    if (pipeline == 'cancel') != (role == 'nlos'):
        raise ValueError('Cancel pipeline requires a NLOS checkpoint; direct requires all-path or LOS')
    saved.model_role = role
    if args.los_source and pipeline != 'cancel':
        raise ValueError('--los-source applies only to cancellation')
    if args.los_source:
        saved.los_mode = args.los_source
    elif args.los_mode is not None:
        saved.los_mode = args.los_mode
    if pipeline == 'cancel' and saved.los_mode == 'direct':
        raise ValueError('Cancellation source must be oracle or estimated')
    saved.los_source = saved.los_mode if pipeline == 'cancel' else None
    saved.los_checkpoint = args.los_checkpoint or getattr(saved, 'los_checkpoint', '')
    if args.noise_snr_db != 'checkpoint':
        saved.noise_snr_db = optional_float(args.noise_snr_db)
    cfg = ChannelConfig(**ckpt['channel_config'])
    data = dataset_from_args(saved, cfg, args.split, sample_num=args.sample_num)
    attach_estimator(data, saved.los_checkpoint, device)
    if data.manifest['index_sha256'] != ckpt['data_index_sha256']:
        raise ValueError('Dataset index differs from checkpoint; explicit cross-dataset support is not enabled')
    if not len(data):
        raise ValueError('No eligible evaluation samples')
    from multipath.common import infer_scene, method_name
    args.array = cfg.array
    args.scene_tag = args.scene_tag or infer_scene(saved.data_dir)
    args.method = args.method or method_name(saved)
    args.pipeline, args.los_source = pipeline, saved.los_source
    out = run_output_dir(args, 'test')
    start_run_log(out)
    dump_json(out/'run_args.json', {'inference': vars(args), 'effective_data_view': vars(saved), 'channel_config': cfg.to_dict()})
    model = Detector(**ckpt['model_spec']).to(device).eval(); model.load_state_dict(ckpt['model'])
    metric = Accumulator(cfg, args.delay_tol_ns, args.spatial_tol_bins)
    full_metric = Accumulator(cfg, args.delay_tol_ns, args.spatial_tol_bins) if pipeline == 'cancel' else None
    los_metric = Accumulator(cfg, args.delay_tol_ns, args.spatial_tol_bins) if pipeline == 'cancel' else None
    fitted_metric = Accumulator(cfg, args.delay_tol_ns, args.spatial_tol_bins) if args.fit_complex_gain else None
    weak_counts=Counter()
    nmse, full_nmse, residual_empty, los_errors = [], [], [], []
    loader = DataLoader(data, batch_size=args.batch_size, collate_fn=collate)
    with torch.no_grad(), (out/'predictions.jsonl').open('w') as stream:
        for image, targets in loader:
            outputs = model(image.to(device))
            predictions = top_los(outputs, cfg) if role == 'los' else decode(outputs, cfg, model.slots, model.amp, args.conf_thres, args.nms_distance, args.max_detections)
            for p, t in zip(predictions, targets):
                o = data.observation(t['index'])
                pairs = metric.update(p, t)
                record = {'id': t['meta']['id'], 'meta': t['meta'], 'prediction': serializable(p),
                          'truth_params': t['params'].tolist(), 'truth_gain_real': t['gain'].real.tolist(),
                          'truth_gain_imag': t['gain'].imag.tolist(), 'truth_los': t['los'].tolist(),
                          'scale': t['scale'], 'matched_indices': pairs.tolist()}
                weak_detail=classify_weak(p,pairs,o,cfg,args.delay_tol_ns,args.spatial_tol_bins)
                weak_counts.update(weak_detail);record['weak_path_diagnostics']=weak_detail
                final_p, final_t = p, t
                if pipeline == 'cancel':
                    lp = o['los_estimate']
                    count_los = len(lp['params'])
                    final_p = dict(params=np.concatenate([lp['params'], p['params']]),
                                   confidence=np.r_[lp['confidence'], p['confidence']],
                                   log_amp=np.r_[np.log(np.maximum(abs(lp['gain'])/t['scale'], 1e-30)), p['log_amp']],
                                   amplitude_available=p['amplitude_available'])
                    final_t = dict(t, params=o['full_params'], gain=o['full_gain'], los=o['full_los'])
                    full_pairs = full_metric.update(final_p, final_t)
                    record.update(los_estimate=serializable(lp), final_prediction=serializable(final_p),
                                  full_truth_params=o['full_params'].tolist(), full_truth_los=o['full_los'].tolist(),
                                  full_matched_indices=full_pairs.tolist())
                    los_error = response_error(o, lp['params'], cfg, lp['gain'])
                    if count_los:
                        los_p = dict(params=lp['params'], confidence=lp['confidence'],
                                     log_amp=np.log(np.maximum(abs(lp['gain'])/t['scale'], 1e-30)), amplitude_available=True)
                        los_t = dict(t, params=o['full_params'][o['full_los']], gain=o['full_gain'][o['full_los']],
                                     los=o['full_los'][o['full_los']])
                        los_metric.update(los_p, los_t)
                elif role == 'los':
                    los_error = response_error(o, p['params'], cfg)
                else:
                    los_error = None
                if los_error is not None:
                    los_errors.append(los_error)
                    record['los_response_nmse'] = los_error
                if args.fit_complex_gain:
                    fit_observed = o['full_observed'] if pipeline == 'cancel' else o['observed']
                    gain, info = fit_gains(fit_observed, final_p['params'], cfg)
                    primary_gain = gain[count_los:] if pipeline == 'cancel' else gain
                    recon = synthesize(p['params'], primary_gain, cfg)
                    relative, absolute = reconstruction_error(recon, o['clean'])
                    if relative is None:
                        residual_empty.append(absolute)
                    else:
                        nmse.append(relative)
                    record.update(fitted_gain_real=primary_gain.real.tolist(), fitted_gain_imag=primary_gain.imag.tolist(),
                                  fit_info=info, clean_csi_nmse=relative)
                    if pipeline == 'cancel':
                        full_recon = synthesize(final_p['params'], gain, cfg)
                        full_relative, _ = reconstruction_error(full_recon, o['full_clean'])
                        full_nmse.append(full_relative)
                        record.update(final_fitted_gain_real=gain.real.tolist(), final_fitted_gain_imag=gain.imag.tolist(),
                                      full_clean_csi_nmse=full_relative)
                    q = dict(final_p, log_amp=np.log(np.maximum(abs(gain)/t['scale'], 1e-30)), amplitude_available=True)
                    fitted_metric.update(q, final_t)
                stream.write(json.dumps(record, allow_nan=False)+'\n')
    report = metric.summary()
    report.update(weak_path_diagnostics=dict(weak_counts),samples=len(data), model_role=role, pipeline=pipeline, los_source=saved.los_source,
                  view_filter_counts=dict(data.counts),
                  mean_los_response_nmse=float(np.mean(los_errors)) if los_errors else None,
                  mean_clean_csi_nmse=float(np.mean(nmse)) if nmse else None,
                  mean_full_clean_csi_nmse=float(np.mean(full_nmse)) if full_nmse else None,
                  empty_residual_reconstruction_power=float(np.mean(residual_empty)) if residual_empty else None,
                  all_path_metrics=full_metric.summary() if full_metric else None,
                  los_metrics=los_metric.summary() if los_metric else None,
                  fitted_amplitude_metrics=fitted_metric.summary()['groups'] if fitted_metric else None)
    dump_json(out/'metrics.json', report)
    print(json.dumps({'samples': len(data), 'role': role, 'all': report['groups'].get('all'), 'ap': report['ap'],
                      'mean_los_response_nmse': report['mean_los_response_nmse'],
                      'mean_full_clean_csi_nmse': report['mean_full_clean_csi_nmse']}, indent=2))


def serializable(prediction):
    result = {}
    for key, value in prediction.items():
        if isinstance(value, np.ndarray) and np.iscomplexobj(value):
            result[key+'_real'], result[key+'_imag'] = value.real.tolist(), value.imag.tolist()
        else:
            result[key] = value.tolist() if isinstance(value, np.ndarray) else value
    return result


def reconstruction_error(predicted, truth):
    error = float(np.sum(abs(predicted.astype(complex)-truth)**2))
    power = float(np.sum(abs(truth.astype(complex))**2))
    return (error/power if power else None), error/truth.size


if __name__ == '__main__':
    main()
