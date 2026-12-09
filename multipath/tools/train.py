"""Train only stage-one multipath detection. No localization data is required."""
import argparse
import json
import sys
import time
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multipath.paths import relocate
from multipath.common import add_data_args, config_from_args, add_output_args, run_output_dir, dump_json, set_seed, start_run_log
from multipath.data.dataset import dataset_from_args, collate
from multipath.models.detector import Detector
from multipath.models.loss import detection_loss
from multipath.inference.los import attach_estimator, top_los, response_error


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument('--model-role', choices=['all-path', 'los', 'nlos'], default=None, help='Default all-path; legacy --los-mode oracle implies nlos.')
    parser.add_argument('--los-source', choices=['oracle', 'estimated'], default=None, help='NLOS residual source; defaults oracle for NLOS training.')
    parser.add_argument('--los-checkpoint', type=str, default='', help='Frozen LOS detector for estimated residuals.')
    parser.add_argument('--init-checkpoint', type=str, default='', help='Initialize weights only, e.g. adapt an oracle NLOS model to estimated residuals.')
    add_output_args(parser)
    parser.add_argument('--device', type=str, default='auto', help='auto, cpu, cuda:0, ...')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--hidden-width', type=int, default=8)
    parser.add_argument('--slots', type=int, default=2, help='Multiple targets in one voxel use distinct slots; overflow is reported.')
    parser.add_argument('--enable-amp-pred', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--val-sample-num', type=int, default=-1)
    parser.add_argument('--resume', type=str, default='', help='Our trusted checkpoint path; output remains a new directory.')
    from multipath.clusters.config import add_cluster_args
    add_cluster_args(parser)
    args = parser.parse_args()
    from multipath.equivalent.config import configure
    configure(args,sys.argv[1:])
    if min(args.epochs, args.batch_size, args.threads, args.hidden_width, args.slots) < 1 or args.lr <= 0 or args.num_workers < 0:
        parser.error('Invalid training settings')
    args.model_role = args.model_role or ('nlos' if args.los_mode != 'direct' else 'all-path')
    if args.model_role != 'nlos' and (args.los_source or args.los_mode != 'direct'):
        parser.error('LOS cancellation applies only to --model-role nlos')
    if args.model_role == 'nlos':
        args.los_source = args.los_source or (args.los_mode if args.los_mode != 'direct' else 'oracle')
        args.los_mode = args.los_source
        if args.los_source == 'estimated' and not args.los_checkpoint:
            parser.error('--los-source estimated requires --los-checkpoint')
    if args.model_role == 'los':
        args.slots, args.enable_amp_pred = 1, False
    if args.resume and args.init_checkpoint:
        parser.error('Choose resume or weights-only initialization')
    if args.los_mode == 'estimated' and args.num_workers:
        parser.error('Estimated residual generation currently uses --num-workers 0')
    return args


def run_epoch(model, loader, cfg, device, optimizer=None):
    model.train(optimizer is not None)
    totals = {}; batches = 0; response_errors = []
    with torch.set_grad_enabled(optimizer is not None):
        for image, target in loader:
            image = image.to(device)
            outputs = model(image)
            loss, metrics = detection_loss(outputs, target, cfg.grid_shape, model.amp)
            if optimizer is None and model.single_scale:
                for prediction, t in zip(top_los(outputs, cfg), target):
                    o = loader.dataset.observation(t['index'])
                    response_errors.append(response_error(o, prediction['params'], cfg))
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
                optimizer.step()
            for k, v in metrics.items():
                totals[k] = totals.get(k, 0)+v
            batches += 1
    if not batches:
        raise ValueError('Empty loader: check split and dataset-view filters')
    result = {k: v if k in ('overflow_targets_across_scales', 'positive_slots') else v/batches for k,v in totals.items()}
    if response_errors:
        result['los_response_nmse'] = float(np.mean(response_errors))
    return result


def run_training(args):
    if args.cluster_mode:
        from multipath.clusters.engine import run_training
        return run_training(args)
    set_seed(args.seed, args.threads)
    cfg = config_from_args(args)
    if any(n < 8 or n % 4 for n in cfg.grid_shape):
        raise ValueError('Detector axes must be >=8 and divisible by 4')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    train = dataset_from_args(args, cfg, 'train')
    val = dataset_from_args(args, cfg, 'val', sample_num=args.val_sample_num)
    attach_estimator(train, args.los_checkpoint, device)
    if train.los_estimator is not None:
        val.los_estimator = train.los_estimator
    if not len(train) or not len(val):
        raise ValueError(f'Empty split: train={len(train)}, val={len(val)}')
    if getattr(args,'managed_run',False):
        out=Path(args.run_dir);out.mkdir(parents=True,exist_ok=True)
    else:
        out = run_output_dir(args, 'train')
        start_run_log(out)
    dump_json(out/'run_args.json', vars(args))
    dump_json(out/'data_summary.json', {'train': dict(train.counts), 'val': dict(val.counts),
                                      'index_sha256': train.manifest['index_sha256'], 'config': cfg.to_dict()})
    generator = torch.Generator().manual_seed(args.seed)
    tl = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator,
                    num_workers=args.num_workers, collate_fn=collate)
    vl = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate)
    model = Detector(len(cfg.grid_shape), args.hidden_width, args.slots, args.enable_amp_pred, single_scale=args.model_role == 'los').to(device)
    if args.init_checkpoint:
        initial = relocate(torch.load(args.init_checkpoint, map_location='cpu', weights_only=False))
        if initial['channel_config'] != cfg.to_dict() or initial['data_index_sha256'] != train.manifest['index_sha256']:
            raise ValueError('Initialization checkpoint must match physical configuration and data split')
        model.load_state_dict(initial['model'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start, best = 0, float('inf')
    if args.resume:
        checkpoint = relocate(torch.load(args.resume, map_location=device, weights_only=False))
        if checkpoint['model_spec'] != model.spec or checkpoint['channel_config'] != cfg.to_dict():
            raise ValueError('Resume model or physical configuration mismatch')
        for key in ['power_threshold_db','max_paths','separable_only','los_mode','noise_snr_db','seed','model_role','los_checkpoint']:
            if checkpoint['args'].get(key) != getattr(args,key):
                raise ValueError(f'Resume data-view mismatch: {key}')
        if checkpoint['data_index_sha256'] != train.manifest['index_sha256']:
            raise ValueError('Resume dataset mismatch')
        model.load_state_dict(checkpoint['model']); optimizer.load_state_dict(checkpoint['optimizer'])
        if 'shuffle_rng' in checkpoint:
            generator.set_state(checkpoint['shuffle_rng'].cpu())
            torch.set_rng_state(checkpoint['torch_rng'].cpu())
            if device.type == 'cuda' and checkpoint.get('cuda_rng') is not None:
                torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint['cuda_rng']])
        start, best = checkpoint['epoch']+1, checkpoint['best_val_loss']
        if start >= args.epochs:
            raise ValueError('--epochs must exceed checkpoint completed epoch count')
    print(f'device={device} train={len(train)} val={len(val)} grid={cfg.grid_shape} parameters={sum(p.numel() for p in model.parameters())}', flush=True)
    if getattr(args,'resume_run',False):
        from multipath.resume import trim_history
        trim_history(out/'history.jsonl',start)
    with (out/'history.jsonl').open('a' if getattr(args,'resume_run',False) else 'w') as log:
        for epoch in range(start, args.epochs):
            before = time.time(); train.epoch = epoch
            train_metrics = run_epoch(model, tl, cfg, device, optimizer)
            val_metrics = run_epoch(model, vl, cfg, device)
            row = {'epoch': epoch, 'seconds': time.time()-before, 'train': train_metrics, 'val': val_metrics}
            log.write(json.dumps(row)+'\n'); log.flush(); print(json.dumps(row), flush=True)
            if getattr(args,'lr_schedule','constant')=='cosine':
                import math
                for group in optimizer.param_groups:group['lr']=args.lr*(.1+.9*(1+math.cos(math.pi*(epoch+1)/args.epochs))/2)
            improved = val_metrics['loss'] < best
            best = min(best, val_metrics['loss'])
            state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'model_spec': model.spec,
                     'channel_config': cfg.to_dict(), 'args': vars(args), 'epoch': epoch, 'best_val_loss': best,
                     'data_index_sha256': train.manifest['index_sha256'], 'shuffle_rng': generator.get_state(),
                     'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
            torch.save(state, out/'last.pt')
            if improved:
                torch.save(state, out/'best.pt')
    if not (out/'best.pt').exists():
        # Resumed run may not beat the previous best; last remains a valid current-run model.
        print('No new best checkpoint in resumed run; use last.pt or the previous best checkpoint.')


def main():
    run_training(parse_args())


if __name__ == '__main__':
    main()
