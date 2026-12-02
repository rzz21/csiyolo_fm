"""Run direct, oracle and estimated-cancellation training/evaluation with one directory per experiment."""
import argparse
import subprocess
import sys
from pathlib import Path
import torch
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multipath.common import ROOT, add_output_args, run_output_dir, dump_json, optional_float, infer_scene


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arrays', nargs='+', choices=['ula', 'upa'], default=['ula', 'upa'])
    parser.add_argument('--upa-shape', type=int, nargs=2, default=[32, 32], metavar=('NY', 'NZ'), help='UPA dimensions shared by all UPA models in this run.')
    parser.add_argument('--data-dir', type=str, default=str(ROOT/'outputs/data/city18_random'))
    parser.add_argument('--epochs', type=int, default=100, help='Epochs for each of direct, LOS, oracle NLOS and estimated NLOS fine-tuning.')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--hidden-width', type=int, default=8)
    parser.add_argument('--slots', type=int, default=2)
    parser.add_argument('--power-threshold-db', type=optional_float, default=20.)
    parser.add_argument('--sample-num', type=int, default=-1, help='Training samples per model; -1 uses the full eligible train split.')
    parser.add_argument('--val-sample-num', type=int, default=-1)
    parser.add_argument('--test-sample-num', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=42)
    add_output_args(parser, include_method=False)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this environment; this GPU run has not started.')
    args.scene_tag = args.scene_tag or infer_scene(args.data_dir)
    runs = []

    def launch(tool, array, label, arguments, training):
        child = SimpleNamespace(output_dir=args.output_dir, scene_tag=args.scene_tag,
                                array=array, method=label, run_id=args.run_id)
        out = run_output_dir(child, 'train' if training else 'test', create=False)
        command = [sys.executable, str(ROOT/'tools'/tool), '--output-dir', args.output_dir,
                   '--scene-tag', args.scene_tag, '--method', label, '--run-id', child.run_id, *arguments]
        print(f'\nRunning {array}/{label}: {out}', flush=True)
        code = subprocess.call(command)
        runs.append({'tool': tool, 'array': array, 'method': label, 'directory': str(out),
                     'command': command, 'exit_code': code})
        if out.exists():
            dump_json(out/'workflow_args.json', vars(args))
            dump_json(out/'command.json', runs[-1])
        if code:
            raise subprocess.CalledProcessError(code, command)
        return out

    for array in dict.fromkeys(args.arrays):
        base = ['--array', array, '--data-dir', args.data_dir, '--epochs', str(args.epochs),
                '--device', args.device, '--batch-size', str(args.batch_size), '--hidden-width', str(args.hidden_width),
                '--slots', str(args.slots), '--power-threshold-db', str(args.power_threshold_db),
                '--sample-num', str(args.sample_num), '--val-sample-num', str(args.val_sample_num),
                '--seed', str(args.seed), '--bandwidth-hz', '102400000', '--num-workers', '0']
        if array == 'upa':
            base += ['--bs-shape', *map(str, args.upa_shape)]
        direct = launch('train.py', array, 'direct', base+['--model-role', 'all-path'], True)
        los = launch('train.py', array, 'los', base+['--model-role', 'los'], True)
        oracle = launch('train.py', array, 'oracle', base+['--model-role', 'nlos', '--los-source', 'oracle'], True)
        cancel = launch('train.py', array, 'cancel', base+['--model-role', 'nlos', '--los-source', 'estimated',
                        '--los-checkpoint', str(los/'best.pt'), '--init-checkpoint', str(oracle/'best.pt')], True)
        for label, checkpoint, extra in [
            ('direct', direct, []), ('los', los, []),
            ('oracle', oracle, ['--pipeline', 'cancel', '--los-source', 'oracle']),
            ('cancel_before', oracle, ['--pipeline', 'cancel', '--los-source', 'estimated', '--los-checkpoint', str(los/'best.pt')]),
            ('cancel', cancel, ['--pipeline', 'cancel', '--los-source', 'estimated', '--los-checkpoint', str(los/'best.pt')]),
        ]:
            launch('infer.py', array, label, ['--checkpoint', str(checkpoint/'best.pt'), '--device', args.device,
                   '--batch-size', str(args.batch_size), '--sample-num', str(args.test_sample_num), *extra], False)
    print('\nCompleted experiments:')
    for run in runs:
        print(run['directory'])


if __name__ == '__main__':
    main()
