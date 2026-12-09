"""Shared CLI conventions, reproducibility and strict JSON output."""
from .paths import output_root, relocate
import argparse
import hashlib
import json
from pathlib import Path
import random
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np

ROOT = Path(__file__).resolve().parent


def optional_float(value):
    return None if str(value).lower() in ('none', 'off') else float(value)


def dump_json(path, obj):
    def convert(v):
        if isinstance(v, (Path, np.generic)):
            return str(v) if isinstance(v, Path) else v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        raise TypeError(type(v).__name__)
    Path(path).write_text(json.dumps(obj, indent=2, default=convert, allow_nan=False) + '\n')


def stable_seed(key, seed):
    return int.from_bytes(hashlib.sha256(f'{seed}:{key}'.encode()).digest()[:4], 'little')


def set_seed(seed, threads=2):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


def add_output_args(parser, include_method=True):
    parser.add_argument('--output-dir', type=str, default=str(output_root()), help='Root: CATEGORY/SCENE/ARRAY/METHOD/TIMESTAMP.')
    parser.add_argument('--scene-tag', type=str, default=None, help='Dataset name; inferred from its manifest, e.g. deepmimov3_city18.')
    if include_method:
        parser.add_argument('--method', type=str, default=None, help='Method folder; inferred as direct/los/oracle/cancel unless specified.')
    parser.add_argument('--run-id', type=str, default=None, help='YYYYMMDD_HHMMSS in Asia/Shanghai; default: each invocation gets its own timestamp.')


def scene_tag(source, scenarios):
    import re
    names = []
    for name in scenarios:
        match = re.match(r'city_(\d+)(?:_|$)', name)
        names.append('city'+match[1] if match else name)
    prefix = {'deepmimo_v3': 'deepmimov3', 'sionna_rt': 'sionna'}.get(source, source)
    return prefix+'_'+'_'.join(names)


def infer_scene(data_dir):
    manifest = json.loads((Path(data_dir)/'manifest.json').read_text())
    return scene_tag(manifest['source_adapter'], manifest['scenarios'])


def method_name(args):
    role = getattr(args, 'model_role', None)
    mode = getattr(args, 'los_source', None) or getattr(args, 'los_mode', 'direct')
    if role == 'los':
        return 'los'
    return {'estimated': 'cancel', 'oracle': 'oracle'}.get(mode, 'direct')


def run_output_dir(args, category, create=True):
    import re
    args.scene_tag = getattr(args, 'scene_tag', None) or (
        infer_scene(args.data_dir) if getattr(args, 'data_dir', '') else
        scene_tag('deepmimo_v3', getattr(args, 'scenario', ['city_18_denver'])))
    args.method = getattr(args, 'method', None) or ('paths' if category == 'data' else method_name(args))
    components = [category, args.scene_tag]
    if category != 'data':
        components.append(args.array)
    components.append(args.method)
    if any(not re.fullmatch(r'[A-Za-z0-9_.-]+', part) or part in ('.', '..') for part in components):
        raise ValueError('Scene/array/method must be single directory names')
    parent = Path(args.output_dir).resolve().joinpath(*components)
    explicit = args.run_id is not None
    stamp = datetime.now(ZoneInfo('Asia/Shanghai'))
    args.run_id = args.run_id or stamp.strftime('%Y%m%d_%H%M%S')
    if not re.fullmatch(r'\d{8}_\d{6}', args.run_id):
        raise ValueError('--run-id must have format YYYYMMDD_HHMMSS')
    path = parent/args.run_id
    while not explicit and path.exists():
        stamp += timedelta(seconds=1)
        args.run_id = stamp.strftime('%Y%m%d_%H%M%S')
        path = parent/args.run_id
    if create:
        path.mkdir(parents=True, exist_ok=False)
    args.run_dir = str(path)
    print(f'output_dir={path}', flush=True)
    return path


def start_run_log(path):
    """Keep standalone entrypoint console output beside its JSON/checkpoints."""
    import atexit
    import sys
    stream = (Path(path)/'run.log').open('a', buffering=1)
    class Tee:
        def __init__(self, terminal):
            self.terminal = terminal
        def write(self, value):
            self.terminal.write(value)
            stream.write(value)
        def flush(self):
            self.terminal.flush()
            stream.flush()
    old = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Tee(old[0]), Tee(old[1])
    def close():
        sys.stdout, sys.stderr = old
        stream.close()
    atexit.register(close)
    print(f'output_dir={path}', flush=True)


def add_data_args(parser):
    parser.add_argument('--data-dir', type=str, default=str(output_root() / 'data/city18_spatial'), help='Prepared path-shard directory.')
    parser.add_argument('--array', type=str, default='ula', choices=['ula', 'upa'])
    parser.add_argument('--bs-shape', type=int, nargs=2, default=None, help='Horizontal y, vertical z element counts; defaults ULA 64 1 / UPA 8 8.')
    parser.add_argument('--bandwidth-hz', type=float, default=102.4e6)
    parser.add_argument('--n-sc', type=int, default=1024)
    parser.add_argument('--n-delay', type=int, default=128, help='Retain delay bins starting at zero; no LOS removal by cropping.')
    parser.add_argument('--power-threshold-db', type=optional_float, default=20., help='Keep paths within this dB of strongest front path; none keeps all.')
    parser.add_argument('--delay-window-policy',choices=['input','target'],default='input',help='Reject channels with out-of-window input rays or only target rays.')
    parser.add_argument('--path-sector', choices=['front','all'], default='front')
    parser.add_argument('--input-power-threshold-db', type=lambda x: 'inherit' if x == 'inherit' else optional_float(x), default='inherit', help='none retains all input rays; omitted inherits power-threshold-db.')
    parser.add_argument('--target-power-threshold-db', type=lambda x: 'inherit' if x == 'inherit' else optional_float(x), default='inherit', help='Target threshold relative to strongest sector ray, before LOS removal; omitted inherits legacy threshold.')
    parser.add_argument('--max-paths', type=int, default=0, help='Exclude links with more retained paths; 0 means unlimited, never truncate labels only.')
    parser.add_argument('--separable-only', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--los-mode', type=str, default='direct', choices=['direct', 'oracle', 'estimated'], help='Oracle removes true complex LOS; pre-removal group/noise/scale are unchanged.')
    parser.add_argument('--noise-snr-db', type=optional_float, default=None, help='AWGN SNR relative to full selected clean CSI; none means no noise.')
    parser.add_argument('--sample-num', type=int, default=-1, help='Deterministic subset size per split; -1 uses all.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--task', type=str, default='stage1', choices=['stage1'], help='Independent detection; no scatter localization is invoked.')


def config_from_args(args):
    from .data.physics import ChannelConfig
    shape = tuple(args.bs_shape or ([64, 1] if args.array == 'ula' else [8, 8]))
    return ChannelConfig(args.array, shape, args.bandwidth_hz, args.n_sc, args.n_delay)
