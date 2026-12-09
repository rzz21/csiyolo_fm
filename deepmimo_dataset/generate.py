"""Export static DeepMIMO v3 MAT rays and official OFDM channels as numeric NPZ shards."""
import argparse
import sys
import copy
import json
import re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from multipath.paths import scenario_root
from importlib.metadata import version

import numpy as np
from scipy.io import loadmat
import DeepMIMOv3
from DeepMIMOv3.construct_deepmimo import generate_MIMO_channel

FIELDS = ['phase_deg', 'delay_s', 'received_power_dbm', 'aoa_azimuth_deg',
          'aoa_zenith_deg', 'aod_azimuth_deg', 'aod_zenith_deg', 'path_los',
          'doppler_velocity_m_s', 'doppler_acceleration_m_s2']
OFFICIAL = {'phase': 'phase_deg', 'ToA': 'delay_s', 'DoA_phi': 'aoa_azimuth_deg',
            'DoA_theta': 'aoa_zenith_deg', 'DoD_phi': 'aod_azimuth_deg',
            'DoD_theta': 'aod_zenith_deg', 'LoS': 'path_los'}


def pack(rays, rx, tx, ids, tx_power_dbm, args):
    """Retain every source ray; padding is distinguished by path_mask."""
    counts = np.array([r.shape[1] for r in rays], dtype=np.int32)
    n, width = len(rays), int(counts.max(initial=0))
    rows = max(r.shape[0] for r in rays)
    raw = np.full((n, rows, width), np.nan, dtype=np.float64)
    for i, r in enumerate(rays):
        raw[i, :r.shape[0], :r.shape[1]] = r
    mask = np.arange(width)[None, :] < counts[:, None]
    out = {'raw_path_parameters': raw, 'path_mask': mask, 'num_paths': counts,
           'user_id': ids, 'rx_position_m': rx[:, :3], 'tx_position_m': tx[:3],
           'distance_m': rx[:, 3], 'pathloss_db': rx[:, 4]}
    for j in range(rows):
        out[FIELDS[j] if j < len(FIELDS) else f'raw_row_{j}'] = raw[:, j, :]
    # Matches v3 load_variables: 10 ** ((received_dBm - transmit_dBm) / 10).
    power = np.where(mask, 10 ** ((out['received_power_dbm'] - tx_power_dbm) / 10), 0)
    out['power_gain_linear'] = power
    out['amplitude_gain'] = np.sqrt(power)
    out['phase_rad'] = np.deg2rad(out['phase_deg'])
    out['complex_gain'] = np.where(mask, np.sqrt(power) * np.exp(1j * out['phase_rad']), 0)
    out['aoa_elevation_deg'] = 90 - out['aoa_zenith_deg']
    out['aod_elevation_deg'] = 90 - out['aod_zenith_deg']
    out['excess_delay_geometric_s'] = out['delay_s'] - out['distance_m'][:, None] / 299792458.
    first = np.array([r[1].min() if r.shape[1] else np.nan for r in rays])
    out['excess_delay_first_arrival_s'] = out['delay_s'] - first[:, None]
    active = mask & (out['delay_s'] * args.bandwidth_hz < args.subcarriers)
    out['channel_path_mask'] = active
    out['channel_complex_gain'] = np.where(active, out['complex_gain'] / np.sqrt(args.subcarriers), 0)
    out['has_los'] = np.any(mask & (out['path_los'] == 1), axis=1)
    if not args.paths_only:
        p = DeepMIMOv3.default_params()
        p['num_paths'] = max(width, 1)
        p['enable_BS2BS'] = False
        p['OFDM'].update(subcarriers=args.subcarriers,
                         selected_subcarriers=np.arange(args.selected_subcarriers),
                         bandwidth=args.bandwidth_hz / 1e9)
        bs, ue = copy.deepcopy(p['bs_antenna']), copy.deepcopy(p['ue_antenna'])
        bs['shape'] = np.array(args.bs_shape)
        ue['shape'] = np.array(args.ue_shape)
        ue['rotation'] = np.zeros((n, 3))
        paths = []
        for i, count in enumerate(counts):
            d = {k: out[v][i, :count].copy() for k, v in OFFICIAL.items()}
            d.update(num_paths=int(count), power=power[i, :count].copy())
            paths.append(d)
        # The official generator mutates its input. All arrays above are copies.
        out['channel'], out['channel_los_status'] = generate_MIMO_channel(paths, p, bs, ue)
        if not np.isfinite(out['channel']).all():
            raise ValueError('Nonfinite channel')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario-root', type=Path, default=scenario_root())
    parser.add_argument('--scenario', default='city_18_denver')
    parser.add_argument('--bs', type=int, nargs='+', default=[1])
    parser.add_argument('--max-users', type=int, default=256, help='Uniformly spaced source users; 0 selects all')
    parser.add_argument('--chunk-size', type=int, default=128)
    parser.add_argument('--bs-shape', type=int, nargs=2, default=[64, 1])
    parser.add_argument('--ue-shape', type=int, nargs=2, default=[1, 1])
    parser.add_argument('--subcarriers', type=int, default=1024)
    parser.add_argument('--selected-subcarriers', type=int, default=64)
    parser.add_argument('--bandwidth-hz', type=float, default=102.4e6)
    parser.add_argument('--paths-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True, help='New directory (never overwrites a run)')
    args = parser.parse_args()
    if (args.max_users < 0 or args.chunk_size < 1 or args.bandwidth_hz <= 0
            or not np.isfinite(args.bandwidth_hz) or min(args.bs_shape + args.ue_shape) < 1
            or not 1 <= args.selected_subcarriers <= args.subcarriers):
        parser.error('Invalid sampling, antenna or OFDM parameters')
    scenario = args.scenario_root / args.scenario
    meta = {k: v.tolist() for k, v in loadmat(scenario / 'params.mat').items() if not k.startswith('_')}
    tx_power = float(np.asarray(meta['transmit_power']).item())
    sources = []
    for bs in sorted(set(args.bs)):
        files = []
        for f in scenario.glob(f'BS{bs}_UE_*.mat'):
            m = re.fullmatch(r'BS\d+_UE_(\d+)-(\d+)\.mat', f.name)
            if m:
                files.append((int(m[1]), int(m[2]), f))
        files.sort()
        if not files:
            raise FileNotFoundError(f'No BS{bs} UE files in {scenario}')
        if any(b[0] < a[1] for a, b in zip(files, files[1:])):
            raise ValueError('Overlapping source user ranges')
        ids = np.concatenate([np.arange(start, end) for start, end, _ in files])
        if args.max_users and len(ids) > args.max_users:
            ids = ids[np.linspace(0, len(ids)-1, args.max_users, dtype=int)]
        sources.append((bs, files, ids))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'schema_version': 1, 'deepmimo_version': version('DeepMIMOv3'),
                'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'scenario_parameters': meta, 'raw_row_names': FIELDS,
                'channel_axes': ['user', 'rx_antenna', 'tx_antenna', 'subcarrier'],
                'array_spacing_wavelengths': 0.5, 'array_rotation_deg': [0, 0, 0],
                'subcarrier_indices': list(range(args.selected_subcarriers)),
                'notes': 'All source paths retained. No scatter coordinates inferred. Doppler disabled for static CSI.',
                'shards': []}
    for bs, files, ids in sources:
        for start, end, source in files:
            selected = ids[(ids >= start) & (ids < end)]
            if not len(selected):
                continue
            data = loadmat(source)
            tx = data.get('tx_loc')
            if tx is None:
                tx = loadmat(scenario / f'BS{bs}_BS.mat')['rx_locs'][bs-1, :3]
            tx = np.asarray(tx).ravel()
            keys = [k for k in ('channels', 'channels_VV', 'channels_VH', 'channels_HH', 'channels_HV') if k in data]
            if not keys:
                raise ValueError(f'No channel arrays in {source}')
            for key in keys:
                if data[key].size != end-start:
                    raise ValueError(f'Filename range disagrees with data: {source}')
                cells = data[key].ravel()
                for offset in range(0, len(selected), args.chunk_size):
                    batch = selected[offset:offset+args.chunk_size]
                    rays = [np.asarray(cells[i-start]['p'][0, 0], dtype=np.float64) for i in batch]
                    if any(r.ndim != 2 or r.shape[0] < 8 for r in rays):
                        raise ValueError('Expected >=8 rows of v3 path parameters')
                    out = pack(rays, data['rx_locs'][batch-start], tx, batch, tx_power, args)
                    name = f'bs{bs}_{key}_{batch[0]:07d}_{batch[-1]:07d}.npz'
                    np.savez_compressed(args.output / name, **out)
                    record = {'file': name, 'source': str(source), 'bs': bs, 'polarization': key,
                              'users': len(batch), 'paths': int(out['num_paths'].sum()),
                              'max_paths': int(out['num_paths'].max(initial=0)),
                              'users_with_paths': int((out['num_paths'] > 0).sum()),
                              'los_users': int(out['has_los'].sum()),
                              'paths_clipped_by_ofdm': int((out['path_mask'] & ~out['channel_path_mask']).sum())}
                    manifest['shards'].append(record)
                    print(json.dumps(record), flush=True)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Saved {len(manifest["shards"])} shards to {args.output}')


if __name__ == '__main__':
    main()
