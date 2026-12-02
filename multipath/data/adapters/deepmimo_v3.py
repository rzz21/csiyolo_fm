"""Static v3 MAT reader. Streaming by source file; no external downloads."""
from pathlib import Path
import re
import numpy as np
from scipy.io import loadmat


def iter_links(root, scenario, bs_ids):
    folder = Path(root)/scenario
    meta = loadmat(folder/'params.mat')
    carrier = float(meta['carrier_freq'].item())
    tx_power = float(meta['transmit_power'].item())
    for bs in bs_ids:
        files = []
        for f in folder.glob(f'BS{bs}_UE_*.mat'):
            match = re.fullmatch(r'BS\d+_UE_(\d+)-(\d+)\.mat', f.name)
            if match:
                files.append((int(match[1]), int(match[2]), f))
        if not files:
            raise FileNotFoundError(f'No UE files for BS{bs} in {folder}')
        files.sort()
        if any(a[1] > b[0] for a, b in zip(files, files[1:])):
            raise ValueError('Overlapping source user ID ranges')
        for start, end, f in files:
            data = loadmat(f)
            tx = data.get('tx_loc')
            if tx is None:
                tx = loadmat(folder/f'BS{bs}_BS.mat')['rx_locs'][bs-1, :3]
            keys = [k for k in ('channels', 'channels_VV', 'channels_VH', 'channels_HH', 'channels_HV') if k in data]
            if not keys:
                raise ValueError(f'No channel cells in {f}')
            for key in keys:
                if data[key].size != end-start:
                    raise ValueError(f'Filename/data user count mismatch in {f}')
                for index, cell in enumerate(data[key].ravel()):
                    raw = np.asarray(cell['p'][0, 0], dtype=np.float64).T.copy()
                    if raw.ndim != 2 or raw.shape[1] < 8:
                        raise ValueError(f'Unsupported v3 path fields: {f}')
                    yield {'id': f'{scenario}/bs{bs}/{key}/ue{start+index}',
                           'user_id': start+index, 'scenario': scenario, 'bs': bs, 'polarization': key,
                           'source': str(f.resolve()), 'rx': data['rx_locs'][index, :3].tolist(),
                           'tx': np.asarray(tx).ravel()[:3].tolist(), 'carrier_hz': carrier,
                           'tx_power_dbm': tx_power, 'pathloss_db': float(data['rx_locs'][index, 4]),
                           'distance_m': float(data['rx_locs'][index, 3]), 'raw': raw}
