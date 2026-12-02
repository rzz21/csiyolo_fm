"""Check exported source rays and independently reconstruct static OFDM CSI."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat


def steering(azimuth, zenith, shape):
    az, ze = np.deg2rad(azimuth), np.deg2rad(zenith)
    y = np.tile(np.arange(shape[0]), shape[1])
    z = np.repeat(np.arange(shape[1]), shape[0])
    return np.exp(1j * np.pi * (y[:, None] * (np.sin(ze)*np.sin(az))[None, :]
                               + z[:, None]*np.cos(ze)[None, :]))


def validate(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    config = manifest['arguments']
    counts = {'users': 0, 'users_with_paths': 0, 'paths': 0, 'los_users': 0,
              'paths_clipped_by_ofdm': 0}
    worst = 0.
    for shard in manifest['shards']:
        source = loadmat(shard['source'])
        start = int(Path(shard['source']).stem.split('_')[-1].split('-')[0])
        with np.load(directory / shard['file'], allow_pickle=False) as d:
            mask = d['path_mask']
            np.testing.assert_array_equal(mask.sum(axis=1), d['num_paths'])
            np.testing.assert_allclose(abs(d['complex_gain'])**2, d['power_gain_linear'], rtol=1e-12)
            for i, uid in enumerate(d['user_id']):
                raw = source[shard['polarization']].ravel()[uid-start]['p'][0, 0]
                count = int(d['num_paths'][i])
                np.testing.assert_array_equal(d['raw_path_parameters'][i, :raw.shape[0], :count], raw)
                np.testing.assert_array_equal(d['rx_position_m'][i], source['rx_locs'][uid-start, :3])
                if 'channel' not in d:
                    continue
                active = d['channel_path_mask'][i]
                tx = steering(d['aod_azimuth_deg'][i, active], d['aod_zenith_deg'][i, active], config['bs_shape'])
                rx = steering(d['aoa_azimuth_deg'][i, active], d['aoa_zenith_deg'][i, active], config['ue_shape'])
                frequencies = np.array(manifest['subcarrier_indices']) * config['bandwidth_hz']/config['subcarriers']
                delay = np.exp(-2j*np.pi*d['delay_s'][i, active, None]*frequencies[None, :])
                expected = np.einsum('rp,tp,pk,p->rtk', rx, tx, delay, d['channel_complex_gain'][i, active])
                scale = np.max(abs(expected), initial=0)
                err = np.max(abs(d['channel'][i]-expected), initial=0) / max(scale, 1e-30)
                worst = max(worst, float(err))
                if err > 2e-5:
                    raise AssertionError(f'CSI mismatch: {shard["file"]} user {uid}: {err}')
            for key in counts:
                counts[key] += shard[key]
    result = dict(counts, max_relative_channel_error=worst, checks='passed')
    (directory / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    validate(parser.parse_args().directory)
