"""Ragged numeric path shards plus lightweight JSONL index; no pickle datasets."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
from .adapters.deepmimo_v3 import iter_links
from .physics import directions
from ..common import dump_json


def assign_splits(metadata, mode='spatial', ratios=(.7, .15, .15), seed=42, gap_m=2.5):
    """Assign each source channel once; random mode deliberately does not group UEs."""
    ratios = np.asarray(ratios, dtype=float)
    if mode not in ('spatial', 'random', 'ue-random') or ratios.shape != (3,) or not np.isfinite(ratios).all() or np.any(ratios <= 0) or not np.isclose(ratios.sum(), 1., atol=1e-9, rtol=0):
        raise ValueError('Expected spatial/random/ue-random and three positive split ratios summing to 1')
    if not np.isfinite(gap_m) or gap_m < 0 or seed < 0:
        raise ValueError('Gap and seed must be nonnegative and gap finite')
    ids = [m['id'] for m in metadata]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate source channel IDs; cannot split safely')
    details = {'mode': mode, 'ratios': ratios.tolist(), 'seed': seed,
               'gap_m_effective': float(gap_m) if mode == 'spatial' else 0., 'regions': {}}
    if mode == 'ue-random':
        rng = np.random.default_rng(seed)
        for scenario in sorted({m['scenario'] for m in metadata}):
            rows = [m for m in metadata if m['scenario'] == scenario]
            users = sorted({m['user_id'] for m in rows})
            order = rng.permutation(len(users))
            a,b = int(len(users)*ratios[0]), int(len(users)*ratios[1])
            mapping = {users[i]: 'train' if j<a else ('val' if j<a+b else 'test')
                       for j,i in enumerate(order)}
            for m in rows:
                m['split'] = mapping[m['user_id']]
            details['regions'][scenario] = dict(ue_counts=dict(Counter(mapping.values())))
        details['unit'] = 'UE ID within scenario, grouped across BS and polarizations'
    elif mode == 'random':
        # Stable source ordering makes assignments independent of input traversal order.
        rows = sorted(metadata, key=lambda m: m['id'])
        order = np.random.default_rng(seed).permutation(len(rows))
        n_train, n_val = int(len(rows)*ratios[0]), int(len(rows)*ratios[1])
        for rank, index in enumerate(order):
            rows[index]['split'] = 'train' if rank < n_train else ('val' if rank < n_train+n_val else 'test')
        details['unit'] = 'source_channel_record; all scenarios pooled; no UE grouping'
    else:
        for scenario in sorted(set(m['scenario'] for m in metadata)):
            rows = [m for m in metadata if m['scenario'] == scenario]
            positions = {m['user_id']: m['rx'] for m in rows}
            xs = np.array([p[0] for p in positions.values()])
            q1, q2 = np.quantile(xs, [ratios[0], ratios[0]+ratios[1]])
            details['regions'][scenario] = {'axis': 'global_x_m', 'boundaries': [float(q1), float(q2)]}
            for m in rows:
                x = m['rx'][0]
                m['split'] = 'train' if x < q1 else ('val' if x < q2 else 'test')
                if gap_m > 0 and min(abs(x-q1), abs(x-q2)) < gap_m/2:
                    m['split'] = 'gap'
        details['unit'] = 'contiguous UE regions per scenario; all BS views share split'
    return details


def prepare(root, scenarios, bs_ids, output, shard_size=512, split_gap_m=2.5,
            split_mode='spatial', split_ratios=(.7, .15, .15), split_seed=42, path_sector='front'):
    records = (item for scenario in scenarios for item in iter_links(root, scenario, bs_ids))
    return prepare_records(records, scenarios, output, shard_size, split_gap_m,
                           split_mode, split_ratios, split_seed, path_sector=path_sector)


def prepare_records(records, scenarios, output, shard_size=512, split_gap_m=2.5,
                    split_mode='random', split_ratios=(.8, .1, .1), split_seed=42,
                    source_adapter='deepmimo_v3', extra_fields=(), path_sector='front'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    metadata, chunk, shard_id = [], [], 0

    def flush():
        nonlocal shard_id
        if not chunk:
            return
        width = max(x['raw'].shape[1] for x in chunk)
        padded = [np.pad(x['raw'], ((0, 0), (0, width-x['raw'].shape[1])), constant_values=np.nan) for x in chunk]
        offsets = np.cumsum([0]+[len(x) for x in padded], dtype=np.int64)
        name = f'paths_{shard_id:05d}.npz'
        np.savez_compressed(output/name, raw=np.concatenate(padded), offsets=offsets)
        for i, item in enumerate(chunk):
            metadata.append({k: v for k, v in item.items() if k != 'raw'} | {'shard': name, 'row': i})
        chunk.clear()
        shard_id += 1

    for item in records:
        counts['source_links'] += 1
        raw = item['raw']
        if not len(raw):
            counts['excluded_source_empty'] += 1
            continue
        if not np.isfinite(raw[:, :8]).all() or np.any(raw[:, 1] < 0):
            raise ValueError(f'Invalid source ray in {item["id"]}')
        front = directions(raw)[:, 0] >= 0
        counts['source_paths'] += len(raw)
        counts['front_paths'] += int(front.sum())
        if path_sector == 'front' and not front.any():
            counts['excluded_back_only'] += 1
            continue
        item['original_has_los'] = bool(np.any(raw[:, 7] == 1))
        item['front_has_los'] = bool(np.any(raw[front, 7] == 1))
        item['original_num_paths'] = len(raw)
        item['front_num_paths'] = int(front.sum())
        chunk.append(item)
        if len(chunk) >= shard_size:
            flush()
    flush()
    if not metadata:
        raise ValueError('No eligible front-facing links')
    splits = assign_splits(metadata, split_mode, split_ratios, split_seed, split_gap_m)
    index_path = output/'index.jsonl'
    with index_path.open('w') as f:
        for m in metadata:
            f.write(json.dumps(m)+'\n')
    manifest = {'schema_version': 2, 'source_adapter': source_adapter, 'scenarios': scenarios,
                'counts': dict(counts), 'stored_links': len(metadata), 'shards': shard_id,
                'splits': splits, 'split_counts': dict(Counter(m['split'] for m in metadata)),
                'index_sha256': hashlib.sha256(index_path.read_bytes()).hexdigest(),
                'raw_fields': ['phase_deg', 'absolute_delay_s', 'received_power_dbm', 'aoa_az_deg',
                               'aoa_zenith_deg', 'aod_az_deg', 'aod_zenith_deg', 'los']+list(extra_fields),
                'notes': 'All original rays of eligible links retained; original path IDs are row indices. Extra raw rows retained. Filtering is performed in dataset views.'}
    dump_json(output/'manifest.json', manifest)
    return manifest
