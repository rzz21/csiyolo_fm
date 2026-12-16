"""On-demand CSI generation, bounded feature cache, stable paired noise and target identity."""
from collections import Counter, OrderedDict
from multipath.paths import relocate
import json
from pathlib import Path
import numpy as np
import torch
from .physics import directions, gains, parameters, synthesize, angle_delay, separation, to_grid
from ..common import stable_seed


class PathDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, config, split='train', power_threshold_db=20., max_paths=0,
                 separable_only=False, los_mode='direct', noise_snr_db=None, sample_num=-1,
                 seed=42, cache_size=32, model_role=None, path_sector='front', input_power_threshold_db='inherit', target_power_threshold_db='inherit', disk_cache=False, delay_window_policy='input'):
        if power_threshold_db is not None and (not np.isfinite(power_threshold_db) or power_threshold_db < 0):
            raise ValueError('Power threshold must be nonnegative or none')
        if max_paths < 0 or sample_num == 0 or sample_num < -1 or los_mode not in ('direct', 'oracle', 'estimated'):
            raise ValueError('Invalid dataset view')
        if noise_snr_db is not None and not np.isfinite(noise_snr_db):
            raise ValueError('SNR must be finite or none')
        input_limit = power_threshold_db if input_power_threshold_db == 'inherit' else input_power_threshold_db
        target_limit = power_threshold_db if target_power_threshold_db == 'inherit' else target_power_threshold_db
        for limit in [input_limit, target_limit]:
            if limit is not None and (not np.isfinite(limit) or limit < 0): raise ValueError('Invalid path power threshold')
        if path_sector not in ('front','all'): raise ValueError('Invalid sector')
        if input_limit is not None and (target_limit is None or target_limit > input_limit):
            raise ValueError('Target power range must be contained in input power range')
        self.path_sector = path_sector
        self.root, self.config = Path(data_dir), config
        self.seed, self.mode, self.snr, self.cache_size = seed, los_mode, noise_snr_db, cache_size
        self.role = model_role or ('nlos' if los_mode != 'direct' else 'all-path')
        self.los_estimator = None
        self.epoch = 0
        self.cache, self.shards = OrderedDict(), OrderedDict()
        self.rows, self.counts = [], Counter()
        row_stream = None
        if disk_cache:
            import tempfile
            folder = self.root/'views';folder.mkdir(exist_ok=True)
            row_stream = tempfile.NamedTemporaryFile(mode='w',suffix='.jsonl',dir=folder,delete=False)
        self.manifest = json.loads((self.root/'manifest.json').read_text())
        with (self.root/'index.jsonl').open() as f:
            for line in f:
                m = json.loads(line)
                if (split != 'all' and m['split'] != split) or (split == 'all' and m['split'] == 'gap'):
                    continue
                self.counts['before_view'] += 1
                raw = self.read_raw(m)
                sector = np.arange(len(raw)) if path_sector == 'all' else np.flatnonzero(directions(raw)[:, 0] >= 0)
                if not len(sector):
                    self.counts['excluded_empty_sector'] += 1
                    continue
                peak = raw[sector,2].max()
                input_ids = sector if input_limit is None else sector[raw[sector,2] >= peak-input_limit]
                ids = sector if target_limit is None else sector[raw[sector,2] >= peak-target_limit]
                if max_paths and len(ids) > max_paths:
                    self.counts['excluded_path_count'] += 1
                    continue
                p = parameters(raw[ids], config)
                window_ids = input_ids if delay_window_policy == 'input' else ids
                if delay_window_policy == 'target' and self.role == 'los':
                    window_ids = ids[raw[ids,7] == 1]
                if np.any(raw[window_ids, 1]*config.bandwidth_hz >= config.n_delay):
                    self.counts['excluded_delay_window'] += 1
                    continue
                self.counts['retained_outside_input_paths'] += int(np.sum(raw[input_ids,1]*config.bandwidth_hz >= config.n_delay))
                sep = separation(p, config)
                if separable_only and sep['near_pairs']:
                    self.counts['excluded_near_pairs'] += 1
                    continue
                m.update(selected_ids=ids.tolist(), input_ids=input_ids.tolist(), effective_has_los=bool(np.any(raw[input_ids, 7] == 1)),
                         num_paths=len(ids), **sep)
                if self.role == 'los' and not m['effective_has_los']:
                    self.counts['excluded_no_los'] += 1
                    continue
                if row_stream: row_stream.write(json.dumps(m)+'\n')
                else: self.rows.append(m)
        if row_stream:
            row_stream.close()
            from .disk_cache import JsonRows
            self.rows = JsonRows(row_stream.name)
        if sample_num > 0 and len(self.rows) > sample_num:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(len(self.rows), sample_num, replace=False))
            self.rows = [self.rows[i] for i in indices]
        self.counts['selected'] = len(self.rows)
        self.shards.clear()

    def read_raw(self, meta):
        name = meta['shard']
        if name not in self.shards:
            with np.load(self.root/name, allow_pickle=False) as d:
                self.shards[name] = (d['raw'], d['offsets'])
            if len(self.shards) > 2:
                self.shards.popitem(last=False)
        self.shards.move_to_end(name)
        raw, offsets = self.shards[name]
        row = meta['row']
        return raw[offsets[row]:offsets[row+1]]

    def view(self, index):
        m = self.rows[index]
        raw = self.read_raw(m)[m['selected_ids']]
        return m, parameters(raw, self.config), gains(raw, m['tx_power_dbm']), raw[:, 7] == 1

    def observation(self, index):
        m, target_params, target_gain, target_los = self.view(index)
        raw = self.read_raw(m)[m['input_ids']]
        params, g, los = parameters(raw,self.config), gains(raw,m['tx_power_dbm']), raw[:,7] == 1
        target_mask = np.isin(m['input_ids'],m['selected_ids'])
        full = synthesize(params, g, self.config, allow_delay_alias=True)
        full_power = float(np.mean(np.abs(full.astype(np.complex128))**2))
        scale = max(np.sqrt(full_power), 1e-30)
        noise = np.zeros_like(full)
        if self.snr is not None:
            rng = np.random.default_rng(stable_seed(m['id'], self.seed+self.epoch*1000003))
            std = np.sqrt(full_power/(10**(self.snr/10))/2)
            noise = (std*(rng.standard_normal(full.shape)+1j*rng.standard_normal(full.shape))).astype(np.complex64)
        full_observed = full+noise
        if self.snr is not None:
            scale = max(np.sqrt(np.mean(np.abs(full_observed.astype(np.complex128))**2)), 1e-30)
        true_los = synthesize(params[los], g[los], self.config, allow_delay_alias=True)
        estimate = None
        if self.role == 'los':
            keep = los
            clean, observed = true_los, full_observed
        elif self.role == 'nlos':
            keep = ~los
            clean = synthesize(params[keep], g[keep], self.config, allow_delay_alias=True)
            if self.mode == 'estimated' and los.any():
                estimate = self.los_estimator(full_observed, scale)
                removed = synthesize(estimate['params'], estimate['gain'], self.config)
            else:
                removed = true_los
                estimate = {'params': params[los], 'gain': g[los], 'confidence': np.ones(int(los.sum()))}
            observed = full_observed-removed
        else:
            keep = np.ones(len(g), bool)
            clean, observed = full, full_observed
        auxiliary_params = params[keep & ~target_mask]
        input_params = params[keep]
        keep = keep & target_mask
        return {'auxiliary_params': auxiliary_params, 'input_params': input_params, 'meta': m, 'params': params[keep], 'gain': g[keep], 'los': los[keep], 'scale': scale,
                'clean': clean, 'full_clean': full, 'noise': noise, 'observed': observed,
                'full_observed': full_observed, 'true_los': true_los, 'los_estimate': estimate,
                'full_params': target_params, 'full_gain': target_gain, 'full_los': target_los, 'input_full_params': params, 'input_full_gain': g, 'input_full_los': los}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        key = (index, self.epoch if self.snr is not None else 0)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        o = self.observation(index)
        ad = angle_delay(o['observed']/o['scale'], self.config)
        image = torch.from_numpy(np.stack([ad.real, ad.imag]).astype(np.float32))
        target = {'coord': torch.from_numpy(to_grid(o['params'], self.config).astype(np.float32)),
                  'log_amp': torch.from_numpy(np.log(np.maximum(abs(o['gain'])/o['scale'], 1e-30)).astype(np.float32)),
                  'params': o['params'], 'gain': o['gain'], 'los': o['los'], 'meta': o['meta'],
                  'scale': o['scale'], 'reference_amplitude': float(abs(o['full_gain']).max()), 'index': index}
        value = (image, target)
        if self.cache_size:
            self.cache[key] = value
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return value


def collate(batch):
    return torch.stack([x[0] for x in batch]), [x[1] for x in batch]


def dataset_from_args(args, config, split, sample_num=None, **overrides):
    vars(args).update(relocate(vars(args)))
    kwargs = {k: getattr(args, k) for k in ['power_threshold_db', 'max_paths', 'separable_only', 'los_mode', 'noise_snr_db', 'seed']}
    kwargs.update({k:getattr(args,k,default) for k,default in [('path_sector','front'),('input_power_threshold_db','inherit'),('target_power_threshold_db','inherit')]})
    kwargs['delay_window_policy'] = getattr(args,'delay_window_policy','input')
    kwargs['disk_cache'] = getattr(args,'disk_cache',False)
    kwargs['model_role'] = getattr(args, 'model_role', None)
    kwargs.update(overrides)
    return PathDataset(args.data_dir, config, split, sample_num=args.sample_num if sample_num is None else sample_num, **kwargs)
