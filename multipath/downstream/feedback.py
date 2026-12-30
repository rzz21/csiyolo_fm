"""Offline UE feedback and separate simulator-side label lookup."""
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from multipath.common import dump_json, stable_seed
from multipath.data.dataset import PathDataset
from multipath.data.physics import ChannelConfig, synthesize


@dataclass
class Rays:
    params: np.ndarray
    gain: np.ndarray
    confidence: np.ndarray


def sampling_mask(cfg, a, s):
    return ((np.arange(cfg.shape[0])[:, None] % a == 0) |
            (np.arange(cfg.n_sc)[None, :] % s == 0))


def labels(data, cfg, split, count=-1, seed=42):
    return PathDataset(data, cfg, split, power_threshold_db=None, path_sector='all',
                       sample_num=count, seed=seed)


def generate(args, folder, splits):
    from .ue.encoder import Encoder
    model = Encoder(args)
    cfg = model.cfg
    folder.mkdir(parents=True, exist_ok=True)
    mask = sampling_mask(cfg, args.antenna_stride, args.subcarrier_stride)
    if args.observation != 'masked':
        mask[:] = True
    manifest = dict(channel=cfg.to_dict(), observation=args.observation,
                    gain_method=args.gain_method, splits={}, seed=args.seed,
                    antenna_stride=args.antenna_stride, subcarrier_stride=args.subcarrier_stride,
                    snr_db=args.snr_db, fine_conf_thres=args.fine_conf_thres)
    dump_json(folder/'run_args.json', vars(args))
    for split in splits:
        ds = labels(args.data_dir, cfg, split, args.sample_num, args.seed)
        manifest['index_sha256'] = ds.manifest['index_sha256']
        ids, offsets, records = [], [0], []
        for i in range(len(ds)):
            m, p, g, _ = ds.view(i)
            h = synthesize(p, g, cfg)[:, 0]
            if args.observation == 'noisy':
                rng = np.random.default_rng(stable_seed(m['id'], args.seed))
                sigma = np.sqrt(np.mean(abs(h.astype(complex))**2)/2/10**(args.snr_db/10))
                h = h + sigma*(rng.standard_normal(h.shape)+1j*rng.standard_normal(h.shape))
            rays = model.encode(h, mask)
            ids.append(m['id'])
            offsets.append(offsets[-1]+len(rays[0]))
            records.append(rays)
            if (i+1)%500 == 0:
                print(split, i+1, '/', len(ds), flush=True)
        if not ids:
            raise ValueError(f'No eligible channels in {split}')
        params, gain, conf = map(np.concatenate, zip(*records))
        dest = folder/f'{split}.npz'
        np.savez(dest, sample_ids=ids, offsets=offsets, params=params.astype('f'),
                 gain=gain.astype('complex64'), confidence=conf.astype('f'))
        n = np.diff(offsets)
        summary = dict(count=len(ids), empty=int(sum(n == 0)), empty_fraction=np.mean(n == 0),
                       mean_paths=n.mean(), percentiles_0_50_90_100=np.percentile(n,[0,50,90,100]),
                       mean_real_scalars=n.mean()*5, bytes=dest.stat().st_size,
                       view_counts=dict(ds.counts))
        manifest['splits'][split] = summary
        print(split, summary)
    dump_json(folder/'manifest.json', manifest)


def read_feedback(folder, split):
    with np.load(Path(folder)/f'{split}.npz', allow_pickle=False) as f:
        p, g, c, off = (f[key] for key in ('params','gain','confidence','offsets'))
        return {uid:Rays(p[l:r].astype(float),g[l:r].astype(complex),c[l:r])
                for uid,l,r in zip(f['sample_ids'],off,off[1:])}


class Evaluation:
    """Only the evaluator joins IDs to reference data. BS functions take Rays."""
    def __init__(self, args, folder, split):
        self.info = json.loads((folder/'manifest.json').read_text())
        self.cfg = ChannelConfig(**self.info['channel'])
        self.ds = labels(args.data_dir, self.cfg, split)
        if self.ds.manifest['index_sha256'] != self.info['index_sha256']:
            raise ValueError('Feedback and evaluation data use different sample indices')
        self.feedback = read_feedback(folder, split)
        lookup = {m['id']:i for i,m in enumerate(self.ds.rows)}
        self.indices = []
        for uid in self.feedback:
            i = lookup[uid]
            m = self.ds.rows[i]
            los = m['original_has_los']
            if {'all':True, 'los':los, 'nlos':not los, 'front-los':m['front_has_los']}[args.link_filter]:
                self.indices.append(i)
        if 0 < args.sample_num < len(self.indices):
            self.indices = sorted(np.random.default_rng(args.seed).choice(
                self.indices, args.sample_num, replace=False))
        if not self.indices:
            raise ValueError(f'Empty evaluation subset: {split}, {args.link_filter}')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        m = self.ds.rows[idx]
        return self.feedback[m['id']], m, self.ds.read_raw(m)


def known_side(m):
    # Simulator supplies only one half-space bit. Never use a ray's LOS label.
    from .bs.geometry import local_xy
    x = local_xy(m['tx'],m.get('bs_yaw_deg',0),m['rx'][:2])[0]
    return 1 if x >= 0 else -1


def height_prior(ds, requested):
    if requested is not None:
        return requested
    heights = {m['rx'][2] for m in ds.ds.rows}
    if len(heights) != 1:
        raise ValueError('Set --ue-height-m to a known deployment height')
    return heights.pop()
