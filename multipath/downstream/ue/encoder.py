"""Frozen moment detector. Only measured samples enter encode()."""
import json
from types import SimpleNamespace
import numpy as np
import torch
from multipath.clusters.engine_fast import load_model, coarse_predict, predict_fine
from multipath.data.physics import ChannelConfig, angle_delay
from .gain_estimation import estimate_gains


class Encoder:
    def __init__(self, args):
        self.args = args
        run = args.run
        opt = SimpleNamespace(**json.loads((run/'run_args.json').read_text()))
        if opt.cluster_target != 'moment-equivalent' or opt.model_role != 'all-path':
            raise ValueError('Expected an all-path moment-equivalent run')
        selection = json.loads((run/'coarse_selection.json').read_text())['selected']
        for name, key in [('coarse_conf_thres','conf'), ('coarse_nms_distance','nms')]:
            if getattr(args, name) is None:
                setattr(args, name, selection[key])
            setattr(opt, name, getattr(args, name))
        opt.fine_conf_thres = args.fine_conf_thres
        self.options = opt
        self.coarse, ck = load_model(run/'coarse/best.pt', args.device)
        self.cfg = ChannelConfig(**ck['channel_config'])
        self.fine, _ = load_model(run/args.fine_stage/'best.pt', args.device)
        self.simplify = None
        if opt.cluster_route == 'simplify':
            self.simplify, _ = load_model(run/'simplify/best.pt', args.device)

    @torch.inference_mode()
    def encode(self, observed, mask):
        cfg = self.cfg
        y = np.where(mask, observed, 0)
        scale = max(np.sqrt(np.mean(abs(y[mask].astype(complex))**2)), 1e-30)
        ad = angle_delay(y[:, None, :]/scale, cfg)
        image = torch.as_tensor(np.stack([ad.real, ad.imag]), dtype=torch.float32,
                                device=self.args.device)[None]
        if self.simplify is not None:
            image = self.simplify(image)
        regions = coarse_predict(self.coarse, None, image, cfg, self.options)[0]['regions']
        pred, _ = predict_fine(self.fine, image[0], regions, cfg, self.options)
        conf = pred['confidence']
        p, gain = estimate_gains(y, mask, pred['params'], conf,
                                 pred['gain_normalized']*scale, cfg, self.args)
        return p, gain, conf
