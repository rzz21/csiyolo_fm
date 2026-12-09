"""Frozen single-LOS estimation and response diagnostics; no train-time response loss."""
from multipath.paths import relocate
import numpy as np
import torch
from ..models.detector import Detector
from ..data.physics import angle_delay, fit_gains, synthesize
from .decode import decode


def channel_image(h, scale, config):
    ad = angle_delay(h/scale, config)
    return torch.from_numpy(np.stack([ad.real, ad.imag]).astype(np.float32))


def top_los(outputs, config):
    # Known LOS-present: select the highest scoring physically valid location.
    return decode(outputs, config, slots=1, amp=False, conf_threshold=0., nms_distance=0., max_detections=1)


class LOSEstimator:
    def __init__(self, checkpoint, config, data_fingerprint, device='cpu'):
        saved = torch.load(relocate(checkpoint), map_location='cpu', weights_only=False)
        if saved['args'].get('model_role') != 'los':
            raise ValueError('--los-checkpoint must be a LOS model')
        if saved['channel_config'] != config.to_dict() or saved['data_index_sha256'] != data_fingerprint:
            raise ValueError('LOS model must use the same array/channel configuration and dataset split')
        self.config = config
        self.device = torch.device(device)
        self.model = Detector(**saved['model_spec']).to(self.device).eval()
        self.model.load_state_dict(saved['model'])
        self.model.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, observed, scale):
        p = top_los(self.model(channel_image(observed, scale, self.config)[None].to(self.device)), self.config)[0]
        g, _ = fit_gains(observed, p['params'], self.config)
        return {'params': p['params'], 'gain': g, 'confidence': p['confidence']}


def attach_estimator(data, checkpoint, device='cpu'):
    if data.mode == 'estimated':
        if not checkpoint:
            raise ValueError('Estimated cancellation requires --los-checkpoint')
        data.los_estimator = LOSEstimator(checkpoint, data.config, data.manifest['index_sha256'], device)


def response_error(observation, params, config, gain=None):
    if gain is None:
        gain, _ = fit_gains(observation['full_observed'], params, config)
    response = synthesize(params, gain, config)
    truth = observation['true_los']
    power = float(np.sum(abs(truth.astype(complex))**2))
    error = float(np.sum(abs(response.astype(complex)-truth)**2))
    return error/power if power else None
