import numpy as np
import torch
from ..data.physics import from_grid, grid_distance


def decode(outputs, config, slots, amp, conf_threshold=.1, nms_distance=.5, max_detections=50):
    dim = len(config.grid_shape)
    result = []
    for b in range(outputs[0].shape[0]):
        all_coord, all_conf, all_amp = [], [], []
        for p in outputs:
            shape = p.shape[3:]
            stride = torch.tensor(config.grid_shape, device=p.device)/torch.tensor(shape, device=p.device)
            grid = torch.stack(torch.meshgrid(*[torch.arange(n, device=p.device) for n in shape], indexing='ij'), dim=-1)
            val = p[b].movedim(1, -1)
            coord = (val[..., :dim].sigmoid()+grid)*stride
            conf = val[..., dim].sigmoid()
            keep = conf >= conf_threshold
            all_coord.append(coord[keep].detach().cpu().numpy())
            all_conf.append(conf[keep].detach().cpu().numpy())
            all_amp.append(val[..., dim+1][keep].detach().cpu().numpy() if amp else np.zeros(int(keep.sum())))
        coords = np.concatenate(all_coord)
        scores = np.concatenate(all_conf)
        amps = np.concatenate(all_amp)
        params = from_grid(coords, config)
        valid = np.ones(len(coords), bool)
        if config.array == 'upa':
            valid &= (params[:, 1:]**2).sum(1) <= 1+1e-6
        order = np.argsort(-scores, kind='stable')
        kept = []
        for j in order:
            if not valid[j]:
                continue
            if kept and nms_distance > 0:
                # Periodic on spatial axes only. Disable for dense-path experiments.
                delta = grid_distance(coords[j:j+1], coords[kept], config.grid_shape)[0]
                if np.any(np.linalg.norm(delta, axis=1) < nms_distance):
                    continue
            kept.append(j)
            if len(kept) >= max_detections:
                break
        result.append({'coord': coords[kept], 'params': params[kept], 'confidence': scores[kept],
                       'log_amp': amps[kept], 'amplitude_available': amp})
    return result
