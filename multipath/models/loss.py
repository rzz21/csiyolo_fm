"""Per-cell permutation matching of slots; never averages colliding path labels."""
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


def detection_loss(outputs, targets, grid_shape, amp=True):
    dim = len(grid_shape)
    obj_loss = outputs[0].sum()*0
    pos_loss, amp_loss = obj_loss, obj_loss
    overflow = 0
    positive_count = 0
    for pred in outputs:
        bsize, slots = pred.shape[:2]
        shape = pred.shape[3:]
        stride = torch.tensor(grid_shape, device=pred.device)/torch.tensor(shape, device=pred.device)
        obj = torch.zeros_like(pred[:, :, dim])
        pos_terms, amp_terms = [], []
        for b, target in enumerate(targets):
            c = target['coord'].to(pred.device)/stride
            amplitudes = target['log_amp'].to(pred.device)
            groups = defaultdict(list)
            cells = c.floor().long()
            for j, cell in enumerate(cells.tolist()):
                groups[tuple(cell)].append(j)
            for cell, js in groups.items():
                values = pred[(b, slice(None), slice(None), *cell)]
                offsets = c[js]-torch.tensor(cell, device=pred.device)
                cost = ((values[:, :dim].sigmoid()[:, None]-offsets[None])**2).sum(-1)
                # Assignment detached; gradients still flow through matched predictions.
                a, t = linear_sum_assignment(cost.detach().cpu().numpy())
                overflow += max(0, len(js)-slots)
                positive_count += len(a)
                for slot, ti in zip(a, t):
                    obj[(b, int(slot), *cell)] = 1
                    pos_terms.append(F.mse_loss(values[slot, :dim].sigmoid(), offsets[ti]))
                    if amp:
                        amp_terms.append(F.smooth_l1_loss(values[slot, dim+1], amplitudes[js[ti]]))
        logits = pred[:, :, dim]
        prob = logits.sigmoid()
        pt = torch.where(obj.bool(), prob, 1-prob)
        alpha = torch.where(obj.bool(), .25, .75)
        obj_loss = obj_loss + (alpha*(1-pt)**2*F.binary_cross_entropy_with_logits(logits, obj, reduction='none')).sum()/obj.sum().clamp(min=1)
        if pos_terms:
            pos_loss = pos_loss + torch.stack(pos_terms).mean()
        if amp_terms:
            amp_loss = amp_loss + torch.stack(amp_terms).mean()
    loss = obj_loss+5*pos_loss+.2*amp_loss
    return loss, {'loss': float(loss.detach()), 'objectness': float(obj_loss.detach()),
                  'position': float(pos_loss.detach()), 'amplitude': float(amp_loss.detach()),
                  'overflow_targets_across_scales': overflow, 'positive_slots': positive_count}
