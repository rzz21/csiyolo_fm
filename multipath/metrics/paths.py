"""Gated one-to-one matching, micro metrics, subgroup attribution, detection AP."""
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..data.physics import grid_distance, to_grid


def match(pred, target, config, delay_tol_ns=10., spatial_tol_bins=1.):
    if not len(pred) or not len(target):
        return np.empty((0, 2), dtype=int)
    delta = grid_distance(to_grid(pred, config), to_grid(target, config), config.grid_shape)
    temporal = abs(pred[:, None, 0]-target[None, :, 0])*1e9/delay_tol_ns
    spatial = delta[..., :-1]/spatial_tol_bins
    allowed = (temporal <= 1) & np.all(spatial <= 1, axis=-1)
    cost = temporal**2+(spatial**2).sum(-1)
    # Large penalty implements maximum feasible match count, then minimum error.
    cost[~allowed] = (min(len(pred), len(target))+1)*(len(config.grid_shape)+1)
    i, j = linear_sum_assignment(cost)
    return np.column_stack([i[allowed[i, j]], j[allowed[i, j]]])


class Accumulator:
    def __init__(self, config, delay_tol_ns=10., spatial_tol_bins=1.):
        self.config, self.delay_tol_ns, self.spatial_tol_bins = config, delay_tol_ns, spatial_tol_bins
        self.groups = defaultdict(lambda: {'links': 0, 'tp': 0, 'fp': 0, 'fn': 0, 'count_abs_error': [],
                                          'delay_ns': [], 'uy': [], 'uz': [], 'uy_unwrapped': [], 'uz_unwrapped': [], 'direction_deg': [], 'amplitude_db': []})
        self.ap_predictions, self.ap_gt = [], 0

    def update(self, prediction, target):
        p, t = prediction['params'], target['params']
        pairs = match(p, t, self.config, self.delay_tol_ns, self.spatial_tol_bins)
        meta = target['meta']
        group = 'LOS-present' if meta['effective_has_los'] else 'NLOS-only'
        n = meta['num_paths']
        count_group = f'paths_{n}' if n <= 3 else ('paths_4-5' if n <= 5 else 'paths_6plus')
        groups = ['all', group, count_group, 'near_pairs' if meta['near_pairs'] else 'separated']
        for name in groups:
            self._add(name, prediction, target, pairs, np.arange(len(p)), np.arange(len(t)))
        # For path-class precision, predictions matched to the OTHER class are ignored;
        # unmatched predictions are conservatively counted as FP in both class reports.
        for klass in [True, False]:
            target_ids = np.flatnonzero(target['los'] == klass)
            if not len(target_ids):
                continue
            subset_pairs = pairs[np.isin(pairs[:, 1], target_ids)] if len(pairs) else pairs
            excluded = pairs[~np.isin(pairs[:, 1], target_ids), 0] if len(pairs) else []
            pred_ids = np.setdiff1d(np.arange(len(p)), excluded)
            self._add(group+('/LOS-paths' if klass else '/NLOS-paths'), prediction, target, subset_pairs, pred_ids, target_ids)
        # Power strata are recall/errors only; unmatched predictions cannot be assigned true power.
        if len(t):
            rel = 20*np.log10(np.maximum(abs(target['gain']), 1e-30)/max(target.get('reference_amplitude', abs(target['gain']).max()), 1e-30))
            for lo, hi, name in [(-10, 1, 'power_0_to_-10dB'), (-20, -10, 'power_-10_to_-20dB'), (-1e9, -20, 'power_below_-20dB')]:
                ids = np.flatnonzero((rel >= lo)&(rel < hi))
                if len(ids):
                    sub = pairs[np.isin(pairs[:, 1], ids)] if len(pairs) else pairs
                    self._add(name, prediction, target, sub, sub[:, 0], ids)
        # Confidence-ranked greedy matching for AP, independent of Hungarian summary.
        used = set()
        for i in np.argsort(-prediction['confidence']):
            available = [j for j in range(len(t)) if j not in used]
            mm = match(p[i:i+1], t[available], self.config, self.delay_tol_ns, self.spatial_tol_bins)
            hit = bool(len(mm))
            if hit:
                used.add(available[mm[0, 1]])
            self.ap_predictions.append((float(prediction['confidence'][i]), int(hit)))
        self.ap_gt += len(t)
        return pairs

    def _add(self, name, prediction, target, pairs, pred_ids, target_ids):
        g = self.groups[name]
        g['links'] += 1
        g['tp'] += len(pairs); g['fp'] += len(pred_ids)-len(pairs); g['fn'] += len(target_ids)-len(pairs)
        g['count_abs_error'].append(abs(len(pred_ids)-len(target_ids)))
        for i, j in pairs:
            delta = prediction['params'][i]-target['params'][j]
            g['delay_ns'].append(float(delta[0]*1e9))
            g['uy'].append(float((delta[1]+1)%2-1))
            g['uy_unwrapped'].append(float(delta[1]))
            if self.config.array == 'upa':
                g['uz'].append(float((delta[2]+1)%2-1))
                g['uz_unwrapped'].append(float(delta[2]))
                v = prediction['params'][i, 1:]; w = target['params'][j, 1:]
                vp = np.r_[np.sqrt(max(0, 1-v@v)), v]; wp = np.r_[np.sqrt(max(0, 1-w@w)), w]
                g['direction_deg'].append(float(np.rad2deg(np.arccos(np.clip(vp@wp, -1, 1)))))
            if prediction.get('amplitude_available', False):
                pred_log = float(prediction['log_amp'][i])+np.log(target['scale'])
                true_log = np.log(max(abs(target['gain'][j]), 1e-30))
                g['amplitude_db'].append(float(20/np.log(10)*(pred_log-true_log)))

    def summary(self):
        out = {}
        for name, g in self.groups.items():
            tp, fp, fn = g['tp'], g['fp'], g['fn']
            precision = tp/(tp+fp) if tp+fp else None
            recall = tp/(tp+fn) if tp+fn else None
            row = {k: g[k] for k in ('links', 'tp', 'fp', 'fn')}
            row.update(precision=precision, recall=recall, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                       count_mae=float(np.mean(g['count_abs_error'])))
            for key in ['delay_ns', 'uy', 'uz', 'uy_unwrapped', 'uz_unwrapped', 'direction_deg', 'amplitude_db']:
                values = np.array(g[key])
                row[key+'_mae'] = float(np.mean(abs(values))) if len(values) else None
                row[key+'_rmse'] = float(np.sqrt(np.mean(values**2))) if len(values) else None
            if name.startswith('power_'):
                row['precision'] = row['f1'] = row['count_mae'] = None
            out[name] = row
        if self.ap_predictions and self.ap_gt:
            vals = np.array(sorted(self.ap_predictions, key=lambda x: -x[0]))
            tp = np.cumsum(vals[:, 1]); fp = np.cumsum(1-vals[:, 1]); recall = tp/self.ap_gt; precision = tp/(tp+fp)
            precision = np.maximum.accumulate(precision[::-1])[::-1]
            ap = float(np.sum(np.diff(np.r_[0, recall])*precision))
            pr = {'confidence': vals[:, 0].tolist(), 'precision': precision.tolist(), 'recall': recall.tolist()}
        else:
            ap = 0. if self.ap_gt else None
            pr = {'confidence': [], 'precision': [], 'recall': []}
        return {'groups': out, 'ap': ap, 'pr_curve': pr,
                'notes': 'AP is gated confidence-ranked one-to-one AP, limited by decoder threshold/top-k. Path-class FP excludes matches to other class; power strata only report recall/errors. RMSE is conditional on matched paths. uy/uz errors are periodic spatial-frequency errors; unwrapped errors and physical direction errors are also provided.'}
