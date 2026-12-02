"""Primary matches take precedence; unmatched predictions may explain weak input rays."""
import numpy as np
from .paths import match


def classify_weak(prediction, primary_pairs, observation, cfg, delay_tol=10., spatial_tol=1.):
    used=set(np.asarray(primary_pairs).reshape(-1,2)[:,0].tolist())
    remaining=np.array([i for i in range(len(prediction['params'])) if i not in used],dtype=int)
    weak=observation['auxiliary_params']
    outside=weak[:,0]*cfg.bandwidth_hz >= cfg.n_delay
    weak_outside_count=int(outside.sum());weak=weak[~outside]
    pairs=match(prediction['params'][remaining],weak,cfg,delay_tol,spatial_tol)
    all_truth=observation['input_params']
    duplicate=0;unexplained=0;weak_used=set(pairs[:,0].tolist())
    for j,i in enumerate(remaining):
        if j in weak_used:continue
        if len(match(prediction['params'][i:i+1],all_truth,cfg,delay_tol,spatial_tol)):duplicate+=1
        else:unexplained+=1
    return dict(weak_outside_window=weak_outside_count,weak_truth=len(weak),weak_matched=len(pairs),duplicate_predictions=duplicate,unexplained_predictions=unexplained)
