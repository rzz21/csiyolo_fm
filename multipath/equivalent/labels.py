import numpy as np
from .moments import equivalent_rays
from multipath.common import stable_seed

def augment(groups,params,gain,cfg,args,uid):
    for i,group in enumerate(groups):
        ids=group['members']
        group['equivalent']=equivalent_rays(params[ids],gain[ids],cfg,args.moment_order,args.moment_selection,
            args.moment_exhaustive_limit,args.moment_random_starts,stable_seed(uid+':'+str(i),args.seed))
    return groups

def rays(group,cfg):
    q=group['equivalent']
    return np.asarray(q['params']).reshape(-1,len(cfg.grid_shape)),np.array(q['gain_real'])+1j*np.array(q['gain_imag'])

def all_rays(groups,cfg):
    parts=[rays(g,cfg) for g in groups]
    if not parts:return np.empty((0,len(cfg.grid_shape))),np.empty(0,complex)
    return np.concatenate([p for p,g in parts]),np.concatenate([g for p,g in parts])
