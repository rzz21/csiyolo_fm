"""Simulation only. BS decisions use feedback; references enter scoring separately."""
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from multipath.data.physics import parameters, gains
from .feedback import Rays, sampling_mask, known_side, height_prior
from .bs.reconstruction import ad, invert, reconstruct, extrapolate
from .bs.communication import codebook, beam_scores, precoder, rates, normalized, beam_rates
from .bs.geometry import locate, reflect, los_score
from .learning import reference, predict


def ratio(x,y):
    return float(x/y) if y else None


def nmse(x,y):
    return ratio(np.sum(abs(x-y)**2),np.sum(abs(y)**2))


def summary(rows):
    result = {}
    for key in rows[0]:
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = np.mean(values) if values else None
    return result


def distance_stats(errors,total):
    return dict(valid=len(errors),failed=total-len(errors),
                mean_m=np.mean(errors) if errors else None,
                median_m=np.median(errors) if errors else None,
                rmse_m=np.sqrt(np.mean(np.square(errors))) if errors else None,
                p90_m=np.percentile(errors,90) if errors else None,
                success={str(t):ratio(sum(e<=t for e in errors),total) for t in (.5,1,2,5)})


def classification(y,score,threshold):
    pos = score >= threshold
    tp = int(sum(y & pos))
    n,m = int(y.sum()),int((~y).sum())
    return dict(accuracy=np.mean(pos==y),precision=ratio(tp,pos.sum()),recall=ratio(tp,n),
                f1=ratio(2*tp,n+pos.sum()),auc=ratio(rankdata(score)[y].sum()-n*(n+1)/2,m*n))


def classify(a,ds,sets,learned):
    sign = -1 if a.method=='delay-spread' else 1
    def scores(data):
        if learned is not None:
            raw = list(learned)
        else:
            raw = [los_score(r,a.method) for r,_,_ in data]
        return np.array([sign*x if x is not None else -np.inf for x in raw])
    def truth(data):
        return np.array([m['original_has_los'] for _,m,_ in data],bool)
    threshold = a.los_threshold
    if learned is not None:
        threshold = .5
    if threshold is None:
        s,y = scores(sets['val']),truth(sets['val'])
        ix = np.argsort(-s)
        tp = np.cumsum(y[ix])
        f1 = 2*tp / np.maximum(1,np.arange(1,len(s)+1)+tp[-1])
        ends = np.r_[s[ix][:-1]!=s[ix][1:],True] & np.isfinite(s[ix])
        if not ends.any():
            raise ValueError('No usable validation scores')
        threshold = sign*s[ix[np.argmax(np.where(ends,f1,-1))]]
    s = scores(ds)
    return dict(threshold=threshold,**classification(truth(ds),s,sign*threshold)),s>=sign*threshold


def channel(a,ds,learned):
    cfg = ds.cfg
    mask = sampling_mask(cfg,ds.info['antenna_stride'],ds.info['subcarrier_stride'])
    rows,outputs = [],[]
    for r,m,raw in ds:
        if a.task.endswith('extrapolation'):
            kw = {'antennas':a.extra_antennas} if a.task.startswith('spatial') else {'subcarriers':a.extra_subcarriers}
            x = extrapolate(r,cfg,**kw)
            real = Rays(parameters(raw,cfg),gains(raw,m['tx_power_dbm']),None)
            y = extrapolate(real,cfg,**kw)
            rows.append(dict(extrapolation_nmse=nmse(x,y)))
        else:
            y = reference(m,raw,cfg)
            physical = reconstruct(r,cfg)
            cut = ad(physical,cfg)
            corrected = next(learned) if learned is not None else cut
            x = physical + invert(corrected-cut,cfg)
            row = dict(ad_nmse=nmse(corrected,ad(y,cfg)),padded_sf_nmse=nmse(invert(corrected,cfg),y),
                       physical_sf_nmse=nmse(physical,y),final_sf_nmse=nmse(x,y),
                       cosine=ratio(abs(np.vdot(x,y)),np.linalg.norm(x)*np.linalg.norm(y)) or 0.)
            if a.task=='interpolation':
                row['missing_nmse'] = nmse(x[~mask],y[~mask])
            rows.append(row)
        if a.save_predictions:
            outputs.append(x.astype('complex64'))
    return summary(rows),outputs


def su(a,ds):
    beams = codebook(ds.cfg,a.codebook_size)
    rows,outputs = [],[]
    snr = 10**(a.tx_snr_db/10)
    for rays,m,raw in ds:
        scores = beam_scores(rays,ds.cfg,beams,a.method,snr,a.channel_normalization)
        order = np.argsort(-scores)
        b = order[0]
        outputs.append(b)
        rate,avg = beam_rates(reference(m,raw,ds.cfg),beams,snr,a.channel_normalization)
        opt = rate.argmax()
        rows.append(dict(top1=b==opt,top3=opt in order[:3],gain_ratio=ratio(avg[b],avg.max()),
                         rate=rate[b],reference_rate=rate[opt]))
    result = summary(rows)
    result['rate_ratio'] = ratio(result['rate'],result['reference_rate'])
    return result,outputs


def mu(a,ds):
    groups = defaultdict(list)
    saved_weights = []
    for j,idx in enumerate(ds.indices):
        m = ds.ds.rows[idx]
        groups[m['scenario'],m['bs'],m['polarization']].append(j)
    rng = np.random.default_rng(a.seed)
    rows,outputs = [],[]
    u = a.num_users
    snr = 10**(a.tx_snr_db/10)
    for indices in groups.values():
        rng.shuffle(indices)
        for start in range(0,len(indices)-u+1,u):
            batch = [ds[i] for i in indices[start:start+u]]
            h = np.stack([reconstruct(r,ds.cfg).T.conj() for r,_,_ in batch],1)
            y = np.stack([reference(m,raw,ds.cfg).T.conj() for _,m,raw in batch],1)
            # A common group scale preserves path-loss ratios. No reference in BS weights.
            h = normalized(h,a.channel_normalization,h.shape[-1])
            w = precoder(h,a.method,snr,a.rzf_alpha)
            y = normalized(y,a.channel_normalization,y.shape[-1])
            rate = rates(y,w,snr)
            baseline = rates(y,precoder(y,a.method,snr,a.rzf_alpha),snr)
            rows.append(dict(sum_rate=rate.sum(),mean_rate=rate.mean(),min_rate=rate.min(),
                             reference_sum_rate=baseline.sum()))
            if a.save_predictions:
                saved_weights.append(w.astype('complex64'))
                outputs.append([m['id'] for _,m,_ in batch])
    if not rows:
        raise ValueError('Not enough users at a common BS')
    result = summary(rows)
    result['rate_ratio'] = ratio(result['sum_rate'],result['reference_sum_rate'])
    return dict(groups=len(rows),unused=len(ds)-u*len(rows),**result),(outputs,saved_weights)


def localization(a,ds,learned):
    height = height_prior(ds,a.ue_height_m) if learned is None or a.use_height_difference else None
    groups = {k:[] for k in ('all','los','nlos','front-los','back-los')}
    outputs = []
    for rays,m,_ in ds:
        if learned is None:
            side = known_side(m) if a.side_information=='known' else 1
            xy = locate(rays,np.array(m['tx']),m.get('bs_yaw_deg',0),height,side)
        else:
            xy = next(learned)
        error = None if xy is None else np.linalg.norm(xy-m['rx'][:2])
        keys = ['all','los','front-los' if m['front_has_los'] else 'back-los'] if m['original_has_los'] else ['all','nlos']
        for key in keys:
            groups[key].append((error,not len(rays.gain)))
        outputs.append(xy if xy is not None else [np.nan,np.nan])
    report = {}
    for name,rows in groups.items():
        errors = [v for v,_ in rows if v is not None]
        report[name] = dict(count=len(rows),empty=sum(empty for _,empty in rows),
                            infeasible=sum(v is None and not empty for v,empty in rows),
                            **distance_stats(errors,len(rows)))
    main = {k:v for k,v in report['all'].items() if k not in ('count','empty')}
    return dict(ue_height_m=height,by_link=report,**main),outputs


def reflectors(a,ds):
    if ds.ds.manifest['source_adapter']!='sionna_rt':
        raise ValueError('Reflection evaluation requires Sionna interaction coordinates')
    errors,outputs = [],[]
    counts = dict.fromkeys([.5,1,2,5],0)
    total = predictions = invalid = 0
    for rays,m,raw in ds:
        points,bad = reflect(rays,np.array(m['tx']),np.array(m['rx']),m.get('bs_yaw_deg',0),
                             a.method,a.los_delay_tol_ns,a.los_direction_tol)
        outputs.append(points)
        truth = raw[raw[:,7]==0,8:11]
        total += len(truth)
        predictions += len(points)
        invalid += bad
        d = cdist(points,truth)
        errors.extend(d[linear_sum_assignment(d)])
        for t in counts:
            # Maximize cardinality before distance under each tolerance.
            hits = d<=t
            counts[t] += int(hits[linear_sum_assignment(~hits)].sum())
    metrics = {str(t):dict(precision=ratio(n,predictions),recall=ratio(n,total),
                           f1=ratio(2*n,total+predictions)) for t,n in counts.items()}
    return dict(true_points=total,predicted_points=predictions,infeasible=invalid,
                infeasible_fraction=ratio(invalid,invalid+predictions),
                assignment=distance_stats(errors,total),by_radius_m=metrics),outputs


def evaluate(a,out,sets):
    ds = sets[a.split]
    learned = predict(a,ds) if a.method in ('unet','deepsets') else None
    if a.task=='losnlos':
        report,results = classify(a,ds,sets,learned)
    elif a.task=='localization':
        report,results = localization(a,ds,learned)
    elif a.task=='reflector':
        report,results = reflectors(a,ds)
    elif a.task=='su-beam':
        report,results = su(a,ds)
    elif a.task=='mu-precoding':
        report,results = mu(a,ds)
    else:
        report,results = channel(a,ds,learned)
    ids = [ds.ds.rows[i]['id'] for i in ds.indices]
    lengths = np.array([len(ds.feedback[key].gain) for key in ids])
    if a.save_predictions:
        extra = {}
        if a.task=='mu-precoding':
            extra['group_ids'],results = results
        if a.task=='reflector':
            extra['offsets'] = np.cumsum([0]+list(map(len,results)))
            results = np.concatenate(results)
        np.savez(out/'predictions.npz',sample_ids=ids,predictions=results,**extra)
    return dict(task=a.task,method=a.method,split=a.split,count=len(ds),empty=int(sum(lengths==0)),
                mean_paths=lengths.mean(),mean_real_scalars=5*lengths.mean(),
                compression_ratio=ratio(2*ds.cfg.n_sc*ds.cfg.shape[0],5*lengths.mean()),**report)
