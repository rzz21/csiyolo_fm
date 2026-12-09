"""Equivalent-label detection and actual full-CSI reconstruction are separate metrics."""
import json
import numpy as np
from multipath.metrics.paths import Accumulator,match
from multipath.data.physics import synthesize,fit_gains
from .labels import all_rays,rays

def evaluate(data,store,coarse,simplifier,fine,cfg,args,device,fit=False,stream=None,region_source='predicted'):
    from multipath.clusters.engine_fast import sample,coarse_predict,predict_fine,fine_image,serializable
    acc=Accumulator(cfg,getattr(args,'delay_tol_ns',10.),getattr(args,'spatial_tol_bins',1.));cluster=Accumulator(cfg)
    fitted=Accumulator(cfg,getattr(args,'delay_tol_ns',10.),getattr(args,'spatial_tol_bins',1.)) if fit else None
    ls_errors=[];ls_full_errors=[];ls_label_errors=[]
    errors=[];full_errors=[];label_errors=[];floor=[];cluster_errors=[];complex_errors=[]
    def nmse(h,truth):
        den=float(np.sum(abs(truth.astype(complex))**2))
        return float(np.sum(abs(h.astype(complex)-truth)**2))/den if den>0 else None
    for i in range(len(data)):
        image,o,t=sample(data,store,i);image=image.to(device)
        cp=coarse_predict(coarse,simplifier,image[None],cfg,args)[0] if region_source=='predicted' else None
        if cp is not None:cluster.update(cp,t)
        regions=cp['regions'] if cp is not None else t['groups']
        pred,windows=predict_fine(fine,fine_image(image,simplifier,args),regions,cfg,args)
        p,g=all_rays(t['groups'],cfg);target=dict(params=p,gain=g,los=np.zeros(len(g),bool),meta=o['meta'],scale=o['scale'])
        pairs=acc.update(pred,target)
        pg=pred['gain_normalized']*o['scale'];h=synthesize(pred['params'],pg,cfg).astype(complex)
        label=synthesize(p,g,cfg).astype(complex)
        e=nmse(h,o['clean']);le=nmse(h,label);fe=nmse(label,o['clean'])
        if e is not None:errors.append(e)
        if le is not None:label_errors.append(le)
        if fe is not None:floor.append(fe)
        for j,k in pairs:complex_errors.append(abs(pg[j]/o['scale']-g[k]/o['scale'])**2)
        final_params=pred['params'];final_gain=pg
        if data.role=='nlos':
            lp=o['los_estimate'];final_params=np.concatenate([lp['params'],final_params]);final_gain=np.r_[lp['gain'],pg]
        full_error=nmse(synthesize(final_params,final_gain,cfg),o['full_clean'])
        if full_error is not None:full_errors.append(full_error)
        fitted_record={}
        if fit:
            # Joint across every predicted cluster, on the original observed CSI, never the simplify image.
            fit_gain,info=fit_gains(o['full_observed'] if data.role=='nlos' else o['observed'],final_params,cfg)
            offset=len(o['los_estimate']['params']) if data.role=='nlos' else 0
            fg=fit_gain[offset:];fh=synthesize(pred['params'],fg,cfg)
            ce=nmse(fh,o['clean']);ffe=nmse(synthesize(final_params,fit_gain,cfg),o['full_clean']);ee=nmse(fh,label)
            if ce is not None:ls_errors.append(ce)
            if ffe is not None:ls_full_errors.append(ffe)
            if ee is not None:ls_label_errors.append(ee)
            fitted.update(dict(pred,log_amp=np.log(np.maximum(abs(fg)/o['scale'],1e-30))),target)
            fitted_record=dict(fitted_gain=fg,final_fitted_gain=fit_gain,final_params=final_params,fit_info=info,
                fitted_clean_csi_nmse=ce,fitted_full_clean_csi_nmse=ffe,fitted_equivalent_label_csi_nmse=ee)
        # True-region diagnostic isolates each cluster, not overlapping cropped CSI.
        if region_source=='truth':
            for j,group in enumerate(t['groups']):
                keep=pred['cluster_ids']==j;members=group['members']
                truth=synthesize(o['params'][members],o['gain'][members],cfg)
                v=nmse(synthesize(pred['params'][keep],pg[keep],cfg),truth)
                if v is not None:cluster_errors.append(v)
        if stream:stream.write(json.dumps(serializable(dict(id=o['meta']['id'],meta=o['meta'],prediction=pred,predicted_gain=pg,
            truth_params=p,truth_gain=g,matched_indices=pairs,coarse_prediction=cp,patch_windows=windows,scale=o['scale'],
            clean_csi_nmse=e,full_clean_csi_nmse=full_error,equivalent_label_csi_nmse=le,region_source=region_source,**fitted_record)),allow_nan=False)+'\n')
    avg=lambda v:float(np.mean(v)) if v else None
    report=acc.summary()
    # Selected positions are equivalent labels, not individual physical LOS/NLOS rays.
    report['groups']={k:v for k,v in report['groups'].items() if not k.endswith(('/LOS-paths','/NLOS-paths'))}
    from .coarse import clean_metrics
    report.update(samples=len(data),evaluation_scope='moment_equivalent_labels',region_source=region_source,
        mean_clean_csi_nmse=avg(errors),mean_full_clean_csi_nmse=avg(full_errors),mean_equivalent_label_csi_nmse=avg(label_errors),
        mean_label_approximation_nmse=avg(floor),mean_truth_region_cluster_nmse=avg(cluster_errors),
        matched_normalized_complex_gain_mse=avg(complex_errors),cluster_metrics=clean_metrics(cluster.summary()) if region_source=='predicted' else None,
        all_path_metrics=None,gain_source='network_real_imaginary',notes_scope='Detection metrics match equivalent labels; full CSI NMSE compares every original input path, adding estimated/oracle LOS for NLOS mode.')
    report.update(mean_fitted_clean_csi_nmse=avg(ls_errors),mean_fitted_full_clean_csi_nmse=avg(ls_full_errors),
        mean_fitted_equivalent_label_csi_nmse=avg(ls_label_errors),
        fitted_amplitude_metrics=({k:v for k,v in fitted.summary()['groups'].items() if not k.endswith(('/LOS-paths','/NLOS-paths'))} if fit else None),
        fitted_gain_source='joint_LS_original_observed_CSI' if fit else None,
        fit_complex_gain=fit)
    return report
