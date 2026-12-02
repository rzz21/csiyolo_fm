"""Reproducible scientific figures, with explicit units and shared color references."""
import csv
import html
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ..data.physics import angle_delay, to_grid, synthesize, fit_gains, grid_distance
from ..common import dump_json


def choose_samples(data, count=8):
    profiles=[]
    for i,m in enumerate(data.rows):
        _,p,g,los=data.view(i)
        flags=set()
        if len(p)==1:flags.add('single_LOS' if los[0] else 'single_NLOS')
        if 2<=len(p)<=3 and not m['near_pairs']:flags.add('separated_multipath')
        if len(p)>=5:flags.add('complex_multipath')
        if los.any() and (~los).any() and abs(g[los]).max()/abs(g[~los]).max()>=3:
            flags.add('strong_LOS_weak_NLOS')
        if len(p)>1:
            d=grid_distance(to_grid(p,data.config),to_grid(p,data.config),data.config.grid_shape)
            d=d[np.triu_indices(len(p),1)]
            angle=d[:,:-1].max(axis=1);delay=d[:,-1]
            if np.any((delay<1)&(angle>=1)):flags.add('close_delay_far_angle')
            if np.any((delay>=1)&(angle<1)):flags.add('far_delay_close_angle')
            if np.any((delay<1)&(angle<1)):flags.add('close_delay_close_angle')
        profiles.append(flags)
    categories=['single_LOS','single_NLOS','separated_multipath','strong_LOS_weak_NLOS',
                'close_delay_far_angle','far_delay_close_angle','close_delay_close_angle','complex_multipath']
    selected=[];used=set()
    for label in categories:
        hits=[i for i,flags in enumerate(profiles) if label in flags and i not in used]
        if hits:
            i=max(hits,key=lambda j:data.rows[j]['num_paths']) if label=='complex_multipath' else hits[0]
            selected.append((label,i));used.add(i)
    return selected[:count]


def export_gallery(data, output, selection, predictions=None, dpi=150):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    predictions=predictions or {}
    links=[]
    for number,(label,index) in enumerate(selection):
        o=data.observation(index);cfg=data.config
        meta,p,g,los=o['meta'],o['full_params'],o['full_gain'],o['full_los']
        direct=o['full_clean']+o['noise']
        residual=synthesize(p[~los],g[~los],cfg)+o['noise']
        ad=angle_delay(direct,cfg); ad_res=angle_delay(residual,cfg)
        reference=max(float(abs(ad).max()),1e-30)
        grid=to_grid(p,cfg)
        dt=1e9/cfg.bandwidth_hz
        delay_extent=[-.5*dt,(cfg.n_delay-.5)*dt]
        uy_extent=[-1-1/cfg.shape[0],1-1/cfg.shape[0]]
        uz_extent=[-1-1/cfg.shape[1],1-1/cfg.shape[1]]
        tag=f'{number:02d}_{label}'
        pred=predictions.get(meta['id'])
        if cfg.array=='ula':
            fig,axes=plt.subplots(2,3,figsize=(16,9),constrained_layout=True)
            plots=[(ad,'Direct: shared reference'),(ad_res,'Oracle LOS removal: shared reference'),
                   (ad_res,'Oracle removal: independently normalized')]
            for ax,(a,title) in zip(axes[0],plots):
                ref=max(float(abs(a).max()),1e-30) if 'independently' in title else reference
                im=ax.imshow(20*np.log10(np.maximum(abs(a)/ref,1e-4)),origin='lower',aspect='auto',vmin=-60,vmax=0,
                             extent=delay_extent+uy_extent,cmap='magma')
                ax.set(xlabel='Absolute delay (ns)',ylabel='u_y',title=title)
                mask=~los if 'removal' in title else np.ones(len(los),bool)
                ax.scatter(p[mask,0]*1e9,p[mask,1],facecolors='none',edgecolors=np.where(los[mask],'cyan','lime'),s=55)
                if pred:
                    pp=np.array(pred['prediction']['params']).reshape(-1,2)
                    ax.scatter(pp[:,0]*1e9,pp[:,1],marker='x',c='white',s=35)
                fig.colorbar(im,ax=ax,label='Amplitude (dB relative to stated reference)')
        else:
            fig,axes=plt.subplots(2,3,figsize=(16,9),constrained_layout=True)
            for j,(a,title) in enumerate([(ad,'Direct'),(ad_res,'Oracle LOS removed')]):
                projections=[np.max(abs(a),axis=1),np.max(abs(a),axis=0),np.max(abs(a),axis=2)]
                extents=[delay_extent+uy_extent,delay_extent+uz_extent,uz_extent+uy_extent]
                mask=~los if j else np.ones(len(los),bool)
                xy=[(p[:,0]*1e9,p[:,1]),(p[:,0]*1e9,p[:,2]),(p[:,2],p[:,1])]
                for col,(a2,extent,(x,y)) in enumerate(zip(projections,extents,xy)):
                    ax=axes[j,col]
                    im=ax.imshow(20*np.log10(np.maximum(a2/reference,1e-4)),origin='lower',aspect='auto',vmin=-60,vmax=0,extent=extent,cmap='magma')
                    ax.scatter(x[mask],y[mask],facecolors='none',edgecolors=np.where(los[mask],'cyan','lime'),s=55)
                    if pred:
                        pp=np.array(pred['prediction']['params']).reshape(-1,3)
                        px,py=[(pp[:,0]*1e9,pp[:,1]),(pp[:,0]*1e9,pp[:,2]),(pp[:,2],pp[:,1])][col]
                        ax.scatter(px,py,marker='x',c='white',s=35)
                    ax.set(xlabel='u_z' if col==2 else 'Absolute delay (ns)',ylabel='u_z' if col==1 else 'u_y',title=f'{title}: max projection')
                    fig.colorbar(im,ax=ax,label='dB, common direct-signal reference')
        if cfg.array=='ula':
            power_db=20*np.log10(np.maximum(abs(g),1e-30))
            axes[1,0].vlines(p[:,0]*1e9,power_db.min()-5,power_db,color='gray')
            axes[1,0].scatter(p[:,0]*1e9,power_db,c=np.where(los,'tab:orange','tab:blue'))
            axes[1,0].set(xlabel='Absolute delay (ns)',ylabel='Path power gain (dB)',title='Path gains: orange=LOS, blue=NLOS')
            axes[1,1].plot(np.arange(cfg.n_sc)*cfg.bandwidth_hz/cfg.n_sc/1e6,20*np.log10(np.maximum(abs(direct[0,0]),1e-30)))
            axes[1,1].set(xlabel='Subcarrier frequency offset (MHz)',ylabel='|H| (dB)',title='First antenna frequency response')
            axes[1,2].scatter(meta['tx'][0],meta['tx'][1],marker='^',label='BS')
            axes[1,2].scatter(meta['rx'][0],meta['rx'][1],marker='o',label='UE')
            axes[1,2].set(xlabel='x (m)',ylabel='y (m)',title='Endpoints only; no scatter coordinates inferred');axes[1,2].legend()
        fig.suptitle(f'{label} | {meta["id"]}\n{len(p)} paths, near pairs={meta["near_pairs"]}, B={cfg.bandwidth_hz/1e6:g} MHz; cyan=LOS / green=NLOS, white x=prediction')
        fig.savefig(output/f'{tag}.png',dpi=dpi);fig.savefig(output/f'{tag}.pdf');plt.close(fig)
        # Explicit UPA slices so max projection cannot conceal all overlapping paths.
        if cfg.array=='upa':
            peak=int(np.argmax(abs(g))); iy,iz,it=np.floor(grid[peak]).astype(int)
            iy%=cfg.shape[0];iz%=cfg.shape[1];it=min(it,cfg.n_delay-1)
            fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
            for ax,a,title in zip(axes,[ad[:,iz,:],ad[iy,:,:],ad[:,:,it]],
                                  [f'u_z index={iz}',f'u_y index={iy}',f'delay index={it}']):
                im=ax.imshow(20*np.log10(np.maximum(abs(a)/reference,1e-4)),origin='lower',aspect='auto',vmin=-60,vmax=0,cmap='magma')
                ax.set(title=title,xlabel='Grid index',ylabel='Grid index');fig.colorbar(im,ax=ax,label='dB, direct reference')
            fig.savefig(output/f'{tag}_slices.png',dpi=dpi);plt.close(fig)
        # Show real/imaginary input on a true slice (not only amplitude projections).
        plane=ad if cfg.array=='ula' else ad[:,int(np.argmax(np.sum(abs(ad)**2,axis=(0,2)))),:]
        fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        for ax,part,title in zip(axes,[plane.real,plane.imag],['Real','Imaginary']):
            im=ax.imshow(part/reference,origin='lower',aspect='auto',vmin=-1,vmax=1,cmap='RdBu_r')
            ax.set(title=title,xlabel='Delay grid index',ylabel='Spatial grid index');fig.colorbar(im,ax=ax)
        fig.savefig(output/f'{tag}_complex.png',dpi=dpi);plt.close(fig)
        extra=None
        if pred:
            pp=np.array(pred['prediction']['params']).reshape(-1,len(cfg.grid_shape))
            if 'fitted_gain_real' in pred:
                fitted=np.array(pred['fitted_gain_real'])+1j*np.array(pred['fitted_gain_imag'])
            else:
                fitted,_=fit_gains(o['observed'],pp,cfg)
            recon=synthesize(pp,fitted,cfg)
            volumes=[angle_delay(o['observed'],cfg),angle_delay(recon,cfg),angle_delay(o['observed']-recon,cfg)]
            fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
            for ax,a,title in zip(axes,volumes,['Observed','Predicted paths + LS coefficients','Observed minus reconstruction']):
                a=abs(a) if cfg.array=='ula' else abs(a).max(axis=1)
                im=ax.imshow(20*np.log10(np.maximum(a/reference,1e-4)),origin='lower',aspect='auto',vmin=-60,vmax=0,cmap='magma')
                ax.set(title=title,xlabel='Delay grid index',ylabel='u_y grid index');fig.colorbar(im,ax=ax)
            extra=f'{tag}_reconstruction.png';fig.savefig(output/extra,dpi=dpi);plt.close(fig)
        path_rows=[]
        raw=data.read_raw(meta)[meta['selected_ids']]
        for j in range(len(p)):
            row={'path_source_index':meta['selected_ids'][j], 'delay_ns':p[j,0]*1e9,'uy':p[j,1],
                 'aod_az_deg':raw[j,5],'aod_zenith_deg':raw[j,6], 'gain_amplitude':abs(g[j]),
                 'gain_phase_deg':float(np.rad2deg(np.angle(g[j]))),'power_gain_db':20*np.log10(abs(g[j])),'los':bool(los[j])}
            if cfg.array=='upa':row['uz']=p[j,2]
            path_rows.append(row)
        with (output/f'{tag}_paths.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(path_rows[0]));writer.writeheader();writer.writerows(path_rows)
        dump_json(output/f'{tag}.json',{'metadata':meta,'config':cfg.to_dict(),'paths':path_rows,'sample_scale':o['scale']})
        links.append((tag,meta['id'],extra))
    body=['<!doctype html><meta charset="utf-8"><title>Multipath sample gallery</title>',
          '<style>body{font:16px sans-serif;max-width:1500px;margin:auto}img{max-width:100%}</style>',
          '<h1>Stage-one signal patterns</h1><p>All delays are absolute. Direct and oracle-removal panels share noise and color reference unless explicitly marked. Only source BS/UE positions are shown.</p>']
    for tag,uid,extra in links:
        body += [f'<h2>{html.escape(tag)}: {html.escape(uid)}</h2>',f'<img src="{tag}.png">',
                 f'<p><a href="{tag}.pdf">PDF</a> · <a href="{tag}_paths.csv">Path table</a> · <a href="{tag}.json">Metadata</a></p>',f'<img src="{tag}_complex.png">']
        if data.config.array=='upa':body.append(f'<img src="{tag}_slices.png">')
        if extra:body.append(f'<img src="{extra}">')
    (output/'index.html').write_text('\n'.join(body))
    return [dict(label=label,index=index,id=data.rows[index]['id']) for label,index in selection]
