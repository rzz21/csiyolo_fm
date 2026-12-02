"""Sionna RT 2.2 single-bounce, reference-antenna path export (lazy dependency)."""
from collections import Counter
from pathlib import Path
import shutil
import time
import numpy as np
from ..physics import directions

EXTRA_FIELDS = ['interaction_x_m', 'interaction_y_m', 'interaction_z_m',
                'interaction_type', 'object_id', 'doppler_hz', 'global_aod_az_deg']


def extract_raw(paths, n_rx, yaw_deg, tx_power_dbm):
    """Keep baseband carrier phase once; all synthetic reference antennas are 1x1."""
    coefficient, delays = paths.cir(normalize_delays=False, out_type='numpy')
    gain = np.asarray(coefficient).reshape(n_rx,-1)
    tau = np.asarray(delays).reshape(n_rx,-1)
    valid = paths.valid.numpy().reshape(n_rx,-1) & (tau>=0) & (abs(gain)>0)
    angles = {name: getattr(paths,name).numpy().reshape(n_rx,-1) for name in ['phi_r','theta_r','phi_t','theta_t']}
    doppler=paths.doppler.numpy().reshape(n_rx,-1)
    interactions=paths.interactions.numpy()
    depth=interactions.shape[0]
    if depth:
        interaction=interactions.reshape(depth,n_rx,-1)[0]
        vertices=paths.vertices.numpy().reshape(depth,n_rx,-1,3)[0]
        objects=paths.objects.numpy().reshape(depth,n_rx,-1)[0]
    else:
        interaction=np.zeros_like(tau);vertices=np.zeros((*tau.shape,3));objects=np.full_like(tau,-1)
    for i in range(n_rx):
        ids=np.flatnonzero(valid[i]);g=gain[i,ids];kind=interaction[i,ids]
        vertex=vertices[i,ids].copy();vertex[kind==0]=0 # No physical interaction point on LOS.
        obj=objects[i,ids].astype(float);obj[kind==0]=-1
        global_phi=np.rad2deg(angles['phi_t'][i,ids])
        local_phi=(global_phi-yaw_deg+180)%360-180
        yield np.column_stack([np.rad2deg(np.angle(g)),tau[i,ids],tx_power_dbm+20*np.log10(abs(g)),
                               np.rad2deg(angles['phi_r'][i,ids]),np.rad2deg(angles['theta_r'][i,ids]),
                               local_phi,np.rad2deg(angles['theta_t'][i,ids]),kind==0,
                               vertex,kind,obj,doppler[i,ids],global_phi])


class CitySampler:
    def __init__(self,args):
        self.args=args;self.counts=Counter();self.hist={k:Counter() for k in ['raw','front','front_20db']}
        self.power=[];self.back_fraction=[];self.raw_los=0;self.front_los=0;self.selected_los=0
        self.cfr_errors=[];self.geometry_errors=[];self.timings=[];self.positions=[];self.los_flags=[];self.path_counts=[]

    def __iter__(self):
        import sionna.rt as rt
        import mitsuba as mi
        a=self.args
        original=Path(getattr(rt.scene,a.scene))
        folder=Path(a.scenario_root)/'sionna'/a.scene
        if not folder.exists():
            shutil.copytree(original.parent,folder)
        scene=rt.load_scene(str(folder/original.name),merge_shapes=True)
        scene.frequency=a.frequency_hz
        scene.tx_array=rt.PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
        scene.rx_array=rt.PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
        scene.add(rt.Transmitter(name='bs',position=a.tx_position))
        solver=rt.PathSolver(deterministic=True)
        rng=np.random.default_rng(a.seed);accepted=0;attempted=0;batch=0
        ztop=float(np.asarray(scene.mi_scene.bbox().max)[2])+10
        xmin,xmax,ymin,ymax=a.rx_bounds
        begin=time.perf_counter()
        while accepted<a.num_samples and attempted<a.max_candidates:
            count=min(a.batch_size,a.max_candidates-attempted)
            xy=rng.uniform([xmin,ymin],[xmax,ymax],(count,2))
            # Vertical visibility excludes buildings/roofs: only near-ground first hits qualify.
            origin=mi.Point3f(xy[:,0],xy[:,1],np.full(count,ztop))
            hit=scene.mi_scene.ray_intersect(mi.Ray3f(origin,mi.Vector3f(0,0,-1)))
            ground=np.asarray(hit.p.z)
            outdoor=np.asarray(hit.is_valid()) & (abs(ground-a.ground_z)<=a.ground_tolerance_m)
            self.counts['sampled_positions']+=count;self.counts['excluded_roof_or_no_ground']+=int((~outdoor).sum())
            positions=np.column_stack([xy[outdoor],ground[outdoor]+a.ue_height_m])
            attempted+=count
            if not len(positions): continue
            for i,pos in enumerate(positions):scene.add(rt.Receiver(name=f'ue{i}',position=pos.tolist()))
            before=time.perf_counter()
            paths=solver(scene=scene,max_depth=1,los=True,specular_reflection=True,
                         diffuse_reflection=False,refraction=False,diffraction=False,synthetic_array=True,
                         samples_per_src=a.samples_per_src,max_num_paths_per_src=a.max_num_paths_per_src,seed=a.seed+batch)
            raw_rows=list(extract_raw(paths,len(positions),a.bs_yaw_deg,a.tx_power_dbm))
            self.timings.append(time.perf_counter()-before)
            # Check conversion against native Sionna CFR at a few frequencies, all paths retained.
            f=np.array([0.,1e5,25.6e6,51.2e6,102.3e6],dtype=np.float32)
            reference=np.asarray(paths.cfr(frequencies=f,normalize_delays=False,normalize=False,out_type='numpy')).reshape(len(positions),-1)
            for i,raw in enumerate(raw_rows):
                if not len(raw):continue
                g=10**((raw[:,2]-a.tx_power_dbm)/20)*np.exp(1j*np.deg2rad(raw[:,0]))
                h=g@np.exp(-2j*np.pi*raw[:,1,None]*f[None,:])
                rel=float(np.sum(abs(h-reference[i])**2)/max(np.sum(abs(reference[i])**2),1e-30))
                self.cfr_errors.append(rel)
                v=raw[:,8:11];los=raw[:,7]==1
                length=np.where(los,np.linalg.norm(positions[i]-a.tx_position),
                                np.linalg.norm(v-np.array(a.tx_position),axis=1)+np.linalg.norm(v-positions[i],axis=1))
                self.geometry_errors.extend(abs(length-299792458.*raw[:,1]).tolist())
            if self.cfr_errors and max(self.cfr_errors)>1e-4:
                raise ValueError('Exported path parameters do not reproduce native Sionna reference-antenna CFR')
            for i,raw in enumerate(raw_rows):
                if accepted>=a.num_samples:break
                self.counts['traced_channels']+=1;uid=batch*a.batch_size+i
                self.hist['raw'][len(raw)]+=1
                if not len(raw):
                    self.counts['empty_channels']+=1;continue
                self.raw_los+=int(np.any(raw[:,7]==1))
                front=directions(raw)[:,0]>=0
                self.counts['raw_paths']+=len(raw);self.counts['back_paths']+=int((~front).sum())
                powers=10**((raw[:,2]-a.tx_power_dbm)/10)
                self.back_fraction.append(float(powers[~front].sum()/powers.sum()))
                self.power.extend(raw[:,2].tolist());self.hist['front'][int(front.sum())]+=1
                if not front.any():self.counts['back_only_channels']+=1;continue
                kept=front & (raw[:,2]>=raw[front,2].max()-20)
                self.hist['front_20db'][int(kept.sum())]+=1
                self.front_los+=int(np.any(raw[front,7]==1));self.selected_los+=int(np.any(raw[kept,7]==1))
                accepted+=1
                pos=positions[i];self.positions.append(pos.tolist());self.los_flags.append(bool(np.any(raw[:,7]==1)));self.path_counts.append(len(raw))
                yield {'id':f'{a.scene}/bs1/channels/ue{uid}', 'user_id':uid,'scenario':a.scene,'bs':1,
                       'polarization':'V','source':str(folder/original.name),'tx':a.tx_position,'rx':pos.tolist(),
                       'carrier_hz':a.frequency_hz,'tx_power_dbm':a.tx_power_dbm,
                       'distance_m':float(np.linalg.norm(pos-a.tx_position)),
                       'pathloss_db':float(-10*np.log10(powers.sum())),
                       'bs_yaw_deg':a.bs_yaw_deg,'raw':raw}
            for i in range(len(positions)):scene.remove(f'ue{i}')
            batch+=1
            print(f'batch={batch} accepted={accepted}/{a.num_samples} candidates={attempted} trace_seconds={self.timings[-1]:.3f}',flush=True)
        self.seconds=time.perf_counter()-begin
        self.counts['stored_channels']=accepted
        self.complete=accepted==a.num_samples

    def summary(self):
        c=dict(self.counts)
        return {'counts':c,'requested_channels':self.args.num_samples,'complete':self.complete,
                'los_channels':{'raw_nonempty':self.raw_los,'retained_front':self.front_los,'retained_front_20db':self.selected_los},
                'path_count_histograms':{k:dict(sorted(v.items())) for k,v in self.hist.items()},
                'back_path_fraction':c.get('back_paths',0)/max(c.get('raw_paths',0),1),
                'back_power_fraction_quantiles_0_50_90_100':np.percentile(self.back_fraction,[0,50,90,100]).tolist() if self.back_fraction else [],
                'path_received_power_dbm_quantiles_0_10_50_90_100':np.percentile(self.power,[0,10,50,90,100]).tolist() if self.power else [],
                'max_reference_cfr_nmse':max(self.cfr_errors,default=0.),
                'max_geometry_length_error_m':max(self.geometry_errors,default=0.),
                'total_seconds':self.seconds,'trace_batch_seconds':self.timings,
                'valid_channels_per_second':c['stored_channels']/self.seconds,
                'notes':'Histogram raw includes empty traced channels; front includes zero for back-only. front_20db is diagnostic; shards preserve all rays of accepted channels. LOS vertex is zero padding, object_id=-1. Power fractions use sum of path powers, not coherent CSI energy.'}
