"""LWM ADPL true-grid users, raw rays only: no full dataset CSI allocation."""
from pathlib import Path
import numpy as np
import DeepMIMOv3
from DeepMIMOv3.generator import find_users_from_rows
from .deepmimo_v3 import iter_links

SCENARIOS = {
 'O1_3p5':(4,0,5203), 'Boston5G_3p5':(1,812,1622), 'asu_campus1':(1,0,321),
 'city_0_newyork':(1,0,44),'city_1_losangeles':(1,0,57),'city_2_chicago':(1,0,56),
 'city_3_houston':(1,0,62),'city_4_phoenix':(1,0,79),'city_5_philadelphia':(1,0,96),
 'city_6_miami':(1,0,80),'city_8_dallas':(1,0,83),'city_9_sanfrancisco':(1,0,79),
 'city_10_austin':(1,0,102),'city_13_columbus':(1,0,71),'city_17_seattle':(1,0,74)}


def scenario_info(root, scenario):
    folder=Path(root)/scenario; bs,start,stop=SCENARIOS[scenario]
    modern=(folder/'params.mat').exists()
    if modern:
        from DeepMIMOv3.raytracing_v3 import load_scenario_params
        meta=load_scenario_params(str(folder/'params.mat'))
    else:
        from DeepMIMOv3.raytracing_v2 import load_scenario_params
        meta=load_scenario_params(str(folder/(scenario+'.params.mat')))
    params=DeepMIMOv3.default_params();params['scenario_params']=meta;params['user_rows']=np.arange(start,stop)
    ids=np.sort(find_users_from_rows(params))
    return meta,ids,bs,modern


def iter_true_grid(root, scenario):
    meta,ids,bs,modern=scenario_info(root,scenario)
    allowed=np.zeros(int(ids.max())+1,dtype=bool);allowed[ids]=True
    if modern:
        for item in iter_links(root,scenario,[bs]):
            uid=item['user_id']
            if uid<len(allowed) and allowed[uid]:yield item
        return
    from DeepMIMOv3.raytracing_v2 import load_ray_data,load_bs_loc
    prefix=str(Path(root)/scenario/scenario)
    ray=load_ray_data(prefix,bs);tx=load_bs_loc(prefix,bs);pointer=1
    for uid in range(len(allowed)):
        pointer+=1;count=int(ray['DoD'][pointer]);pointer+=1
        if allowed[uid]:
            dod=ray['DoD'][pointer:pointer+count*4].reshape(-1,4)
            doa=ray['DoA'][pointer:pointer+count*4].reshape(-1,4)
            cir=ray['CIR'][pointer:pointer+count*4].reshape(-1,4)
            raw=np.zeros((count,8),dtype=np.float64)
            if count:
                raw[:,:3]=cir[:,1:4];raw[:,2]+=30 # source dBW -> dBm, matching DeepMIMO reader
                raw[:,3:5]=doa[:,1:3];raw[:,5:7]=dod[:,1:3]
                raw[0,7]=int(ray['LoS'][uid+1]==1)
            yield dict(id=f'{scenario}/bs{bs}/channels/ue{uid}',user_id=uid,scenario=scenario,bs=bs,polarization='channels',
                source=prefix,rx=ray['Loc'][uid,1:4].tolist(),tx=tx.tolist(),carrier_hz=float(meta['carrier_freq']),
                tx_power_dbm=float(meta['tx_power']),pathloss_db=float(ray['PL'][uid,1]),distance_m=float(ray['PL'][uid,0]),raw=raw)
        pointer+=count*4
