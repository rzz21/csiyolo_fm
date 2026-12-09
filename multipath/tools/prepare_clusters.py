"""Prepare coherent equivalent-ray labels without storing dense CSI."""
import argparse
from collections import Counter
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multipath.common import add_data_args,config_from_args,dump_json
from multipath.data.dataset import dataset_from_args
from multipath.clusters.config import add_cluster_args,validate
from multipath.clusters.labels import LabelStore


def parse_args():
    p=argparse.ArgumentParser(description=__doc__);add_data_args(p);add_cluster_args(p)
    p.add_argument('--model-role',choices=['all-path','nlos'],default=None)
    p.add_argument('--split',choices=['all','train','val','test'],default='all')
    a=p.parse_args()
    from multipath.equivalent.config import configure
    configure(a,sys.argv[1:])
    a.model_role=a.model_role or ('all-path' if a.los_mode=='direct' else 'nlos');validate(a)
    return a


def main():
    args=parse_args();data=dataset_from_args(args,config_from_args(args),args.split);store=LabelStore(data,args);hist=Counter();errors=[];absolute=0.;energy=0.
    for i in range(len(data)):
        for g in store.get(data,i)['groups']:
            from multipath.equivalent import enabled
            hist[g['num_paths']]+=1;energy+=g['energy']
            e=g['equivalent']['nmse'] if enabled(args) else g['equivalent_nmse']
            absolute+=(e*g['energy'] if enabled(args) else g['equivalent_error'])
            if e is not None:errors.append(e)
    import numpy as np
    report={'channels':len(data),'split':args.split,'group_size_histogram':dict(hist),'group_nmse_quantiles':np.quantile(errors,[0,.5,.9,1]).tolist() if errors else [],
            'sum_group_error_over_sum_group_energy':absolute/energy if energy else None,
            'note':'Per-group coherent response errors; ratio is not full-channel NMSE (cross terms between groups).'}
    dump_json(store.path/f'analysis_{args.split}.json',report);dump_json(store.path/'prepare_args.json',vars(args));print(store.path);print(report)


if __name__=='__main__':main()
