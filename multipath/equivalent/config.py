from . import enabled

def add_args(p):
    p.add_argument('--cluster-target',choices=['true-paths','moment-equivalent'],default='true-paths')
    p.add_argument('--moment-order',type=int,choices=[1,2],default=2)
    p.add_argument('--moment-selection',choices=['qr','max-volume','nmse'],default='nmse')
    p.add_argument('--moment-exhaustive-limit',type=int,default=2000)
    p.add_argument('--moment-random-starts',type=int,default=5)
    p.add_argument('--fine-complex-gain-loss-weight',type=float,default=.2)

def configure(args,explicit=()):
    if not enabled(args):return args
    if not getattr(args,'cluster_mode',True):raise ValueError('moment-equivalent requires --cluster-mode')
    if getattr(args,'array','ula')!='ula':raise ValueError('moment-equivalent currently supports ULA only')
    required={'path_sector':'all','input_power_threshold_db':None,'target_power_threshold_db':None,'delay_window_policy':'input'}
    for key,value in required.items():
        if '--'+key.replace('_','-') in explicit and getattr(args,key)!=value:raise ValueError(f'Moment targets require {key}={value}')
        setattr(args,key,value)
    capacity=3 if args.moment_order==1 else 6
    if '--fine-max-paths' not in explicit and not getattr(args,'moment_configured',False):args.fine_max_paths=capacity
    if args.fine_max_paths<capacity:raise ValueError(f'Moment order {args.moment_order} requires fine-max-paths >= {capacity}')
    if args.moment_exhaustive_limit<1 or args.moment_random_starts<0 or args.fine_complex_gain_loss_weight<0:raise ValueError('Invalid moment configuration')
    args.coarse_target='region-center-v1'
    args.moment_configured=True
    return args

KEYS=['cluster_target','moment_order','moment_selection','moment_exhaustive_limit','moment_random_starts','fine_complex_gain_loss_weight']

def check_checkpoint(state,args):
    old=state['args']
    if old.get('cluster_target','true-paths')!=getattr(args,'cluster_target','true-paths'):raise ValueError('Checkpoint cluster target differs')
    if enabled(args):
        if old.get('coarse_target')!='region-center-v1':raise ValueError('This checkpoint uses the previous representative-ray coarse head; retrain coarse for region-center mode')
        for k in KEYS[1:-1]:
            if old.get(k)!=getattr(args,k):raise ValueError(f'Checkpoint differs: {k}')
