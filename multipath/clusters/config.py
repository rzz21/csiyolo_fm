"""CLI shared by the cluster preparation and training entrypoints."""
def add_cluster_args(p):
    from multipath.equivalent.config import add_args
    add_args(p)
    p.add_argument('--cluster-mode', action='store_true', help='Enable cluster pipeline; default retains the original detector.')
    p.add_argument('--cluster-label', choices=['strongest_ls','medoid_ls','virtual_ls','power_weighted'], default='medoid_ls')
    p.add_argument('--cluster-delay-bins', type=float, default=1.)
    p.add_argument('--cluster-spatial-bins', type=float, default=1.)
    p.add_argument('--cluster-label-dir', default='', help='Prepared labels; default dataset/clusters/array/config hash.')
    p.add_argument('--cluster-route', choices=['simplify','direct'], default='direct')
    p.add_argument('--cluster-stage', choices=['all','simplify','coarse','fine'], default='all')
    p.add_argument('--stop-after', choices=['simplify','coarse','fine_truth','fine_predicted'], default=None, help='With --cluster-stage all, train through this stage in one directory, then stop.')
    p.add_argument('--simplify-checkpoint', default='')
    p.add_argument('--coarse-checkpoint', default='')
    p.add_argument('--region-source', choices=['truth','predicted'], default='truth')
    p.add_argument('--patch-context-bins', type=int, default=2)
    p.add_argument('--region-jitter-bins', type=int, default=1, help='Train truth regions: independent uniform integer shift in [-J,J] on each axis.')
    p.add_argument('--fine-max-paths', type=int, default=3)
    p.add_argument('--fine-width', type=int, default=32)
    p.add_argument('--fine-conf-thres', type=float, default=.5)
    p.add_argument('--region-loss-weight', type=float, default=1.)
    p.add_argument('--coarse-conf-thres', type=float, default=.05)
    p.add_argument('--coarse-nms-distance', type=float, default=.5)
    p.add_argument('--coarse-max-detections', type=int, default=50)


def validate(args):
    from multipath.equivalent.config import configure
    configure(args)
    if min(args.cluster_delay_bins,args.cluster_spatial_bins)<=0:
        raise ValueError('Cluster span thresholds must be positive')
    if min(args.patch_context_bins,args.region_jitter_bins)<0 or args.fine_max_paths<1 or args.fine_width<4 or args.fine_width%4:
        raise ValueError('Context/jitter must be nonnegative integers; fine width a positive multiple of 4')
    if not 0<=args.fine_conf_thres<=1 or not 0<=args.coarse_conf_thres<=1 or args.coarse_nms_distance<0 or args.coarse_max_detections<1:
        raise ValueError('Invalid confidence/NMS/candidate settings')
