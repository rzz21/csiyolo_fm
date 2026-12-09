"""Moment-equivalent cluster targets; opt-in, independent of legacy ray targets."""
def enabled(args):
    return getattr(args, 'cluster_target', 'true-paths') == 'moment-equivalent'
