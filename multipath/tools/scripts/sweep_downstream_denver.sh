#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${1:-0}"
if [ "$#" -gt 0 ]; then shift; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONFAULTHANDLER=1
root="${CSIYOLO_OUTPUT_ROOT:-multipath/outputs}"
run="$root/train/deepmimov3_true_grid15/ula/cluster_direct_all-path_moment2_nmse_regions_parallel/20261209_202122"
data="$root/data/deepmimov3_city18/paths/20261228_144955"
exec taskset -c 0,2-23 python -u multipath/tools/sweep_downstream_denver.py \
    --run "$run" --data-dir "$data" --device cuda:0 "$@"
