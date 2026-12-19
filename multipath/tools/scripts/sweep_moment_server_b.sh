#!/usr/bin/env bash
set -euo pipefail
route=${1:?usage: bash sweep_moment_server_b.sh direct|simplify GPU [extra args]}
gpu=${2:?specify a physical GPU index}
shift 2
case "$route" in
    direct|simplify) ;;
    *) echo "Expected direct or simplify" >&2; exit 2 ;;
esac
export CSIYOLO_BASE_DIR="${CSIYOLO_BASE_DIR:-/data5/renzhizhen}"
export CSIYOLO_TEMP_ROOT="${CSIYOLO_TEMP_ROOT:-$CSIYOLO_BASE_DIR/csiyolo_tmp/multipath_pretrain}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
run="multipath/outputs/train/deepmimov3_true_grid15/ula/cluster_${route}_all-path_moment2_nmse_regions_parallel/20261209_202122"
exec "${CSIYOLO_PYTHON:-$CSIYOLO_BASE_DIR/envs/lwm_dmv3_env/bin/python}" -u multipath/tools/sweep_pretrain_fine_truth.py --run "$run" --fine-stage fine_truth --device cuda:0 "$@"
