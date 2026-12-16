#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_DIR"
PYTHON_BIN="${CSIYOLO_PYTHON:-${CSIYOLO_BASE_DIR:-/home/zhizhen}/miniconda3/envs/lwm_dmv3_env/bin/python}"
export CUDA_VISIBLE_DEVICES=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
exec "$PYTHON_BIN" multipath/tools/sweep_pretrain_fine_truth.py \
  --run multipath/outputs/train/deepmimov3_true_grid15/ula/cluster_param_estimated_medoid_pretrain/20261122_215741 \
  --device cuda:0 --sample-num -1 --fit-complex-gain \
  --thresholds 0.01 0.03 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.6 0.7 0.8 \
  "$@"
