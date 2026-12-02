#!/usr/bin/env bash
# Run in lwm_dmv3_env. Extra arguments override sweep_infer.py defaults below.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export OPENBLAS_NUM_THREADS=2
python multipath/tools/sweep_infer.py \
  --checkpoints \
    multipath/outputs/train/sionna_munich/ula/direct/20261028_201124/best.pt \
    multipath/outputs/train/sionna_munich/ula/oracle/20261028_203017/best.pt \
    multipath/outputs/train/sionna_munich/ula/cancel/20261028_204334/best.pt \
  --conf-thresholds 0.05 0.10 0.15 0.20 0.30 0.40 0.50 \
  --nms-distances 0.5 0.75 1.0 1.5 \
  --device cuda:0 --batch-size 4 --sample-num -1 \
  --max-detections 50 --fit-complex-gain "$@"
