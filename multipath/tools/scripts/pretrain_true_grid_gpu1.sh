#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export CUDA_VISIBLE_DEVICES=1
export OPENBLAS_NUM_THREADS=2
python multipath/tools/pretrain.py --pipeline estimated "$@"
