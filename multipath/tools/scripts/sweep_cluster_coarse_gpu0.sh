#!/usr/bin/env bash
# Usage: bash sweep_cluster_coarse_gpu0.sh [ula|upa|all] [deepmimov3_city18|sionna_munich|all] [extra Python args]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
ARRAY="${1:-ula}"
SCENE="${2:-all}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=2
python multipath/tools/sweep_cluster_coarse.py --array "$ARRAY" --scene "$SCENE" --device cuda:0 "$@"
