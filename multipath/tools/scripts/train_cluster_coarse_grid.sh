#!/usr/bin/env bash
# Usage: bash train_cluster_coarse_grid.sh ula 0 [epochs=100] [batch_size=8]
# Each invocation runs 36 workflows sequentially, stopping after coarse.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
ARRAY="${1:?Choose ula or upa}"
GPU_ID="${2:?Provide physical GPU index}"
EPOCHS="${3:-100}"
BATCH_SIZE="${4:-8}"
case "$ARRAY" in
  ula) SHAPE=(64 1); DMV3_LOS=20261027_172347; SIONNA_LOS=20261028_202431 ;;
  upa) SHAPE=(32 32); DMV3_LOS=20261027_201014; SIONNA_LOS=20261028_215331 ;;
  *) echo 'First argument must be ula or upa' >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export OPENBLAS_NUM_THREADS=2
for SCENE in deepmimov3_city18 sionna_munich; do
  if [[ "$SCENE" == deepmimov3_city18 ]]; then
    DATA_DIR=multipath/outputs/data/city18_random
    LOS_CHECKPOINT="multipath/outputs/train/$SCENE/$ARRAY/los/$DMV3_LOS/best.pt"
  else
    DATA_DIR=multipath/outputs/data/sionna_munich/paths/20261028_154849
    LOS_CHECKPOINT="multipath/outputs/train/$SCENE/$ARRAY/los/$SIONNA_LOS/best.pt"
  fi
  for LABEL in medoid_ls strongest_ls virtual_ls; do
    for INPUT in direct oracle estimated; do
      case "$INPUT" in
        direct) ROLE_ARGS=(--model-role all-path) ;;
        oracle) ROLE_ARGS=(--model-role nlos --los-source oracle) ;;
        estimated) ROLE_ARGS=(--model-role nlos --los-source estimated --los-checkpoint "$LOS_CHECKPOINT") ;;
      esac
      for ROUTE in direct simplify; do
        echo "Training scene=$SCENE array=$ARRAY label=$LABEL input=$INPUT route=$ROUTE physical_gpu=$GPU_ID epochs_per_stage=$EPOCHS"
        python multipath/tools/train.py \
          --cluster-mode --cluster-route "$ROUTE" \
          --cluster-stage all --stop-after coarse \
          --data-dir "$DATA_DIR" --scene-tag "$SCENE" \
          --array "$ARRAY" --bs-shape "${SHAPE[@]}" \
          --bandwidth-hz 102400000 --n-sc 1024 --n-delay 128 \
          --power-threshold-db 20 --max-paths 0 --no-separable-only \
          --noise-snr-db none --seed 42 \
          --cluster-label "$LABEL" --cluster-delay-bins 1 --cluster-spatial-bins 1 \
          "${ROLE_ARGS[@]}" \
          --hidden-width 8 --slots 2 --enable-amp-pred \
          --region-loss-weight 1 --patch-context-bins 2 \
          --coarse-conf-thres 0.05 --coarse-nms-distance 0.5 --coarse-max-detections 50 \
          --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --lr 0.001 --weight-decay 0.0001 \
          --sample-num -1 --val-sample-num -1 --num-workers 0 --threads 2 \
          --device cuda:0
      done
    done
  done
done
