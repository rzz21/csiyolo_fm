#!/usr/bin/env bash
# Server B: starts a detached tmux job; extra arguments override Python defaults below.
set -euo pipefail
export CSIYOLO_BASE_DIR="${CSIYOLO_BASE_DIR:-/data5/renzhizhen}"
repo="${CSIYOLO_REPO_DIR:-$CSIYOLO_BASE_DIR/csiyolo}"
export CSIYOLO_SCENARIO_ROOT="${CSIYOLO_SCENARIO_ROOT:-$CSIYOLO_BASE_DIR/scenarios}"
export CSIYOLO_TEMP_ROOT="${CSIYOLO_TEMP_ROOT:-$CSIYOLO_BASE_DIR/csiyolo_tmp/multipath_pretrain}"
export CSIYOLO_OUTPUT_ROOT="${CSIYOLO_OUTPUT_ROOT:-$repo/multipath/outputs}"
python_bin="${CSIYOLO_PYTHON:-$CSIYOLO_BASE_DIR/envs/lwm_dmv3_env/bin/python}"
session="${CSIYOLO_TMUX_SESSION:-moment_simplify_parallel_gpu3}"
cd "$repo"
if [[ "${1:-}" != "--worker" ]]; then
    [[ -x "$python_bin" ]] || { echo "Python not found: $python_bin; set CSIYOLO_PYTHON to the server B environment executable." >&2; exit 1; }
    script="$repo/multipath/tools/scripts/pretrain_moment_parallel_server_b_gpu3.sh"
    printf -v command '%q ' env "CSIYOLO_BASE_DIR=$CSIYOLO_BASE_DIR" "CSIYOLO_REPO_DIR=$repo" "CSIYOLO_SCENARIO_ROOT=$CSIYOLO_SCENARIO_ROOT" "CSIYOLO_TEMP_ROOT=$CSIYOLO_TEMP_ROOT" "CSIYOLO_OUTPUT_ROOT=$CSIYOLO_OUTPUT_ROOT" "CSIYOLO_PYTHON=$python_bin" bash "$script" --worker "$@"
    tmux new-session -d -s "$session" "$command"
    tmux set-option -t "$session" remain-on-exit on
    printf 'Started %s; view with: tmux attach -t %s
' "$session" "$session"
    exit 0
fi
shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=3
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export PATH="$(dirname "$python_bin"):$PATH"
exec "$python_bin" multipath/tools/pretrain_parallel.py \
    --pipeline all-path \
    --cluster-target moment-equivalent --moment-order 2 --moment-selection nmse \
    --cluster-route simplify --delay-window-policy input \
    --scenario-root "$CSIYOLO_SCENARIO_ROOT" \
    --temp-root "$CSIYOLO_TEMP_ROOT" --output-dir "$CSIYOLO_OUTPUT_ROOT" \
    --device cuda:0 --threads 2 --seed 42 \
    --slots 2 --cluster-delay-bins 1 --cluster-spatial-bins 1 \
    --moment-exhaustive-limit 2000 --moment-random-starts 5 \
    --coarse-epochs 50 --fine-truth-epochs 50 --fine-predicted-epochs 30 \
    --coarse-batch-size 128 --fine-batch-size 128 \
    --fine-width 32 --fine-conf-thres 0.5 --fine-complex-gain-loss-weight 0.2 \
    --lr 0.001 --lr-schedule cosine \
    --input-device gpu --gpu-input-batch-size 32 \
    --fine-truth-eval-every 5 --val-sample-num -1 \
    --stop-after fine_predicted \
    --simplify-epochs 30 --simplify-batch-size 32 \
    "$@"
