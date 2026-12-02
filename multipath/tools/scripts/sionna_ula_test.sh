#!/usr/bin/env bash
# Usage: bash sionna_ula_test.sh /path/to/threshold_nms/TIMESTAMP/best.json
# Freeze validation-selected settings, then evaluate test with final complex LS.
set -euo pipefail
BEST_JSON="$(realpath "${1:?Pass the validation sweep best.json}")"
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export OPENBLAS_NUM_THREADS=2
python - "$BEST_JSON" <<'PY'
import json
import subprocess
import sys
from pathlib import Path
best_path = Path(sys.argv[1])
runs = json.loads(best_path.read_text())['runs']
assert {r['method'] for r in runs} == {'direct', 'oracle', 'cancel'}
for row in runs:
    assert row['split'] == 'val'
    assert '/sionna_munich/ula/' in row['checkpoint']
    subprocess.run([
        sys.executable, 'multipath/tools/infer.py',
        '--checkpoint', row['checkpoint'], '--split', 'test',
        '--conf-thres', str(row['conf_thres']),
        '--nms-distance', str(row['nms_distance']),
        '--max-detections', '50', '--batch-size', '4', '--device', 'cuda:0',
        '--sample-num', '-1', '--fit-complex-gain',
    ], check=True)
# LOS is a top-1 head; confidence/NMS sweep does not apply to this head.
subprocess.run([
    sys.executable, 'multipath/tools/infer.py',
    '--checkpoint', 'multipath/outputs/train/sionna_munich/ula/los/20261028_202431/best.pt',
    '--split', 'test', '--device', 'cuda:0', '--batch-size', '4',
    '--sample-num', '-1', '--fit-complex-gain',
], check=True)
PY
