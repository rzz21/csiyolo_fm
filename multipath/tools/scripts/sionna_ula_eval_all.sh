#!/usr/bin/env bash
# Run the complete validation grid with LS, then test validation-selected settings.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
RUN_ID="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
bash multipath/tools/scripts/sionna_ula_sweep.sh --run-id "$RUN_ID"
bash multipath/tools/scripts/sionna_ula_test.sh \
  "multipath/outputs/test/sionna_munich/ula/threshold_nms/$RUN_ID/best.json"
