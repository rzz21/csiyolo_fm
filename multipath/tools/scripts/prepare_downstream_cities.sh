#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
for city in city_7_sandiego city_11_santaclara city_12_fortworth city_15_indianapolis city_18_denver city_19_oklahoma; do
    python multipath/tools/prepare.py --scenario "$city" --bs 1 2 3 --path-sector all \
        --split-mode ue-random --split-ratios .7 .1 .2 --split-seed 42 "$@"
done
