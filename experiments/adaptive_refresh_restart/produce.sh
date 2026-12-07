#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
out=outputs/adaptive_refresh_restart/banks
# A failed invariant must remain visible; never imply completion from process exit alone.
trap 'code=$?; if [ "$code" -ne 0 ]; then echo "BANK_PRODUCTION_FAILED code=$code" >> "$out/run.log"; fi' EXIT
bash experiments/key4_effect_v2/bench_start.sh experiments/adaptive_refresh_restart/build_banks.py >> "$out/run.log" 2>&1
test -f "$out/GPU_done"
