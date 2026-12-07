#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
out=outputs/lingbot_block_interactions
exp=experiments/lingbot_block_interactions
py=/root/miniconda3/envs/abot-lite/bin/python
export OPENBLAS_NUM_THREADS=1
while :; do
    if "$py" "$exp/promote_directional.py" gate; then break; else status=$?; fi
    if [[ $status != 3 ]]; then exit "$status"; fi
    sleep 5
done
if [[ $("$py" -c 'import json,sys;print(len(json.load(open(sys.argv[1]))))' "$out/directional_promotion/layouts.json") == 0 ]]; then exit 0; fi
while [[ $(rg -c '^done pair ' "$out/pairs_confirm.log" 2>/dev/null || true) != 6 ]]; do sleep 5; done
while [[ $(find "$out/timing" -name rep1.npz | wc -l) != 6 ]]; do sleep 5; done
bash "$exp/time_confirm.sh" "$out/directional_promotion/layouts.json" "$out/directional_promotion"
"$py" "$exp/promote_directional.py" summarize
