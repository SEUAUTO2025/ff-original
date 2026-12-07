#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
out=outputs/lingbot_block_interactions
study=experiments/lingbot_block_interactions
while [[ ! -f "$out/timing.log" ]]; do sleep 5; done
bash "$study/cross_run.sh" --group multi --split all --layouts "$out/directional_layouts.json"
while [[ ! -f "$out/score_stop" ]]; do
    OPENBLAS_NUM_THREADS=1 /root/miniconda3/envs/abot-lite/bin/python "$study/directional_select.py" report
    if [[ -f "$out/directional_check.csv" && $(wc -l < "$out/directional_check.csv") -eq 21 ]]; then break; fi
    sleep 5
done
