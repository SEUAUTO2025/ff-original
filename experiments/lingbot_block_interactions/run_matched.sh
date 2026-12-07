#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
out=outputs/lingbot_block_interactions
study=experiments/lingbot_block_interactions
while [[ ! -s "$out/layout_selection.json" ]]; do sleep 5; done
/root/miniconda3/envs/abot-lite/bin/python "$study/matched_layouts.py" freeze
if [[ $(/root/miniconda3/envs/abot-lite/bin/python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$out/matched_layouts.json") == 0 ]]; then exit 0; fi
while [[ ! -f "$out/timing.log" ]]; do sleep 5; done
bash "$study/cross_run.sh" --group multi --split all --layouts "$out/matched_layouts.json"
