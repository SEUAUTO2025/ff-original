#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
out=outputs/lingbot_block_interactions
run=experiments/lingbot_block_interactions/cross_run.sh
layouts=$1
dest=${2:-$out}
mapfile -t scenes < <(/root/miniconda3/envs/abot-lite/bin/python -c 'import json,sys;print("\n".join(k for k,v in json.load(open(sys.argv[1]))["scenes"].items() if v["split"]=="confirm"))' "$out/sampling.json")
[[ ${#scenes[@]} == 6 ]]
for scene in "${scenes[@]}"; do
    if [[ -s "$dest/timing/$scene/rep0.npz" && -s "$dest/timing/$scene/rep1.npz" ]]; then continue; fi
    bash "$run" --group timing --split confirm --scene "$scene" --layouts "$layouts" --timing-out "$dest" >> "$dest/timing.log" 2>&1
done
