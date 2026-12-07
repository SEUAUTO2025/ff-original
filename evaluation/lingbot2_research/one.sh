#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
policy=$1
sequence=$2
run=${3:-r1}
out=outputs/lingbot2_research/$run/$policy/$sequence
manifest=evaluation/lingbot2_vs_abot_20261130/data/$sequence/manifest.json
mkdir -p "$out"
(
  flock -x 9
  if [[ ! -f "$out/inference.json" ]]; then
    bash evaluation/lingbot2_research/worker.sh "$policy" --model lingbot2 --manifest "$manifest" --output "$out" > "$out/infer.log" 2>&1
  fi
) 9>/tmp/lingbot_research_gpu.lock
if [[ ! -f "$out/metrics.json" ]]; then
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 env/abot-recon/bin/python evaluation/lingbot2_vs_abot_20261130/score.py --manifest "$manifest" --output "$out" > "$out/score.log" 2>&1
fi
