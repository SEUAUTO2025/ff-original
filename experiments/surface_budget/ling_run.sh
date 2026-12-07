#!/bin/bash
set -eo pipefail
cd /root/autodl-tmp
source <(sed '/exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
out=outputs/surface_budget/ling
mkdir -p "$out"
echo waiting > "$out/status"
exec 9>/tmp/lingbot_research_gpu.lock
flock 9
echo running > "$out/status"
trap 'echo failed > "$out/status"' ERR
"$PYTHON" -u experiments/surface_budget/ling_exp.py --reps 2 > "$out/log" 2>&1
echo complete > "$out/status"
