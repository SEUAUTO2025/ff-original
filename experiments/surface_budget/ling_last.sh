#!/bin/bash
set -eo pipefail
cd /root/autodl-tmp
source <(sed '/exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
out=outputs/surface_budget/ling
echo waiting > "$out/last_status"
exec 9>/tmp/lingbot_research_gpu.lock
flock 9
echo running > "$out/last_status"
trap 'echo failed > "$out/last_status"' ERR
"$PYTHON" -u experiments/surface_budget/ling_exp.py --last --reps 2 > "$out/last.log" 2>&1
echo complete > "$out/last_status"
