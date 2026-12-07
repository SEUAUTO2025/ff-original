#!/bin/bash
set -eo pipefail
cd /root/autodl-tmp
source <(sed '/exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
out=outputs/surface_budget/ling
echo waiting > "$out/extra_status"
exec 9>/tmp/lingbot_research_gpu.lock
flock 9
echo running > "$out/extra_status"
trap 'echo failed > "$out/extra_status"' ERR
"$PYTHON" -u experiments/surface_budget/ling_exp.py --extra --reps 2 > "$out/extra.log" 2>&1
echo complete > "$out/extra_status"
