#!/bin/bash
set -eo pipefail
cd /root/autodl-tmp
source <(sed '/exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
out=outputs/surface_budget/ling
echo waiting > "$out/memory_status"
exec 9>/tmp/lingbot_research_gpu.lock
flock 9
echo running > "$out/memory_status"
trap 'echo failed > "$out/memory_status"' ERR
"$PYTHON" -u experiments/surface_budget/ling_exp.py --memory --reps 2 > "$out/memory.log" 2>&1
echo complete > "$out/memory_status"
