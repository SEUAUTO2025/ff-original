#!/bin/bash
set -eo pipefail
cd /root/autodl-tmp
source <(sed '/exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
exec 8>/tmp/lingbot_research_gpu.lock
flock 8
"$PYTHON" -u experiments/surface_budget/ling_warm.py > outputs/surface_budget/ling/warm.log 2>&1
