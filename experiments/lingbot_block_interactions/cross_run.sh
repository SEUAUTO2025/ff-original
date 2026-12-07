#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
source <(sed '/^exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
exec flock /tmp/lingbot_research_gpu.lock "$PYTHON" -u experiments/lingbot_block_interactions/cross_run.py "$@"
