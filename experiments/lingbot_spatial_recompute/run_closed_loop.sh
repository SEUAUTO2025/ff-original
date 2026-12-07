#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
source <(sed '/^exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
exec "$PYTHON" -u experiments/lingbot_spatial_recompute/collect_closed_loop.py "$@"
