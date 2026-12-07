#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
source <(sed '/^exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
python experiments/lingbot_spatial_recompute/opportunities.py
exec "$PYTHON" -u experiments/lingbot_spatial_recompute/run_cases.py "$@"
