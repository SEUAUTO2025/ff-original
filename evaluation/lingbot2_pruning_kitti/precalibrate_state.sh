#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
source <(sed '/^exec /,$d' evaluation/lingbot2_pruning_kitti/run_fit.sh)
exec "$PYTHON" -u evaluation/lingbot2_pruning_kitti/calibrate_state.py "$@"
