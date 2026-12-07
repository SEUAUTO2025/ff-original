#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
source <(sed '/exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
exec "$PYTHON" -u evaluation/key4_full_20261204/ling.py "$@"
