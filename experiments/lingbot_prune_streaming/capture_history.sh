#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
source <(sed '/^exec /,$d' acc-research/experiments/lingbot2_training_free/run_campaign.sh)
exec "$PYTHON" -u experiments/lingbot_prune_streaming/capture_history.py "$@"
