#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
# Use the same CUDA libraries, FlashInfer cache and RoPE backend as the native baseline.
source <(sed '/^exec "\$PYTHON"/,$d' evaluation/lingbot2_vs_abot_20261130/run_worker.sh) abot
exec "$PYTHON" -u evaluation/key4_full_20261204/abot_worker.py "$@"
