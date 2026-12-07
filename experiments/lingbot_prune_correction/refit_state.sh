#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
source <(sed '/^exec /,$d' acc-research/experiments/lingbot2_training_free/run_campaign.sh)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec "$PYTHON" -u experiments/lingbot_prune_correction/refit_state.py "$@"
