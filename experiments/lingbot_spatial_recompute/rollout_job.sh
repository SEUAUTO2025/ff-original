#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
folder=experiments/lingbot_spatial_recompute
bash "$folder/run_closed_loop.sh"
cpu=/root/miniconda3/envs/abot-lite/bin/python
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 "$cpu" -u "$folder/fit_rollout.py"
