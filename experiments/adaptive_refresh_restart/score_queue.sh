#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
until test -e outputs/adaptive_refresh_restart/banks/GPU_done; do sleep 5; done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 env/abot-recon/bin/python experiments/adaptive_refresh_restart/score_swaps.py
