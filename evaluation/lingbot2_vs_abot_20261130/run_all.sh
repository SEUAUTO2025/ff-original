#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/evaluation/lingbot2_vs_abot_20261130
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec /root/autodl-tmp/env/abot-recon/bin/python -u orchestrate.py
