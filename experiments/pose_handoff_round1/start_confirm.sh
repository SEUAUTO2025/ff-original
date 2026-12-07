#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
until test -e outputs/write_value_round1/handoff/GPU_done; do sleep 3; done
bash experiments/key4_effect_v2/bench_start.sh experiments/pose_handoff_round1/confirm.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 env/abot-recon/bin/python experiments/pose_handoff_round1/score.py confirm
