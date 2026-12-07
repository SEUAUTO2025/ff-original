#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
until test -e outputs/write_value_round1/handoff/live/7scenes-fire/r0/finished; do sleep 5; done
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 env/abot-recon/bin/python experiments/pose_handoff_round1/score_fire.py
