#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
for phase in handoff future; do
  until test -e "outputs/write_value_round1/${phase}/GPU_done"; do sleep 3; done
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 env/abot-recon/bin/python experiments/pose_handoff_round1/score.py "$phase"
done
