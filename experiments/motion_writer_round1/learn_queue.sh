#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
while [ ! -e outputs/write_value_round1/lifetime/GPU_done ]; do sleep 3; done
bash experiments/key4_effect_v2/bench_start.sh experiments/motion_writer_round1/learn_run.py
env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 env/abot-recon/bin/python experiments/motion_writer_round1/learn_score.py
env/abot-recon/bin/python experiments/motion_writer_round1/learn_report.py
