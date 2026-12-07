#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
until test -e outputs/write_value_round1/future/GPU_done; do sleep 3; done
bash experiments/key4_effect_v2/bench_start.sh experiments/prefix_writer_round1/main.py
env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 env/abot-recon/bin/python experiments/prefix_writer_round1/report.py
