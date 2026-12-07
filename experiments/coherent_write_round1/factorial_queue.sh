#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
until test -e outputs/write_value_round1/coherence/age_online/GPU_done; do sleep 3; done
bash experiments/key4_effect_v2/bench_start.sh experiments/coherent_write_round1/factorial.py
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 env/abot-recon/bin/python experiments/coherent_write_round1/factorial_report.py
