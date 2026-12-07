#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
dest=outputs/write_value_round1/coherence/stability
until test -e outputs/write_value_round1/coherence/factorial/GPU_done; do sleep 4; done
bash experiments/key4_effect_v2/bench_start.sh experiments/stable_history_round1/runner.py
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 env/abot-recon/bin/python experiments/stable_history_round1/report.py
touch "$dest/scoring_done"
