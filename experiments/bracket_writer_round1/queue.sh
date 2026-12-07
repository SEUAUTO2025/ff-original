#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
while [ ! -e outputs/write_value_round1/learned/GPU_done ]; do sleep 3; done
bash experiments/key4_effect_v2/bench_start.sh experiments/bracket_writer_round1/run_bracket.py
env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 env/abot-recon/bin/python experiments/bracket_writer_round1/score_bracket.py
python experiments/bracket_writer_round1/report.py
