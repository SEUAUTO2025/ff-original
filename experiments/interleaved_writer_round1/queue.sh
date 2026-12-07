#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
while [ ! -e outputs/write_value_round1/prefix/GPU_done ]; do sleep 3; done
bash experiments/key4_effect_v2/bench_start.sh experiments/interleaved_writer_round1/run_interleaved.py
env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 env/abot-recon/bin/python experiments/interleaved_writer_round1/score_interleaved.py
