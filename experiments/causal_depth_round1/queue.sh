#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
while [ ! -e outputs/write_value_round1/prefix/report.md ] || [ ! -e outputs/write_value_round1/interleaved/GPU_done ]; do sleep 3; done
mode=$(python experiments/causal_depth_round1/trigger.py)
if [ "$mode" = STOP ]; then exit 0; fi
bash experiments/key4_effect_v2/bench_start.sh experiments/causal_depth_round1/runner.py
env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 env/abot-recon/bin/python experiments/causal_depth_round1/report.py
