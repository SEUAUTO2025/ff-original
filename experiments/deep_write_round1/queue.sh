#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
while [ ! -e outputs/write_value_round1/relay/live/GPU_done ] || [ ! -e outputs/write_value_round1/depth_refresh/GPU_done ]; do sleep 3; done
mode=$(python experiments/deep_write_round1/trigger.py)
if [ "$mode" = STOP ]; then exit 0; fi
bash experiments/key4_effect_v2/bench_start.sh experiments/deep_write_round1/main.py
env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 env/abot-recon/bin/python experiments/deep_write_round1/report.py
