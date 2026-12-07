#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
while [ ! -f outputs/write_value_round1/motion/GPU_done ]; do sleep 2; done
bash experiments/key4_effect_v2/bench_start.sh experiments/write_value_round1/lifetime.py
touch outputs/write_value_round1/lifetime/GPU_done
