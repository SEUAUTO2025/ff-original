#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
until test -e outputs/write_value_round1/transaction/GPU_done; do sleep 3; done
bash experiments/key4_effect_v2/bench_start.sh experiments/pose_handoff_round1/live.py
