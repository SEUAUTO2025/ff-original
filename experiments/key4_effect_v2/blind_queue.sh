#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
while tmux has-session -t '=key4_effect_live2' 2>/dev/null; do sleep 4; done
while [ ! -s outputs/key4_effect_v2/controller/frozen.json ] || [ ! -s experiments/key4_effect_v2/blind_bench.py ] || [ ! -e outputs/key4_effect_v2/blind/ready ]; do sleep 4; done
exec bash experiments/key4_effect_v2/bench_start.sh experiments/key4_effect_v2/blind_start.py
