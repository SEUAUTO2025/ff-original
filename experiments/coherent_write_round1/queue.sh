#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
until test -e outputs/write_value_round1/first_reader_bands/GPU_done && test -e outputs/write_value_round1/deep_write/GPU_done; do sleep 3; done
bash experiments/key4_effect_v2/bench_start.sh experiments/coherent_write_round1/probe.py
env/abot-recon/bin/python experiments/coherent_write_round1/report.py
