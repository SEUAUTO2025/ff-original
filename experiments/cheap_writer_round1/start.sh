#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
exec bash experiments/key4_effect_v2/bench_start.sh experiments/cheap_writer_round1/run.py
