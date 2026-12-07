#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
until [ -f outputs/write_value_round1/bracket/GPU_done ]; do sleep 2; done
exec bash experiments/key4_effect_v2/bench_start.sh experiments/transaction_writer_round1/transaction.py
