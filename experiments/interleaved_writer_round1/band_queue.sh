#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
while [ ! -f outputs/write_value_round1/interleaved/report.md ]; do sleep 3; done
decision=$(python experiments/interleaved_writer_round1/band_trigger.py)
while [ ! -f outputs/write_value_round1/deep_write/GPU_done ]; do sleep 3; done
if [ "$decision" != RUN ]; then
    touch outputs/write_value_round1/first_reader_bands/GPU_done
    exit 0
fi
bash experiments/key4_effect_v2/bench_start.sh experiments/interleaved_writer_round1/deadline_bands.py
python experiments/interleaved_writer_round1/score_bands.py
