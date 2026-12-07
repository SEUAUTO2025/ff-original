#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
report=evaluation/lingbot2_target_speed/internal_report.py
base=outputs/lingbot2_internal_compute
last_time=0
while :; do
    count=$(find outputs/lingbot2_target_speed/{paired1,heldout1,kitchen1,region_new,internal_official,internal_road} -name meta.json 2>/dev/null | wc -l)
    if [ "$count" != "$last_time" ]; then
        env/abot-recon/bin/python "$report" >> "$base/scoring.log" 2>&1 && last_time=$count
    fi
    if ! pgrep -f '^bash (/root/autodl-tmp/)?evaluation/lingbot2_target_speed/(internal_job|fit_future_values).sh' >/dev/null; then
        env/abot-recon/bin/python "$report" >> "$base/scoring.log" 2>&1
        exit
    fi
    sleep 30
done
