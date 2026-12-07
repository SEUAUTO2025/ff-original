#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
dir=outputs/lingbot2_internal_compute
while :; do
    selected=0
    while read -r suite policy; do
        [[ -n "$policy" ]] || continue
        state=$(cat "$dir/$policy.$suite.status" 2>/dev/null || true)
        [[ "$state" == complete || "$state" == failed ]] && continue
        bash evaluation/lingbot2_target_speed/internal_job.sh "$suite" "$policy"
        selected=1
        break
    done < "$dir/schedule.tsv"
    [[ "$selected" == 1 ]] || break
done
