#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
dir=outputs/lingbot2_internal_compute
while read -r suite policy; do
    test -n "$policy" || continue
    [[ "$(cat "$dir/$policy.$suite.status" 2>/dev/null || true)" == complete ]] && continue
    bash evaluation/lingbot2_target_speed/internal_job.sh "$suite" "$policy"
done < "$dir/schedule.tsv"
