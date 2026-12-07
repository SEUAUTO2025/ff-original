#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
suite=${1:?suite}
shift
dir=outputs/lingbot2_internal_compute
for policy in "$@"; do
    log="$dir/$policy.$suite"
    echo running > "$log.status"
    if flock /tmp/lingbot_research_gpu.lock bash evaluation/lingbot2_target_speed/worker.sh "$policy" --region-suite "$suite" > "$log.log" 2>&1; then
        echo complete > "$log.status"
    else
        echo failed > "$log.status"
    fi
done
