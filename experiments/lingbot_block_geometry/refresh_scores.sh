#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
result=${1:-outputs/lingbot_block_geometry}
expected=${2:-70}
declare -i last=0
while :; do
    n=$(find -L "$result/runs/clips" -name meta.json 2>/dev/null | wc -l) || n=0
    if (( n > last )); then
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /root/miniconda3/envs/abot-lite/bin/python -u experiments/lingbot_block_geometry/score_geometry.py --out "$result"
        if [[ "$result" == */equal_energy ]]; then
            OPENBLAS_NUM_THREADS=1 /root/miniconda3/envs/abot-lite/bin/python -u experiments/lingbot_block_geometry/score_equal_energy.py "$result"
        elif [[ "$result" == */roles38 ]]; then
            OPENBLAS_NUM_THREADS=1 /root/miniconda3/envs/abot-lite/bin/python -u experiments/lingbot_block_geometry/score_roles.py "$result"
        fi
        last=$n
    fi
    if (( n >= expected )); then break; fi
    sleep 7
done
