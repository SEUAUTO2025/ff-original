#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
source <(sed '/^exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
args=("$@")
"$PYTHON" -u experiments/lingbot_spatial_recompute/probe.py "${args[@]}"
for ((i=0; i<${#args[@]}; i++)); do
    if [[ "${args[i]}" == "--output" ]]; then
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/miniconda3/envs/abot-lite/bin/python \
            -u experiments/lingbot_spatial_recompute/score_probe.py "${args[i+1]}"
        break
    fi
done
