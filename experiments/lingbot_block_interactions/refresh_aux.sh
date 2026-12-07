#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=outputs/lingbot_block_interactions
study=experiments/lingbot_block_interactions
py=/root/miniconda3/envs/abot-lite/bin/python
lastsets=0
lastdense=0
while true; do
    sets=$(find "$out/runs/pair" "$out/runs/multi" -type f -name '*.npz' ! -name '*.tmp.npz' 2>/dev/null | wc -l || true)
    dense=$(find "$out/runs/dense" -type f -name '*.npz' ! -name '*.tmp.npz' 2>/dev/null | wc -l || true)
    if [[ "$sets" != "$lastsets" && "$sets" != 0 ]]; then
        "$py" "$study/geometry_addition.py"
        lastsets=$sets
    fi
    if [[ "$dense" != "$lastdense" && "$dense" != 0 ]]; then
        "$py" "$study/score_dense.py"
        lastdense=$dense
    fi
    if test -e "$out/score_stop"; then break; fi
    sleep 20
done
