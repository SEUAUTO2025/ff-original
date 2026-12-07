#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
source <(sed '/^exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
study=experiments/lingbot_speed_budget
result=outputs/lingbot_speed_budget/cache_comparison
mkdir -p "$result"
exec >> "$result/run.log" 2>&1
run_model() {
    flock /tmp/lingbot_research_gpu.lock "$PYTHON" -u "$study/compare_cache.py" "$@"
}
score() {
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /root/miniconda3/envs/abot-lite/bin/python "$study/score_cache.py"
}
run_model native current current_cache cache
score
run_model --steady cache current_cache current native
score
echo "Complete"
