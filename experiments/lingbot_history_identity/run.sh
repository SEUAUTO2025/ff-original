#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
source <(sed '/^exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
study=experiments/lingbot_history_identity
result=outputs/lingbot_history_identity
exec >> "$result/run.log" 2>&1
run_model() {
    flock /tmp/lingbot_research_gpu.lock "$PYTHON" -u "$study/run.py" "$@"
}
run_model native
run_model unique shuffle redundant
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /root/miniconda3/envs/abot-lite/bin/python "$study/score_identity.py"
echo "Complete"
