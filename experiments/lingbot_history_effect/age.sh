#!/usr/bin/env bash
set -e
cd /root/autodl-tmp
source <(sed '/exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
out=outputs/lingbot_history_effect/age
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1
echo waiting_gpu > "$out/status"
exec 9>/tmp/lingbot_research_gpu.lock
flock 9
echo running > "$out/status"
trap 'echo failed > "$out/status"' ERR
"$PYTHON" -u experiments/lingbot_history_effect/age_probe.py > "$out/real.log" 2>&1
echo complete > "$out/status"
