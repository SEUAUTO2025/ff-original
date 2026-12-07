#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
out=outputs/lingbot_motion_pilot
set +u
source <(sed '/exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
set -u
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
echo waiting_gpu > "$out/status"
exec 9>/tmp/lingbot_research_gpu.lock
flock 9
echo running > "$out/status"
trap 'echo failed > "$out/status"' ERR
"$PYTHON" -u experiments/lingbot_motion_pilot/run_real.py > "$out/real.log" 2>&1
echo complete > "$out/status"
