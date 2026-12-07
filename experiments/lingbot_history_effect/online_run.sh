#!/usr/bin/env bash
set -e
cd /root/autodl-tmp
set +u
source <(sed '/exec "\$PYTHON"/,$d' evaluation/lingbot2_target_speed/worker.sh)
set -u
out=outputs/lingbot_history_effect/online
echo waiting > "$out/status"
exec 9>/tmp/lingbot_research_gpu.lock
flock 9
echo running > "$out/status"
trap 'echo failed > "$out/status"' ERR
"$PYTHON" -u experiments/lingbot_history_effect/online_pilot.py >> "$out/run.log" 2>&1
echo complete > "$out/status"
