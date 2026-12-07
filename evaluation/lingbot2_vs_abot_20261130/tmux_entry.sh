#!/usr/bin/env bash
set -uo pipefail
cd /root/autodl-tmp/evaluation/lingbot2_vs_abot_20261130
bash run_all.sh 2>&1 | tee -a queue.log
result=${PIPESTATUS[0]}
printf '%s\n' "$result" > queue.exitcode
exit "$result"
