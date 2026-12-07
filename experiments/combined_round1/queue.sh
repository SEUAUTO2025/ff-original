#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
dest=outputs/write_value_round1/combined
while [ ! -e "$dest/ready" ] || [ ! -e outputs/write_value_round1/coherence/deployment_done ] || [ ! -e outputs/write_value_round1/relay/live/GPU_done ]; do sleep 3; done
for idx in 1 2 3; do
  if bash experiments/key4_effect_v2/bench_start.sh experiments/combined_round1/run_combined.py >> "$dest/run.log" 2>&1; then break; fi
  date -u >> "$dest/retries.log"
  sleep 5
done
test -e "$dest/GPU_done"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 env/abot-recon/bin/python experiments/combined_round1/score_combined.py >> "$dest/score.log" 2>&1
