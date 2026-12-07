#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
until test -s outputs/write_value_round1/coherence/by_scene.csv; do sleep 3; done
root=outputs/write_value_round1/coherence
if python experiments/coherent_write_round1/deploy_gate.py; then
    bash experiments/key4_effect_v2/bench_start.sh experiments/coherent_write_round1/online.py
    env/abot-recon/bin/python experiments/coherent_write_round1/deploy_report.py
else
    rc=$?
    test "$rc" = 3 || exit "$rc"
fi
touch "$root/deployment_done"
