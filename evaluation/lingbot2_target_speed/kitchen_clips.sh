#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
out=outputs/lingbot2_target_speed
split=kitchen1
for policy in native robust.refresh roi.spatial roi.features; do
    echo "$policy" > "$out/active_kitchen"
    flock /tmp/lingbot_research_gpu.lock bash evaluation/lingbot2_target_speed/worker.sh "$policy" "$split" --kitchen > "$out/${split}_$policy.log" 2>&1
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 env/abot-recon/bin/python evaluation/lingbot2_target_speed/score_clip.py "$out/$split/$policy/7scenes/redkitchen" >> "$out/score_kitchen.log" 2>&1
done
python evaluation/lingbot2_target_speed/summarize.py
echo complete > "$out/active_kitchen"
