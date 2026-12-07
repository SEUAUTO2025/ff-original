#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
out=outputs/lingbot2_target_speed
for policy in roi.spatial roi.features; do
    echo "$policy" > "$out/active_roi"
    flock /tmp/lingbot_research_gpu.lock bash evaluation/lingbot2_target_speed/worker.sh "$policy" --indoor-pair > "$out/$policy.log" 2>&1
    for location in paired1/7scenes/office heldout1/7scenes/stairs; do
        split=${location%%/*}
        seq=${location#*/}
        OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 env/abot-recon/bin/python evaluation/lingbot2_target_speed/score_clip.py "$out/$split/$policy/$seq" >> "$out/score_roi.log" 2>&1
    done
done
python evaluation/lingbot2_target_speed/summarize.py
echo complete > "$out/active_roi"
