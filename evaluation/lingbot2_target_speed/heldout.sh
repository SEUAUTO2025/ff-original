#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
out=outputs/lingbot2_target_speed
for policy in native robust.refresh; do
    echo "$policy" > "$out/active_heldout"
    flock /tmp/lingbot_research_gpu.lock bash evaluation/lingbot2_target_speed/worker.sh "$policy" heldout1 --heldout > "$out/heldout_$policy.log" 2>&1
    for seq in kitti/10 7scenes/stairs; do
        OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 env/abot-recon/bin/python evaluation/lingbot2_target_speed/score_clip.py "$out/heldout1/$policy/$seq" >> "$out/score_heldout.log" 2>&1
    done
done
echo complete > "$out/active_heldout"
