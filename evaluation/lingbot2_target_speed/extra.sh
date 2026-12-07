#!/usr/bin/env bash
set -u
cd /root/autodl-tmp
out=outputs/lingbot2_target_speed
for policy in robust.refresh tracking.lk_reanchor anchor_grid.residual_320 hybrid.geometry_320; do
    echo "$policy" > "$out/active_extra"
    flock /tmp/lingbot_research_gpu.lock bash evaluation/lingbot2_target_speed/worker.sh "$policy" > "$out/$policy.log" 2>&1 || echo "$policy failed" >>"$out/failures"
    for seq in kitti/09 7scenes/office; do
        folder="$out/paired1/$policy/$seq"
        if [[ -f "$folder/meta.json" ]]; then
            OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 env/abot-recon/bin/python evaluation/lingbot2_target_speed/score_clip.py "$folder" >>"$out/score_extra.log" 2>&1 || echo "$policy $seq score failed" >>"$out/failures"
        fi
    done
done
echo complete > "$out/active_extra"
