#!/usr/bin/env bash
set -u
cd /root/autodl-tmp
out=outputs/lingbot2_target_speed
for policy in native tracking.lk_pnp grid.uniform_320 grid.bracket_320 grid.bracket_256 grid.uniform_384 grid.mixed_320; do
    echo "$policy" > "$out/active"
    flock /tmp/lingbot_research_gpu.lock bash evaluation/lingbot2_target_speed/worker.sh "$policy" > "$out/$policy.log" 2>&1 || echo "$policy failed" >>"$out/failures"
    for seq in kitti/09 7scenes/office; do
        folder="$out/paired1/$policy/$seq"
        if [[ -f "$folder/meta.json" && -f evaluation/lingbot2_target_speed/score_clip.py ]]; then
            OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 env/abot-recon/bin/python evaluation/lingbot2_target_speed/score_clip.py "$folder" >>"$out/score.log" 2>&1 || echo "$policy $seq score failed" >>"$out/failures"
        fi
    done
done
echo complete > "$out/active"
