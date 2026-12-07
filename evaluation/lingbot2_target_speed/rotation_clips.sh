#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
out=outputs/lingbot2_target_speed
policy=${1:-epi.consensus}
case "$policy" in
    epi.consensus) status=active_rotation ;;
    epi.fast_direction) status=active_direction ;;
    epi.planar_guard) status=active_planar ;;
    *) exit 2 ;;
esac
for split in paired1 heldout1; do
    echo "$split" > "$out/$status"
    args=()
    sequences=(kitti/09 7scenes/office)
    if [[ "$split" == heldout1 ]]; then
        args+=(--heldout)
        sequences=(kitti/10 7scenes/stairs)
    fi
    flock /tmp/lingbot_research_gpu.lock bash evaluation/lingbot2_target_speed/worker.sh "$policy" "$split" "${args[@]}" > "$out/${split}_$policy.log" 2>&1
    for seq in "${sequences[@]}"; do
        OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 env/abot-recon/bin/python evaluation/lingbot2_target_speed/score_clip.py "$out/$split/$policy/$seq" >> "$out/score_${policy}.log" 2>&1
    done
    python evaluation/lingbot2_target_speed/summarize.py
done
echo complete > "$out/$status"
