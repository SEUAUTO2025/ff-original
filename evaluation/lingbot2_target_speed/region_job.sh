#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
suite=${1:?develop, confirm, or all}
shift
exp=evaluation/lingbot2_target_speed
out=outputs/lingbot2_neural_regions
mkdir -p "$out"
for policy in "$@"; do
    prefix="$out/$policy.$suite"
    echo active > "$prefix.status"
    if ! flock /tmp/lingbot_research_gpu.lock bash "$exp/worker.sh" "$policy" --region-suite "$suite" > "$prefix.log" 2>&1; then
        echo failed > "$prefix.status"
        continue
    fi
    ok=1
    locations=(paired1/kitti/09 paired1/7scenes/office heldout1/kitti/10 heldout1/7scenes/stairs kitchen1/7scenes/redkitchen)
    if [[ "$suite" == eight ]]; then locations+=(region_new/kitti/05 region_new/7scenes/fire region_new/7scenes/pumpkin); fi
    if [[ "$suite" == newclips ]]; then locations=(region_new/kitti/05 region_new/7scenes/fire region_new/7scenes/pumpkin); fi
    if [[ "$suite" == lastrooms ]]; then locations=(region_last/7scenes/chess region_last/7scenes/heads); fi
    if [[ "$suite" == readheld ]]; then locations=(region_new/7scenes/fire region_new/7scenes/pumpkin region_last/7scenes/chess region_last/7scenes/heads); fi
    for loc in "${locations[@]}"; do
        case "$suite:$loc" in
            develop:heldout1/*|develop:kitchen1/*|confirm:paired1/*) continue ;;
        esac
        data="outputs/lingbot2_target_speed/${loc%%/*}/$policy/${loc#*/}"
        if [[ ! -f "$data/quality.json" ]]; then
            OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 env/abot-recon/bin/python "$exp/score_clip.py" "$data" >> "$prefix.score.log" 2>&1 || ok=0
        fi
    done
    if [[ $ok = 1 ]]; then echo complete > "$prefix.status"; else echo score_failed > "$prefix.status"; fi
done
