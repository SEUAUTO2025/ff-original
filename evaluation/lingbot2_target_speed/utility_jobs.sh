#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
py=env/abot-recon/bin/python
exp=evaluation/lingbot2_target_speed
out=outputs/lingbot2_neural_regions
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mode=${1:?teacher or sidecar}
flags=()
if [[ $mode == teacher ]]; then
    family=map_utility
    method=fast_region.uniform_384
    scenes=(office stairs redkitchen fire pumpkin chess heads)
else
    family=actual_sidecar_utility
    method=post_sweep.all_384
    flags+=(--sidecar)
    scenes=(office stairs redkitchen fire pumpkin)
fi
for scene in "${scenes[@]}"; do
    case $scene in
        office) root=paired1 ;;
        stairs) root=heldout1 ;;
        redkitchen) root=kitchen1 ;;
        fire|pumpkin) root=region_new ;;
        chess|heads) root=region_last ;;
    esac
    until [[ -f outputs/lingbot2_target_speed/$root/$method/7scenes/$scene/meta.json ]]; do sleep 12; done
    "$py" "$exp/map_utility.py" "$scene" "${flags[@]}"
done
