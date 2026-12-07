#!/bin/bash
set -eo pipefail
cd /root/autodl-tmp
export CUDA_HOME=/root/autodl-tmp/env/lingbot-map2
export ABOT_RECON_ROPE2D_BACKEND=cuda
export PYTHONPATH=/root/autodl-tmp/baseline/ABot-Recon
export PATH="$CUDA_HOME/bin:$PATH"
export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
out=outputs/surface_budget/abot
echo waiting > "$out/final_status"
exec 9>/tmp/lingbot_research_gpu.lock
flock 9
echo running > "$out/final_status"
trap 'echo failed > "$out/final_status"' ERR
env/abot-recon/bin/python -u experiments/surface_budget/abot_exp.py --reps 2 --modes key4 quarter_border_memory > "$out/final.log" 2>&1
echo complete > "$out/final_status"
