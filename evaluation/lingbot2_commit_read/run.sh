#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp
export CUDA_HOME="$ROOT/env/lingbot-map2"
PYTHON="$CUDA_HOME/bin/python"
export PYTHONPATH="$ROOT/baseline/lingbot-map-v2"
export PATH="$(dirname "$PYTHON"):$CUDA_HOME/bin:$PATH"
export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export TORCH_CUDA_ARCH_LIST=12.0 FLASHINFER_CUDA_ARCH_LIST=12.0
export TORCHINDUCTOR_CACHE_DIR="$ROOT/.cache/lingbot-map2/torchinductor"
export TRITON_CACHE_DIR="$ROOT/.cache/lingbot-map2/triton"
export FLASHINFER_WORKSPACE_BASE="$ROOT/.cache/lingbot-map2"
export CUDA_CACHE_PATH="$ROOT/.cache/lingbot-map2/cuda"
export CUDA_VISIBLE_DEVICES=0
cd "$ROOT"
sequence=${1:-kitti/09}
manifest=evaluation/lingbot2_vs_abot_20261130/data/$sequence/manifest.json
out=outputs/lingbot2_commit_read/$sequence
"$PYTHON" -u evaluation/lingbot2_commit_read/probe.py "$manifest" "$out"
if [[ "$sequence" == 7scenes/* ]]; then
    env/abot-recon/bin/python evaluation/lingbot2_commit_read/pose_only.py "$manifest" "$out"
else
for label in A B C D; do
    env/abot-recon/bin/python evaluation/lingbot2_vs_abot_20261130/score.py --manifest "$manifest" --output "$out/$label"
done
fi
env/abot-recon/bin/python evaluation/lingbot2_commit_read/summarize.py "$out"
