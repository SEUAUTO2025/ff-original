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
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 2; done
exec "$PYTHON" -u "${1:-experiments/key4_effect_v2/bench_warm.py}"
