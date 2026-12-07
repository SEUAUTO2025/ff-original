#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp
export CUDA_HOME="$ROOT/env/lingbot-map2"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PYTHONPATH="$ROOT/baseline/lingbot-map-v2:$ROOT/experiments/lingbot_scene_reader${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4
export TORCH_CUDA_ARCH_LIST=12.0 FLASHINFER_CUDA_ARCH_LIST=12.0
export FLASHINFER_WORKSPACE_BASE="$ROOT/.cache/lingbot-map2"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/.cache/lingbot_scene_reader/torchinductor"
export CUDA_VISIBLE_DEVICES=0
cd "$ROOT"
SCRIPT="${1:?Usage: run.sh collect.py|train.py|evaluate.py [args]}"
shift
exec "$CUDA_HOME/bin/python" -u "$ROOT/experiments/lingbot_scene_reader/$SCRIPT" "$@"
