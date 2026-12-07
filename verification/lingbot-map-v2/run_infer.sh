#!/usr/bin/env bash
set -euo pipefail
ENV_ROOT=/root/miniconda3/envs/lingbot-map2
export PATH="$ENV_ROOT/bin:$PATH"
export CUDA_HOME="$ENV_ROOT"
export CPATH="$ENV_ROOT/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$ENV_ROOT/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$ENV_ROOT/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS="${MAX_JOBS:-4}"
export TORCHINDUCTOR_CACHE_DIR=/root/autodl-tmp/.cache/lingbot-map2/torchinductor
export TRITON_CACHE_DIR=/root/autodl-tmp/.cache/lingbot-map2/triton
export CUDA_CACHE_PATH=/root/autodl-tmp/.cache/lingbot-map2/cuda
export FLASHINFER_WORKSPACE_BASE=/root/autodl-tmp/.cache/lingbot-map2
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
exec "$ENV_ROOT/bin/python" /root/autodl-tmp/baseline/lingbot-map-v2/infer.py \
  --checkpoint /root/autodl-tmp/weight/lingbot-map-v2-base-streaming/model_weights.pt \
  --config /root/autodl-tmp/weight/lingbot-map-v2-base-streaming/config.json "$@"
