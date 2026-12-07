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
out=outputs/key4_refresh_value
while tmux has-session -t '=key4_refresh_score' 2>/dev/null || tmux has-session -t '=key4_refresh_value' 2>/dev/null; do sleep 3; done
test "$(find "$out/pairs" -name '*.causal.json'|wc -l)" -eq 12
python experiments/key4_refresh_value/report.py
python experiments/key4_refresh_value/choose_rule.py
# Time only on idle GPU; in case the device is assigned to another job, wait politely.
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 4; done
"$PYTHON" -u experiments/key4_refresh_value/time_batch.py
