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
for start in 63 319; do
 for seq in kitti/09 7scenes/chess vbr/diag_train0_processed_aligned kitti/07 7scenes/fire vbr/spagna_train0_processed_aligned; do
  file=$out/pairs/${seq//\//-}_$start.npz
  test -s "$file" && continue
  echo "$(date -Is) START $seq $start"
  "$PYTHON" -u experiments/key4_refresh_value/extract.py --manifest "evaluation/lingbot2_vs_abot_20261130/data/$seq/manifest.json" --output "$file" --start "$start" --length 80 --gap 12
 done
done
echo "$(date -Is) ALL_PAIRS_OK"
