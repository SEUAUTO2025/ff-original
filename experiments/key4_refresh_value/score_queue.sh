#!/bin/bash
set -eu
cd /root/autodl-tmp
out=outputs/key4_refresh_value
while :; do
 for f in "$out"/pairs/*.npz; do
  [ -e "$f" ] || continue
  [[ "$f" != *partial* ]] || continue
  if [[ ! -e "${f%.npz}.solve.json" ]]; then
   OPENBLAS_NUM_THREADS=1 python experiments/key4_refresh_value/solve.py "$f"
  fi
  if [[ ! -e "${f%.npz}.causal.json" ]]; then
   OPENBLAS_NUM_THREADS=1 python experiments/key4_refresh_value/causal.py "$f"
  fi
 done
 test "$(find "$out"/pairs -name '*.causal.json' | wc -l)" -lt 12 || break
 if ! tmux has-session -t '=key4_refresh_value' 2>/dev/null; then
   sleep 2; count=$(find "$out"/pairs -name '*.npz' | wc -l); test "$count" -eq 12 || { echo "extraction stopped at $count"; exit 1; }
 fi
 sleep 3
done
