#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
log=outputs/key4_refresh_value/audit.log
for ((i=0;i<720;i++)); do
  python experiments/key4_refresh_value/audit.py > "$log.tmp"
  mv "$log.tmp" "$log"
  if [ "$(wc -l < "$log")" -ge 12 ]; then exit 0; fi
  sleep 10
done
exit 1
