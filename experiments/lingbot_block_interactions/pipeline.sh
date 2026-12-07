#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp
out=outputs/lingbot_block_interactions
run=experiments/lingbot_block_interactions/cross_run.sh
wait_spec() {
    while ! test -s "$1"; do sleep 5; done
}
wait_spec "$out/dev_pairs.json"
"$run" --group pair --layouts "$out/dev_pairs.json" --split dev > "$out/pairs_dev.log" 2>&1
wait_spec "$out/confirm_multi.json"
"$run" --group multi --layouts "$out/confirm_multi.json" --split all > "$out/multi.log" 2>&1
bash experiments/lingbot_block_interactions/time_confirm.sh "$out/confirm_multi.json"
wait_spec "$out/confirm_pairs.json"
"$run" --group pair --layouts "$out/confirm_pairs.json" --split confirm > "$out/pairs_confirm.log" 2>&1
