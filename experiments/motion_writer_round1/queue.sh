#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp
until test -e outputs/write_value_round1/online/GPU_done; do sleep 3; done
bash experiments/motion_writer_round1/start.sh
touch outputs/write_value_round1/motion/GPU_done
