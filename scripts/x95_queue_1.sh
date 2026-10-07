#!/usr/bin/env bash
# Queue 1 of the 95% push (docs/method/06_experiments_95.md). One CPU job at a time.
# Launch with: scripts/run_detached.sh results/logs/x95_queue_1.log scripts/x95_queue_1.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
R="$PY -m spermtriage.method.run_95"
step() { echo "=== $(date '+%F %T') START $*"; "$@" && echo "=== $(date '+%F %T') DONE $*" || echo "=== $(date '+%F %T') FAILED $*"; sync; }
step $R screen --dataset hushem --methods anifa_viewpool concat_svm anifa_plus_concat
step $R features --dataset hushem --backbone dinov2_vitb14
step $R screen --dataset hushem --methods anifa_vitb
step $R outer --dataset hushem --methods anifa frozen_raw_lr kilic_lite
step $R features --dataset hushem --backbone dinov2_vitl14
step $R screen --dataset hushem --methods anifa_vitl stack_sbl stack_bl
step $R outer --dataset smids --methods anifa frozen_raw_lr kilic_lite
echo "=== $(date '+%F %T') QUEUE 1 COMPLETE"
