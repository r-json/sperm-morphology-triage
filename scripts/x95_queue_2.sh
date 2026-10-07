#!/usr/bin/env bash
# Queue 2 of the 95% push: starts when queue 1 has finished (one CPU job at a time).
# Launch with: scripts/run_detached.sh results/logs/x95_queue_2.log scripts/x95_queue_2.sh
set -u
cd "$(dirname "$0")/.."
until grep -q "QUEUE 1 COMPLETE" results/logs/x95_queue_1.log; do sleep 30; done
PY=.venv/bin/python
R="$PY -m spermtriage.method.run_95"
step() { echo "=== $(date '+%F %T') START $*"; "$@" && echo "=== $(date '+%F %T') DONE $*" || echo "=== $(date '+%F %T') FAILED $*"; sync; }
step $R screen --dataset hushem --methods concat_svm_vitb concat_svm_vitl
step $R screen --dataset smids --methods anifa concat_svm concat_svm_cl
step $R features --dataset smids --backbone dinov2_vits14 --masked
step $R screen --dataset smids --methods concat_svm_mask
echo "=== $(date '+%F %T') QUEUE 2 COMPLETE"
