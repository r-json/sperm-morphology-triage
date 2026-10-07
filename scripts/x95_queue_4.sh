#!/usr/bin/env bash
# Queue 4 of the 95% push: promoted HuSHeM configurations, confirmation, ablations, SMIDS
# reporting runs. Starts when queue 3 has finished (one CPU job at a time).
set -u
cd "$(dirname "$0")/.."
until grep -q "QUEUE 3 COMPLETE" results/logs/x95_queue_3.log 2>/dev/null; do sleep 30; done
PY=.venv/bin/python
R="$PY -m spermtriage.method.run_95"
step() { echo "=== $(date '+%F %T') START $*"; "$@" && echo "=== $(date '+%F %T') DONE $*" || echo "=== $(date '+%F %T') FAILED $*"; sync; }
step $R outer --dataset hushem --methods concat_svm concat_svm_tuned anifa_plus_concat
step $R confirm --dataset hushem --methods anifa concat_svm_tuned
step $R ablate --dataset hushem --methods concat_no_shape concat_single_view concat_unanchored_d4 concat_raw shape_only
step $R outer --dataset smids --methods concat_svm anifa_plus_concat concat_svm_tuned
echo "=== $(date '+%F %T') QUEUE 4 COMPLETE"
