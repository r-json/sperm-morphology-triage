#!/usr/bin/env bash
# Queue 3 of the 95% push: starts when queue 2 has finished (one CPU job at a time).
set -u
cd "$(dirname "$0")/.."
until grep -q "QUEUE 2 COMPLETE" results/logs/x95_queue_2.log 2>/dev/null; do sleep 30; done
PY=.venv/bin/python
R="$PY -m spermtriage.method.run_95"
step() { echo "=== $(date '+%F %T') START $*"; "$@" && echo "=== $(date '+%F %T') DONE $*" || echo "=== $(date '+%F %T') FAILED $*"; sync; }
step $R screen --dataset hushem --methods concat_svm_tuned
step $R screen --dataset smids --methods concat_svm_tuned
echo "=== $(date '+%F %T') QUEUE 3 COMPLETE"
