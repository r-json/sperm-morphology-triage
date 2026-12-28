#!/usr/bin/env bash
# Queue 6 of the 95% push: approximate (cross-fitted) certified coverage on HuSHeM.
set -u
cd "$(dirname "$0")/.."
until grep -q "QUEUE 5 COMPLETE" results/logs/x95_queue_5.log 2>/dev/null; do sleep 30; done
PY=.venv/bin/python
R="$PY -m spermtriage.method.run_95"
step() { echo "=== $(date '+%F %T') START $*"; "$@" && echo "=== $(date '+%F %T') DONE $*" || echo "=== $(date '+%F %T') FAILED $*"; sync; }
step $R crossfit --dataset hushem --methods anifa concat_svm_tuned
echo "=== $(date '+%F %T') QUEUE 6 COMPLETE"
