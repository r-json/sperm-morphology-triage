#!/usr/bin/env bash
# Queue 5 of the 95% push: SMIDS certified coverage. Starts when queue 4 has finished.
set -u
cd "$(dirname "$0")/.."
until grep -q "QUEUE 4 COMPLETE" results/logs/x95_queue_4.log 2>/dev/null; do sleep 30; done
PY=.venv/bin/python
R="$PY -m spermtriage.method.run_95"
step() { echo "=== $(date '+%F %T') START $*"; "$@" && echo "=== $(date '+%F %T') DONE $*" || echo "=== $(date '+%F %T') FAILED $*"; sync; }
step $R selective --dataset smids --methods anifa concat_svm
echo "=== $(date '+%F %T') QUEUE 5 COMPLETE"
