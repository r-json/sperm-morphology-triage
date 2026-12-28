#!/usr/bin/env bash
# Run a command detached from the terminal, with sleep/lid-switch inhibited (this laptop hangs
# on resume from suspend). Usage: scripts/run_detached.sh <log file> <command...>
set -euo pipefail
log="$1"; shift
mkdir -p "$(dirname "$log")"
setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch:handle-suspend-key \
    --who=spermtriage --why="$*" "$@" >"$log" 2>&1 </dev/null &
echo "started pid $! -> $log"
