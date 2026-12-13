#!/usr/bin/env bash
# Stops a run. Finished stages are checkpointed, so ./run.sh resumes from the
# last completed stage rather than starting over.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDFILE="$HERE/.run.pid"

[ -f "$PIDFILE" ] || { echo "No run is going."; exit 0; }
PID=$(cat "$PIDFILE")
kill -0 "$PID" 2>/dev/null || { echo "No run is going (stale pid file removed)."; rm -f "$PIDFILE"; exit 0; }

echo "stopping pid $PID ..."
kill "$PID" 2>/dev/null
for _ in 1 2 3 4 5; do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
kill -0 "$PID" 2>/dev/null && { echo "forcing"; kill -9 "$PID" 2>/dev/null; }
rm -f "$PIDFILE"
echo "stopped. Finished stages are kept; ./run.sh resumes from there."
