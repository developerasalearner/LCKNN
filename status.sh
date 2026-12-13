#!/usr/bin/env bash
# =============================================================================
#  LCKNN — run status
#
#      ./status.sh          one snapshot
#      ./status.sh -w       live dashboard, refreshing every 5 seconds
#      ./status.sh -w 30    live dashboard, your own interval
#      ./status.sh -f       follow run.log, stage by stage (like tail -f)
#
#  Ctrl-C leaves any of these; the run is never touched. Safe at any time:
#  these only read.
# =============================================================================
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDFILE="$HERE/.run.pid"

snapshot() {
  local dir log pid
  dir=$(ls -dt "$HERE"/LCKNN_results_* 2>/dev/null | grep -v '\.zip$' | head -1)
  log="$HERE/run.log"

  echo "============================================================"
  echo " LCKNN run status          $(date '+%Y-%m-%d %H:%M:%S')"
  echo "============================================================"

  pid=""
  [ -f "$PIDFILE" ] && pid=$(cat "$PIDFILE" 2>/dev/null)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    local cpu rss
    read -r cpu rss <<< "$(ps -o %cpu=,rss= -p "$pid" 2>/dev/null | awk '{print $1, int($2/1024)}')"
    echo " state    : RUNNING   (pid $pid, ${cpu:-?}% cpu, ${rss:-?} MB)"
  elif grep -q "^DONE$" "$log" 2>/dev/null; then
    echo " state    : FINISHED"
  else
    echo " state    : not running"
  fi

  if [ -n "${dir:-}" ] && [ -f "$dir/_status.json" ]; then
    python3 - "$dir/_status.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
print(f" stage    : {d.get('stage','?')}")
if d.get("detail"):
    print(f" progress : {d['detail']}")
print(f" elapsed  : {d.get('elapsed_min','?')} min")
print(f" heartbeat: {d.get('updated','?')}")
PY
  fi

  [ -n "${dir:-}" ] && echo " output   : $(basename "$dir")/"

  local ck n
  ck=$(ls -dt "$HERE"/_checkpoints_* 2>/dev/null | head -1)
  if [ -n "${ck:-}" ]; then
    n=$(ls "$ck" 2>/dev/null | wc -l | tr -d ' ')
    echo " stages finished: ${n:-0}   (restarting resumes after these)"
    [ "${n:-0}" -gt 0 ] && ls "$ck" | sed 's/\.pkl$//' | sed 's/^/            - /'
  fi

  if [ -f "$log" ]; then
    echo "------------------------------------------------------------"
    echo " last lines of run.log"
    echo "------------------------------------------------------------"
    tail -8 "$log"
  else
    echo " (no run.log yet)"
  fi
  echo
}

case "${1:-}" in
  -w)
    # Live dashboard. Second argument overrides the interval.
    IV="${2:-5}"
    case "$IV" in
      ''|*[!0-9]*) echo "interval must be a whole number of seconds"; exit 2 ;;
    esac
    [ "$IV" -lt 1 ] && IV=1
    while true; do
      clear
      snapshot
      echo " refreshing every ${IV}s — Ctrl-C to stop (the run continues)"
      sleep "$IV"
    done
    ;;
  -f)
    # Follow the log. This is the stage-by-stage view: each stage prints a
    # banner as it starts, so the work scrolls past as it happens.
    LOG="$HERE/run.log"
    if [ ! -f "$LOG" ]; then
      echo "No run.log yet. Start a run first:  ./run.sh smoke"
      exit 1
    fi
    echo "following $LOG — Ctrl-C to stop (the run continues)"
    echo "------------------------------------------------------------"
    tail -n 25 -f "$LOG"
    ;;
  -h|--help)
    sed -n '3,11p' "$0" | sed 's/^# \{0,1\}//'
    ;;
  "")
    snapshot
    ;;
  *)
    echo "unknown option: $1"
    echo "use: ./status.sh [-w [seconds]] [-f] [-h]"
    exit 2
    ;;
esac
