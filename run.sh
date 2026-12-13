#!/usr/bin/env bash
# =============================================================================
#  LCKNN — run the experiments, or check results
#
#      ./run.sh verify [folder]   about a minute. Rebuilds the paper's tables
#                                 and figures from the stored results (or a
#                                 folder of your own) and checks every number
#                                 the paper quotes. Downloads nothing.
#      ./run.sh paper  [folder]   writes the paper's tables and figures into
#                                 <folder>/paper (default: newest run folder)
#      ./run.sh smoke             a few minutes. Every stage on small data.
#      ./run.sh full              the full run. Expect 14-22 hours.
#
#  smoke and full run in the background and keep going when the terminal is
#  closed; on a Mac the machine is kept awake while they run. Watch them with
#  ./status.sh
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PIDFILE="$HERE/.run.pid"

MODE="${1:-}"
case "$MODE" in
  smoke|full|verify|paper) ;;
  *)
    echo "usage: ./run.sh verify [folder] | paper [folder] | smoke | full"
    exit 2 ;;
esac

PY="python3"
[ -x "$HERE/.venv/bin/python" ] && PY="$HERE/.venv/bin/python"
[ -x "$HERE/.venv/Scripts/python.exe" ] && PY="$HERE/.venv/Scripts/python.exe"

# The two quick commands run in the foreground.
if [ "$MODE" = "verify" ]; then
  shift
  exec "$PY" verify_results.py "$@"
fi
if [ "$MODE" = "paper" ]; then
  shift
  exec "$PY" make_paper_results.py "$@"
fi

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "A run is already going (pid $(cat "$PIDFILE"))."
  echo "Watch it with ./status.sh, or stop it with ./stop.sh"
  exit 1
fi

echo "interpreter : $PY"

echo "checking packages ..."
"$PY" - "$MODE" <<'PYCHECK'
import importlib.util, sys
mode = sys.argv[1]
core = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
        "matplotlib": "matplotlib", "openpyxl": "openpyxl",
        "sklearn": "scikit-learn"}
# A smoke run uses the built-in scikit-learn datasets and skips LMNN and NCA,
# so it needs none of these. A full run cannot proceed without them.
full = {"metric_learn": "metric-learn",
        "ucimlrepo": "ucimlrepo", "kagglehub": "kagglehub"}
need = dict(core) if mode == "smoke" else {**core, **full}
missing = [p for m, p in need.items() if importlib.util.find_spec(m) is None]
if missing:
    print("  MISSING: " + " ".join(missing))
    print("  install with:  pip install " + " ".join(missing))
    sys.exit(1)
if mode == "smoke":
    opt = [p for m, p in full.items() if importlib.util.find_spec(m) is None]
    print("  core packages present")
    if opt:
        print("  note: " + " ".join(opt) + " not installed. Fine for a smoke")
        print("        run; the full run needs them.")
else:
    print("  all present")
PYCHECK

if [ "$MODE" = "full" ]; then
  echo "checking Kaggle credentials ..."
  "$PY" - <<'PYKAG'
import os, sys
from pathlib import Path
found = False
if os.environ.get("KAGGLE_API_TOKEN"):
    found = True
for n in ("access_token", "access_token.txt"):
    p = Path.home() / ".kaggle" / n
    if p.exists() and p.read_text().strip():
        found = True
if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
    found = True
cfg = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
if (cfg / "kaggle.json").exists():
    found = True
if not found:
    print("  NO KAGGLE CREDENTIALS FOUND.")
    print("  Four of the sixteen datasets come from Kaggle; without")
    print("  credentials the run stops at the loading stage.")
    print()
    print("  1. kaggle.com -> your avatar -> Settings -> API ->")
    print("     Create New Token. This downloads kaggle.json.")
    print("  2. Then:")
    print("       mkdir -p ~/.kaggle")
    print("       mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json")
    print("       chmod 600 ~/.kaggle/kaggle.json")
    print("  3. Confirm:  python3 check_kaggle.py")
    sys.exit(1)
print("  credentials present (not yet tested against Kaggle)")
print("  to test the download for real:  python3 check_kaggle.py")
PYKAG
  if [ $? -ne 0 ]; then exit 1; fi
fi

if [ "$MODE" = "full" ]; then
  echo "checking LMNN (metric-learn vs scikit-learn) ..."
  "$PY" - <<'PYLMNN'
import sys, warnings
import numpy as np
from sklearn.datasets import make_classification
X, y = make_classification(n_samples=150, n_features=6, n_informative=3,
                           n_classes=3, random_state=0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        from metric_learn import LMNN
        LMNN(n_neighbors=3, max_iter=10, random_state=0).fit_transform(X, y)
    except Exception as e:
        import sklearn
        print(f"  LMNN CANNOT FIT: {type(e).__name__}: {e}")
        print()
        if "force_all_finite" in str(e) or "ensure_all_finite" in str(e):
            print(f"  scikit-learn {sklearn.__version__} removed the argument")
            print( "  metric-learn 0.7.0 passes. LMNN would fail on every one")
            print( "  of the 800 folds and simply be absent from the results,")
            print( "  because per-fold errors are caught and logged.")
            print()
            print( "  Fix:  ./setup.sh     (pins scikit-learn==1.7.2)")
        else:
            print( "  Fix:  ./setup.sh     then re-run")
        print()
        print( "  The smoke run skips LMNN, so it cannot catch this.")
        sys.exit(1)
print("  LMNN fits")
PYLMNN
  if [ $? -ne 0 ]; then exit 1; fi
fi

: > run.log
nohup "$PY" lcknn_experiments.py "--$MODE" >> run.log 2>&1 &
PID=$!
echo "$PID" > "$PIDFILE"

# Keep the Mac awake only while that process lives. -w exits with it; -s is
# system sleep only, so the display still sleeps normally.
if command -v caffeinate > /dev/null 2>&1; then
  nohup caffeinate -s -w "$PID" > /dev/null 2>&1 &
fi

sleep 2
if ! kill -0 "$PID" 2>/dev/null; then
  echo
  echo "The run stopped immediately. Last lines of run.log:"
  tail -20 run.log
  rm -f "$PIDFILE"
  exit 1
fi

echo
echo "started: $MODE run, pid $PID"
echo "log    : $HERE/run.log"
echo
echo "  ./status.sh        one snapshot"
echo "  ./status.sh -f     watch the stages go by, live"
echo "  ./status.sh -w     live dashboard (add seconds, e.g. -w 30)"
echo "  tail -f run.log    watch the log scroll"
echo "  ./stop.sh          stop the run"
echo
echo "When it finishes, the results are in LCKNN_results_<timestamp>/, with the"
echo "paper's tables and figures in its paper/ folder. Then:"
echo "  ./run.sh verify LCKNN_results_<timestamp>"
echo
echo "You can close this terminal. The run continues."
