#!/usr/bin/env bash
# Builds .venv from requirements.txt and proves the environment works.
#
#     ./setup.sh
#
# Safe to re-run; it rebuilds .venv from scratch each time.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1

PY="${PYTHON:-python3}"
if ! command -v "$PY" > /dev/null 2>&1; then
  echo "No '$PY' on PATH. Install Python 3.10 or newer, or set PYTHON=..."
  exit 1
fi

echo "=============================================================="
echo " LCKNN environment setup"
echo "=============================================================="
echo "python     : $("$PY" --version 2>&1)  ($(command -v "$PY"))"

"$PY" - <<'PYVER' || exit 1
import sys
if sys.version_info < (3, 10):
    print(f"  Python {sys.version_info.major}.{sys.version_info.minor} is too "
          f"old; 3.10 or newer is needed.")
    sys.exit(1)
PYVER

if [ -d .venv ]; then
  echo "removing the existing .venv ..."
  rm -rf .venv
fi

echo "creating .venv ..."
"$PY" -m venv .venv || { echo "venv creation failed."; exit 1; }
VPY=".venv/bin/python"
[ -x "$VPY" ] || VPY=".venv/Scripts/python.exe"
[ -x "$VPY" ] || { echo "cannot find the venv interpreter."; exit 1; }

echo "upgrading pip ..."
"$VPY" -m pip install --quiet --upgrade pip || exit 1

echo "installing requirements (a few minutes) ..."
if ! "$VPY" -m pip install --quiet -r requirements.txt; then
  echo
  echo "Installation failed. The output above says which package."
  echo "If it is scikit-learn==1.7.2, no wheel exists for this Python"
  echo "version; install Python 3.12 and re-run as:"
  echo "    PYTHON=python3.12 ./setup.sh"
  exit 1
fi

echo
echo "--------------------------------------------------------------"
echo " self-test"
echo "--------------------------------------------------------------"
"$VPY" - <<'PYTEST' || exit 1
import sys, warnings

mods = ["numpy", "scipy", "pandas", "matplotlib", "openpyxl", "sklearn",
        "metric_learn", "ucimlrepo", "kagglehub", "certifi"]
missing = []
for m in mods:
    try:
        mod = __import__(m)
        print(f"  [ok]   {m:<13} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"  [FAIL] {m:<13} {type(e).__name__}: {e}")
        missing.append(m)
if missing:
    print("\n  Imports failed: " + " ".join(missing))
    sys.exit(1)

# The decisive check. The smoke run does not touch LMNN or NCA, so without
# this a broken metric-learn/scikit-learn pairing would only show up as LMNN
# and NCA missing from the finished results of the full run.
print("\n  fitting LMNN and NCA from metric-learn ...")
import numpy as np
from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier
X, y = make_classification(n_samples=200, n_features=8, n_informative=4,
                           n_classes=3, random_state=0)
ok = True
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        from metric_learn import LMNN
        Xt = LMNN(n_neighbors=3, max_iter=20, random_state=0).fit_transform(X, y)
        a = KNeighborsClassifier(n_neighbors=3).fit(Xt, y).score(Xt, y)
        print(f"  [ok]   LMNN fits, train accuracy {a:.4f}")
    except Exception as e:
        ok = False
        print(f"  [FAIL] LMNN: {type(e).__name__}: {e}")
        if "force_all_finite" in str(e):
            import sklearn
            print()
            print(f"         scikit-learn {sklearn.__version__} removed the")
            print( "         argument metric-learn 0.7.0 passes. Pin")
            print( "         scikit-learn==1.7.2 in requirements.txt and")
            print( "         re-run ./setup.sh. Do NOT start the full run:")
            print( "         LMNN would be absent from every fold.")
    try:
        from metric_learn import NCA
        Xt = NCA(max_iter=20, random_state=0).fit_transform(X, y)
        a = KNeighborsClassifier(n_neighbors=3).fit(Xt, y).score(Xt, y)
        print(f"  [ok]   NCA  fits, train accuracy {a:.4f}")
    except Exception as e:
        ok = False
        print(f"  [FAIL] NCA: {type(e).__name__}: {e}")

# TLS. The usual cause of a UCI failure on macOS is a Python whose
# certificate store was never populated; certifi gives the pipeline a bundle
# to fall back on regardless.
import ssl, certifi, os as _os
_p = ssl.get_default_verify_paths()
_sys_ok = bool(_p.cafile and _os.path.exists(_p.cafile))
print(f"\n  certifi bundle: {certifi.where()}")
if _sys_ok:
    print("  [ok]   the system certificate store is usable too")
else:
    print("  note:  this Python has no usable system certificate store.")
    print("         The pipeline sets SSL_CERT_FILE to the certifi bundle at")
    print("         start-up, so UCI downloads should still work. If")
    print("         check_uci.py disagrees, run the macOS installer step:")
    print("           open /Applications/Python*/Install\\ Certificates.command")
sys.exit(0 if ok else 1)
PYTEST

mkdir -p docs
{
  echo "# Resolved environment"
  echo "# Written by setup.sh on $(date -u '+%Y-%m-%d %H:%M UTC')"
  echo "# Cite these versions for provenance."
  echo
  "$VPY" --version 2>&1
  echo
  "$VPY" -m pip freeze
} > docs/ENVIRONMENT.txt
echo
echo "  recorded the resolved versions in docs/ENVIRONMENT.txt"

echo
echo "=============================================================="
echo " environment ready"
echo "=============================================================="
echo
echo "run.sh picks up .venv automatically. Next:"
echo
echo "  ./run.sh verify            check the stored results (about a minute)"
echo "  ./run.sh smoke             end-to-end check, a few minutes"
echo "  python3 check_kaggle.py    confirm the four Kaggle datasets"
echo "  python3 check_uci.py       confirm the UCI datasets"
echo "  ./run.sh full              the full run, 14-22 hours"
