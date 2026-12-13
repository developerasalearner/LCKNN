#!/usr/bin/env python3
"""
Checks that the four Kaggle datasets can actually be downloaded.

    python3 check_kaggle.py

It re-runs itself inside .venv when ./setup.sh has built one, so it always
tests the interpreter run.sh will use.

Run this before ./run.sh full. Four of the sixteen datasets come from Kaggle,
and without working credentials the full run stops at the loading stage. This
takes under a minute and tells you which of the three things is wrong:
no credentials, bad credentials, or no network.

The token itself is never printed.
"""
import os
import sys
from pathlib import Path

# If .venv exists and we are not already inside it, re-exec there. The venv
# is where setup.sh pinned scikit-learn and kagglehub, so this makes
# "python3 check_kaggle.py" test the same interpreter run.sh will use,
# whichever python the user happens to type.
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE / ".venv" / "bin" / "python",
              _HERE / ".venv" / "Scripts" / "python.exe"):
    if _cand.exists() and Path(sys.prefix).resolve() != (_HERE / ".venv").resolve():
        os.execv(str(_cand), [str(_cand), str(Path(__file__).resolve())] + sys.argv[1:])

HOME = Path.home()
OK, BAD = "  [ok]  ", "  [--]  "


def show_sources():
    """Report every place kagglehub looks, in the order it looks."""
    print("Credential sources, in the order kagglehub checks them:\n")
    found = []

    tok = os.environ.get("KAGGLE_API_TOKEN")
    if tok:
        print(OK + "KAGGLE_API_TOKEN environment variable is set")
        found.append("KAGGLE_API_TOKEN")
    else:
        print(BAD + "KAGGLE_API_TOKEN environment variable not set")

    for name in ("access_token", "access_token.txt"):
        p = HOME / ".kaggle" / name
        if p.exists():
            n = len(p.read_text().strip())
            if n == 0:
                print(BAD + f"~/.kaggle/{name} exists but is EMPTY")
            else:
                print(OK + f"~/.kaggle/{name} exists ({n} characters)")
                found.append(f"~/.kaggle/{name}")
        else:
            print(BAD + f"~/.kaggle/{name} not found")

    for var in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        if os.environ.get(var):
            print(OK + f"{var} environment variable is set")
        else:
            print(BAD + f"{var} environment variable not set")
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        found.append("KAGGLE_USERNAME + KAGGLE_KEY")

    kj = Path(os.environ.get("KAGGLE_CONFIG_DIR", HOME / ".kaggle")) / "kaggle.json"
    if kj.exists():
        print(OK + f"{kj} exists (legacy format)")
        found.append(str(kj))
    else:
        print(BAD + f"{kj} not found (legacy format)")

    print()
    return found


def main():
    print("=" * 66)
    print(" Kaggle access check")
    print("=" * 66 + "\n")

    try:
        import kagglehub
    except ImportError:
        print("kagglehub is not installed.")
        print("  pip install kagglehub")
        return 1
    print(f"kagglehub {getattr(kagglehub, '__version__', '?')}\n")

    found = show_sources()

    try:
        from kagglehub.config import get_kaggle_credentials
        creds = get_kaggle_credentials()
        if creds is None:
            print("kagglehub resolved NO credentials.\n")
        else:
            print("kagglehub resolved credentials successfully.\n")
    except Exception as e:
        print(f"could not query kagglehub config: {e}\n")
        creds = None

    if not found and creds is None:
        print("-" * 66)
        print("NOTHING TO AUTHENTICATE WITH. To fix:")
        print("  1. Open kaggle.com and sign in")
        print("  2. Your avatar -> Settings -> API -> Create New Token.")
        print("     A file called kaggle.json downloads.")
        print("  3. Move it into place:")
        print()
        print("       mkdir -p ~/.kaggle")
        print("       mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json")
        print("       chmod 600 ~/.kaggle/kaggle.json")
        print()
        print("  Then run this check again.")
        return 1

    # The real test: load all four exactly as the pipeline does.
    print("-" * 66)
    print("Loading all four Kaggle datasets, as the pipeline does")
    print("-" * 66 + "\n")
    import pandas as pd
    from kagglehub import KaggleDatasetAdapter
    _kag_load = getattr(kagglehub, "dataset_load", None) or kagglehub.load_dataset

    LOADERS = [
        ("Lung Cancer", "vasanth3406/survey-lung-cancer-dataset",
         None, "LUNG_CANCER"),
        ("Disease", "uom190346a/disease-symptoms-and-patient-profile-dataset",
         "Disease_symptom_and_patient_profile_dataset.csv", "Outcome Variable"),
        ("Titanic", "yasserh/titanic-dataset", "Titanic-Dataset.csv", "Survived"),
        ("Diabetes", "saurabh00007/diabetescsv", "diabetes.csv", "Outcome"),
    ]
    good, last_err = 0, ""
    for name, dpath, file, target in LOADERS:
        try:
            if file is None:
                p = kagglehub.dataset_download(dpath)
                csv = next(f for f in os.listdir(p) if f.endswith(".csv"))
                df = pd.read_csv(os.path.join(p, csv))
            elif name == "Titanic":
                df = pd.read_csv(kagglehub.dataset_download(dpath, file))
                df = df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)
            else:
                df = _kag_load(KaggleDatasetAdapter.PANDAS, dpath, file)
            if target not in df.columns:
                print(f"  [BAD]  {name:<13} loaded {df.shape}, but the target "
                      f"column '{target}' is missing")
                print(f"         columns found: {list(df.columns)[:8]}")
                continue
            print(f"  [ok]   {name:<13} {df.shape[0]:>5} rows x "
                  f"{df.shape[1]:>2} cols   target '{target}', "
                  f"{df[target].nunique()} classes")
            good += 1
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            print(f"  [FAIL] {name:<13} {type(e).__name__}: {str(e)[:120]}")

    print(f"\n  {good} of 4 loaded.")
    if good == 4:
        print("\nAll four are fine. With scikit-learn (8) and UCI (4) that")
        print("gives the 16 datasets the paper uses. Ready for ./run.sh full")
        return 0
    else:
        msg = last_err
        print()
        low = msg.lower()
        if not msg:
            print("  The datasets downloaded, so the credentials are fine, but")
            print("  a target column was not where the pipeline expects it.")
            print("  The dataset has been revised on Kaggle. Report the column")
            print("  list printed above; the loader needs updating, not the")
            print("  token.")
        # Network symptoms are tested FIRST. A proxy or gateway failure often
        # carries "403 Forbidden" in its text, which would otherwise be
        # misread as Kaggle rejecting the token.
        elif any(k in low for k in ("proxyerror", "connectionerror", "sslerror",
                                    "max retries", "tunnel", "getaddrinfo",
                                    "gaierror", "nodename", "servname",
                                    "timed out", "timeout", "temporary failure",
                                    "name resolution", "unreachable",
                                    "connection refused", "connection reset",
                                    "no route to host", "offline")):
            print("  This is a network failure, not a credentials problem:")
            print("  the request never reached Kaggle. Check the connection,")
            print("  any VPN or proxy, and retry.")
        elif any(k in low for k in ("401", "unauthor", "invalid credential",
                                    "authenticat", "expired", "api key",
                                    "token")):
            print("  Kaggle rejected the credentials, so the token has most")
            print("  likely expired. Create a new one at kaggle.com ->")
            print("  Settings -> API -> Create New Token, then:")
            print("     mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json")
            print("     chmod 600 ~/.kaggle/kaggle.json")
        elif "403" in low or "forbidden" in low:
            print("  Kaggle returned 403. Either the token lacks access, or")
            print("  you have not accepted that dataset's terms. Open the")
            print("  dataset page on kaggle.com, accept any rules shown, and")
            print("  retry. If every dataset gives 403, regenerate the token.")
        elif "404" in low or "not found" in low:
            print("  The dataset path could not be found. That is unusual for")
            print("  a public dataset; retry, and if it persists the dataset")
            print("  may have been renamed on Kaggle.")
        else:
            print("  Unrecognised error. The text beside each dataset above is")
            print("  what the loader returned.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
