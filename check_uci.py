#!/usr/bin/env python3
"""
Checks that the UCI datasets can actually be downloaded.

    python3 check_uci.py

It re-runs itself inside .venv when ./setup.sh has built one.

Four of the sixteen datasets come from UCI (Heart Disease, Sonar, Ionosphere,
Glass Identification), plus Statlog Vehicle, which is optional. This script
reports the TLS certificate situation first, because that is the usual cause
of a UCI failure on macOS, then tries each dataset by all three routes the
pipeline uses.
"""
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE / ".venv" / "bin" / "python",
              _HERE / ".venv" / "Scripts" / "python.exe"):
    if _cand.exists() and Path(sys.prefix).resolve() != (_HERE / ".venv").resolve():
        os.execv(str(_cand), [str(_cand), str(Path(__file__).resolve())] + sys.argv[1:])

SPECS = [("Heart Disease", 45, "heart-statlog", True),
         ("Sonar", 151, "sonar", True),
         ("Ionosphere", 52, "ionosphere", True),
         ("Glass Identification", 42, "glass", True),
         ("Statlog Vehicle", 149, "vehicle", False)]


def certificates():
    """Report and repair the certificate situation. Returns the CA path."""
    import ssl
    print("TLS certificates")
    print("-" * 66)
    p = ssl.get_default_verify_paths()
    print(f"  python resolves cafile to : {p.cafile}")
    print(f"  openssl default cafile    : {p.openssl_cafile}")
    sysok = p.cafile and os.path.exists(p.cafile)
    print(f"  that file exists          : {'yes' if sysok else 'NO'}")

    ca = None
    try:
        import certifi
        ca = certifi.where()
        print(f"  certifi bundle            : {ca}")
        print(f"  certifi bundle exists     : "
              f"{'yes' if os.path.exists(ca) else 'NO'}")
    except ImportError:
        print("  certifi                   : NOT INSTALLED")

    if ca and os.path.exists(ca):
        # Exactly what the pipeline does, and why it now works where a plain
        # ucimlrepo call does not: ucimlrepo reads the data CSV with a bare
        # pandas.read_csv(url), which uses the system store.
        os.environ.setdefault("SSL_CERT_FILE", ca)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", ca)
        print("  -> pointed SSL_CERT_FILE at the certifi bundle")
    elif not sysok:
        print()
        print("  No usable certificate store. Install certifi:")
        print("      ./setup.sh")
        return None
    print()
    return ca


def try_routes(name, rid, slug):
    """Try the three routes in the pipeline's order; return the winner."""
    import pandas as pd
    errs = []

    def via_ucimlrepo():
        from ucimlrepo import fetch_ucirepo
        r = fetch_ucirepo(id=rid)
        return r.data.features.shape

    def via_direct():
        import json, ssl, urllib.request, io
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
        api = f"https://archive.ics.uci.edu/api/dataset?id={int(rid)}"
        with urllib.request.urlopen(api, context=ctx, timeout=60) as r:
            meta = json.load(r)
        if meta.get("status") != 200:
            raise RuntimeError(meta.get("message", "UCI API error"))
        url = meta["data"].get("data_url")
        if not url:
            raise RuntimeError("no data_url")
        with urllib.request.urlopen(url, context=ctx, timeout=120) as r:
            df = pd.read_csv(io.BytesIO(r.read()))
        return df.shape

    def via_openml():
        from sklearn.datasets import fetch_openml
        b = fetch_openml(name=slug, version=1, as_frame=True, parser="auto")
        return b.data.shape

    for label, fn in (("ucimlrepo", via_ucimlrepo),
                      ("UCI-direct", via_direct),
                      ("OpenML", via_openml)):
        try:
            shape = fn()
            return label, shape, errs
        except Exception as e:
            errs.append((label, f"{type(e).__name__}: {str(e)[:90]}"))
    return None, None, errs


def main():
    print("=" * 66)
    print(" UCI access check")
    print("=" * 66 + "\n")
    certificates()

    print("Datasets")
    print("-" * 66)
    required_ok = 0
    all_errs = []
    for name, rid, slug, required in SPECS:
        tag = "" if required else "  (optional)"
        label, shape, errs = try_routes(name, rid, slug)
        if label:
            print(f"  [ok]   {name:<22} via {label:<11} {shape}{tag}")
            if required:
                required_ok += 1
        else:
            print(f"  [FAIL] {name:<22} all three routes failed{tag}")
            for lb, msg in errs:
                print(f"             {lb:<11} {msg}")
            all_errs += [m for _, m in errs]

    print(f"\n  {required_ok} of 4 required UCI datasets loaded.")
    if required_ok == 4:
        print("\nUCI is fine. With scikit-learn (8) and Kaggle (4) that gives")
        print("the 16 datasets the paper uses.")
        return 0

    joined = " ".join(all_errs).lower()
    print()
    if "certificate" in joined or "ssl" in joined:
        print("  This is a TLS certificate failure, not a loader problem.")
        print("  On macOS, a Python installed from python.org ships with an")
        print("  empty certificate store until you run its installer step:")
        print()
        print("    open /Applications/Python*/Install\\\\ Certificates.command")
        print()
        print("  Then run ./setup.sh again. The pipeline also points")
        print("  SSL_CERT_FILE at certifi's bundle itself, so if this script")
        print("  still fails after that, the cause is elsewhere.")
    elif any(k in joined for k in ("timed out", "timeout", "connection",
                                   "unreachable", "gaierror", "nodename",
                                   "resolve", "refused")):
        print("  The requests did not reach UCI. Check the connection, and")
        print("  any VPN or firewall. UCI's archive is also occasionally")
        print("  down; retrying later is worth a try before anything else.")
    elif "503" in joined or "502" in joined or "500" in joined:
        print("  UCI's server returned an error. This is their end; retry")
        print("  later.")
    else:
        print("  Unrecognised failure. The messages beside each dataset above")
        print("  are what the three routes returned.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
