#!/usr/bin/env python3
# =============================================================================
#  verify_results.py
#
#  Checks that a results folder supports every number the paper quotes.
#
#      python verify_results.py                 # the stored results
#      python verify_results.py LCKNN_results_<stamp>   # a run of your own
#
#  It rebuilds the paper's tables and figures from the folder into a
#  temporary directory (nothing in the folder is changed), then compares the
#  numbers with the values printed in the paper. It downloads nothing and
#  fits no model, so it takes about a minute.
#
#  On the stored results every check must pass. On a fresh full run the
#  numbers should agree to the stated tolerance; runtimes depend on the
#  machine and are reported, not checked. A smoke run is far smaller than
#  the paper's run, so for a smoke folder only the structure is checked.
# =============================================================================

import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_paper_results as MP                     # noqa: E402

STORED = os.path.join(HERE, "results", "LCKNN_results_final")

# -----------------------------------------------------------------------------
#  The numbers printed in the paper.  (name, key path, value, tolerance)
#  Key paths index paper/key_numbers.json.
# -----------------------------------------------------------------------------
MEAN, PVAL, COUNT = 5e-5, 5e-4, 0

PAPER = [
    # Table 4 and Section 6.2: mean accuracy over 16 datasets and 800 folds
    ("P3 clean, Distance-KNN",   ["mean_accuracy", "P3|clean|Distance-KNN"], 0.8630, MEAN),
    ("P3 clean, LCKNN-F",        ["mean_accuracy", "P3|clean|LCKNN-F"],      0.8579, MEAN),
    ("P3 clean, LCKNN-A",        ["mean_accuracy", "P3|clean|LCKNN-A"],      0.8571, MEAN),
    ("P3 clean, KNN",            ["mean_accuracy", "P3|clean|KNN"],          0.8515, MEAN),
    ("P3 noisy, Distance-KNN",   ["mean_accuracy", "P3|noisy|Distance-KNN"], 0.8574, MEAN),
    ("P3 noisy, LCKNN-F",        ["mean_accuracy", "P3|noisy|LCKNN-F"],      0.8532, MEAN),
    ("P3 noisy, VW-KNN",         ["mean_accuracy", "P3|noisy|VW-KNN"],       0.8478, MEAN),
    ("P1 clean, KNN",            ["mean_accuracy", "P1|clean|KNN"],          0.8443, MEAN),
    ("P2 clean, LMNN",           ["mean_accuracy", "P2|clean|LMNN"],         0.8545, MEAN),
    ("P2 clean, NCA",            ["mean_accuracy", "P2|clean|NCA"],          0.8570, MEAN),
    # Section 6.2: Friedman tests and the critical difference
    ("Friedman p, P1 clean",     ["friedman_p", "P1|clean"], 0.196, 1e-3),
    ("Friedman p, P1 noisy",     ["friedman_p", "P1|noisy"], 0.192, 1e-3),
    ("Friedman p, P2 clean",     ["friedman_p", "P2|clean"], 0.432, 1e-3),
    ("Friedman p, P2 noisy",     ["friedman_p", "P2|noisy"], 0.207, 1e-3),
    ("Friedman p, P3 clean",     ["friedman_p", "P3|clean"], 0.159, 1e-3),
    ("Friedman p, P3 noisy",     ["friedman_p", "P3|noisy"], 0.423, 1e-3),
    ("Critical difference",      ["critical_difference"],    2.625, 1e-3),
    # Table 7: paired comparisons under P3
    ("P3 clean F-Dist, fold diff",   ["pairwise", "P3|clean|LCKNN-F|Distance-KNN", "fold_diff"], -0.0051, MEAN),
    ("P3 clean F-Dist, W/T/L",       ["pairwise", "P3|clean|LCKNN-F|Distance-KNN", "ds_WTL"], "3/1/12", COUNT),
    ("P3 clean F-Dist, dataset p",   ["pairwise", "P3|clean|LCKNN-F|Distance-KNN", "ds_p_holm"], 0.1024, PVAL),
    ("P3 noisy F-VW, fold diff",     ["pairwise", "P3|noisy|LCKNN-F|VW-KNN", "fold_diff"], 0.0053, MEAN),
    ("P3 noisy F-VW, W/T/L",         ["pairwise", "P3|noisy|LCKNN-F|VW-KNN", "ds_WTL"], "12/2/2", COUNT),
    ("P3 noisy F-VW, dataset p",     ["pairwise", "P3|noisy|LCKNN-F|VW-KNN", "ds_p_holm"], 0.0157, PVAL),
    ("P3 noisy F-Dist, fold diff",   ["pairwise", "P3|noisy|LCKNN-F|Distance-KNN", "fold_diff"], -0.0042, MEAN),
    ("P3 noisy F-Dist, W/T/L",       ["pairwise", "P3|noisy|LCKNN-F|Distance-KNN", "ds_WTL"], "7/2/7", COUNT),
    ("P3 noisy F-Dist, dataset p",   ["pairwise", "P3|noisy|LCKNN-F|Distance-KNN", "ds_p_holm"], 1.0, PVAL),
    # Section 6.1: the credibility signal under 20% label corruption
    ("AUC of credibility",           ["signal", "auc_credibility"], 0.939, 1e-3),
    ("AUC of overlap",               ["signal", "auc_overlap"], 0.500, 1e-3),
    ("Neighbour pairs seen",         ["signal", "pairs"], 68836, COUNT),
    ("Vote share, plain vote",       ["signal", "vote_share_plain"], 0.2186, MEAN),
    ("Vote share, LCKNN-F",          ["signal", "vote_share_LCKNN_F"], 0.1775, MEAN),
    ("Decisions changed, flip20 F",  ["decision_changes", "flip20_F", "changed"], 257, COUNT),
    ("  of which corrected",         ["decision_changes", "flip20_F", "fixed"], 147, COUNT),
    ("  of which broken",            ["decision_changes", "flip20_F", "broken"], 90, COUNT),
    ("Decisions changed, clean F",   ["decision_changes", "clean_F", "changed"], 165, COUNT),
    # Tables 9 and 10: label corruption
    ("rho=0.20, LCKNN-F",            ["label_noise_mean", "LCKNN-F|0.2"], 0.8310, MEAN),
    ("rho=0.20, NCA",                ["label_noise_mean", "NCA|0.2"], 0.8015, MEAN),
    ("rho=0.20, F vs NCA, W/T/L",    ["label_noise_tests", "0.2|NCA", "WTL"], "16/0/0", COUNT),
    ("rho=0.20, F vs NCA, p",        ["label_noise_tests", "0.2|NCA", "p_holm"], 0.0002, PVAL),
    ("rho=0.20, F vs KNN, W/T/L",    ["label_noise_tests", "0.2|KNN", "WTL"], "14/0/2", COUNT),
    ("rho=0.20, F vs VW, W/T/L",     ["label_noise_tests", "0.2|VW-KNN", "WTL"], "10/0/6", COUNT),
    # Table 8: ablation
    ("Ablation, F full, clean",      ["ablation", "LCKNN-F|C + O + d (full)|0"], 0.85942, MEAN),
    ("Ablation, F none, clean",      ["ablation", "LCKNN-F|none (majority)|0"], 0.85184, MEAN),
    ("Ablation, F full, noisy",      ["ablation", "LCKNN-F|C + O + d (full)|0.1"], 0.85420, MEAN),
    # Section 3.4: the weight cap
    ("Cap, F capped",                ["weight_cap", "LCKNN-F|capped"], 0.86182, MEAN),
    ("Cap, F uncapped",              ["weight_cap", "LCKNN-F|uncapped"], 0.86274, MEAN),
    # Table 12: the excluded dataset, clean data
    ("Statlog, KNN",                 ["statlog_clean", "KNN", "Mean_Accuracy"], 0.7098, MEAN),
    ("Statlog, VW-KNN",              ["statlog_clean", "VW-KNN", "Mean_Accuracy"], 0.6997, MEAN),
    ("Statlog, LCKNN-F",             ["statlog_clean", "LCKNN-F", "Mean_Accuracy"], 0.7007, MEAN),
    ("Statlog, LMNN failed runs",    ["statlog_clean", "LMNN", "Failed"], 90, COUNT),
]

# Machine-dependent; checked exactly only on the stored results.
RUNTIME = [("Runtime ratio LMNN / LCKNN-F", ["runtime_ratio_LMNN_over_LCKNN_F"], 17.9, 0.05)]


def get(K, path):
    for p in path:
        K = K[p]
    return K


def same(a, b, tol):
    if isinstance(b, str):
        return str(a) == b
    return abs(float(a) - float(b)) <= tol + 1e-12


def check_structure(d, out, failures):
    """Checks that hold for any run, smoke or full."""
    print("\nStructure")
    print("-" * 70)
    ok = []
    sheet = d["sheet"]
    for s in ("Dataset_Metadata", "Foldwise_Raw", "Tuned_Foldwise_Raw",
              "LabelNoise_Raw", "Component_Ablation", "WeightCap",
              "Noise_Sweep_Raw", "Sensitivity_k_Raw", "Scalability", "Runtime"):
        ok.append((f"workbook sheet {s}", sheet(s) is not None))
    a = d["all"]
    ok.append(("fold records have no missing accuracy",
               bool(a is not None and a.Accuracy.notna().all())))
    ok.append(("accuracies lie in [0, 1]",
               bool(a is not None and a.Accuracy.between(0, 1).all())))
    ok.append(("prediction records present",
               d["rec_ps"] is not None and d["rec_nb"] is not None))
    if d["rec_ps"] is not None:
        ps = d["rec_ps"]
        ok.append(("every recorded prediction has a true label",
                   bool(ps.y_true.notna().all())))
    figs = [f for f in os.listdir(os.path.join(out, "figures")) if f.endswith(".pdf")]
    tabs = os.listdir(os.path.join(out, "tables"))
    ok.append((f"paper figures built ({len(figs)})", len(figs) > 0))
    ok.append((f"paper tables built ({len(tabs)})", len(tabs) > 0))
    for name, good in ok:
        print(f"  [{'ok' if good else 'FAIL':>4}]  {name}")
        if not good:
            failures.append(name)


def check_numbers(K, runtime_exact, failures):
    print("\nNumbers quoted in the paper")
    print("-" * 70)
    for name, path, want, tol in PAPER:
        try:
            got = get(K, path)
        except Exception:
            print(f"  [FAIL]  {name:<32} missing")
            failures.append(name)
            continue
        good = same(got, want, tol)
        print(f"  [{'ok' if good else 'FAIL':>4}]  {name:<32} {str(got):>10}"
              f"   paper {want}")
        if not good:
            failures.append(name)
    for name, path, want, tol in RUNTIME:
        try:
            got = get(K, path)
        except Exception:
            got = None
        if runtime_exact:
            good = got is not None and same(got, want, tol)
            print(f"  [{'ok' if good else 'FAIL':>4}]  {name:<32} {str(got):>10}"
                  f"   paper {want}")
            if not good:
                failures.append(name)
        else:
            print(f"  [info]  {name:<32} {str(got):>10}   paper {want}"
                  f" (depends on the machine)")


def check_shipped_tables(folder, out, failures):
    """The stored folder ships its paper/ outputs; they must equal a rebuild."""
    shipped = os.path.join(folder, "paper", "tables")
    if not os.path.isdir(shipped):
        return
    print("\nShipped LaTeX tables against a fresh rebuild")
    print("-" * 70)
    for f in sorted(os.listdir(shipped)):
        new = os.path.join(out, "tables", f)
        good = os.path.exists(new) and open(new).read() == open(os.path.join(shipped, f)).read()
        print(f"  [{'ok' if good else 'FAIL':>4}]  {f}")
        if not good:
            failures.append(f"table {f}")


def main():
    folder = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else STORED
    if not os.path.isdir(folder):
        sys.exit(f"not a folder: {folder}")
    man = {}
    mp = os.path.join(folder, "run_manifest.json")
    if os.path.exists(mp):
        man = json.load(open(mp))
    mode = man.get("mode", "FULL")
    stored = os.path.samefile(folder, STORED) if os.path.isdir(STORED) else False

    print("=" * 70)
    print(" LCKNN results check")
    print("=" * 70)
    print(f" folder : {folder}")
    print(f" mode   : {mode}" + ("   (stored results of the paper)" if stored else ""))

    tmp = tempfile.mkdtemp(prefix="lcknn_verify_")
    failures = []
    try:
        d, S, K, skipped = MP.build(folder, out=tmp, quiet=True)
        if skipped:
            print("\n built with omissions:")
            for s in skipped:
                print("   -", s)
            if mode == "FULL":
                failures += [f"build: {s}" for s in skipped]
        check_structure(d, tmp, failures)
        if mode == "FULL":
            check_numbers(K, runtime_exact=stored, failures=failures)
            if stored:
                check_shipped_tables(folder, tmp, failures)
        else:
            print("\n A smoke run uses one seed, three folds and the built-in")
            print(" datasets only, so its numbers are not the paper's; only the")
            print(" structure is checked. Run ./run.sh full for the paper's numbers.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 70)
    if failures:
        print(f" {len(failures)} check(s) FAILED:")
        for f in failures:
            print("   -", f)
        print("=" * 70)
        return 1
    print(" all checks passed")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
