#!/usr/bin/env python3
# =============================================================================
#  make_paper_results.py
#
#  Builds every table and figure of the paper, and of its supplementary
#  material, from the output folder of one pipeline run.
#
#      python make_paper_results.py                      # newest run folder
#      python make_paper_results.py LCKNN_results_<stamp>
#      python make_paper_results.py results/LCKNN_results_final
#
#  Output, inside the run folder:
#      paper/tables/    LaTeX tables (Tables 1-13 of the paper where they
#                       hold data, and Tables S1-S10)
#      paper/figures/   Figures 2-12 and S1 (PDF, with a PNG preview)
#      paper/key_numbers.json   every number quoted in the text
#
#  It fits no model and downloads nothing. On a smoke run it builds what the
#  smaller run allows and lists what it skipped.
# =============================================================================

import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lcknn_experiments as LX                       # noqa: E402

import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import matplotlib.ticker as mticker                  # noqa: E402
from scipy.stats import wilcoxon                     # noqa: E402

ORDER = LX.MODEL_ORDER
BASE = LX.BASELINES
TIE = LX.TIE_THRESHOLD
SEEDS = LX.SEEDS
AB = {"KNN": "KNN", "VW-KNN": "VW", "Distance-KNN": "Dist.",
      "Kernel-KNN": "Kern.", "LMNN": "LMNN", "NCA": "NCA",
      "LCKNN-F": "LC-F", "LCKNN-A": "LC-A"}

# The three predictions shown in Table 11 of the paper.
CASES = [("flip20", "Digits", 1, 951),
         ("clean", "Glass Identification", 7, 111),
         ("clean", "Lung Cancer", 2, 113)]


# =============================================================================
#  LOADING
# =============================================================================

def find_run(arg=None):
    if arg:
        if not os.path.isdir(arg):
            sys.exit(f"not a folder: {arg}")
        return os.path.abspath(arg)
    runs = sorted(glob.glob(os.path.join(HERE, "LCKNN_results_*")))
    runs = [r for r in runs if os.path.isdir(r)]
    if runs:
        return runs[-1]
    stored = os.path.join(HERE, "results", "LCKNN_results_final")
    if os.path.isdir(stored):
        return stored
    sys.exit("no run folder found; pass one as an argument")


def load_run(folder):
    xlsx = os.path.join(folder, "LCKNN_Results.xlsx")
    if not os.path.exists(xlsx):
        sys.exit(f"no LCKNN_Results.xlsx in {folder}")
    book = pd.ExcelFile(xlsx)
    sheets = {s: None for s in book.sheet_names}

    def sheet(name):
        if name not in sheets:
            return None
        if sheets[name] is None:
            sheets[name] = book.parse(name)
        return sheets[name]

    d = {"folder": folder, "sheet": sheet}
    fr = sheet("Foldwise_Raw")
    tuned = sheet("Tuned_Foldwise_Raw")
    cols = ["Seed", "Protocol", "Noise", "Dataset", "Fold", "Model",
            "Accuracy", "MacroF1", "BalancedAcc"]
    parts = []
    if fr is not None:
        f = fr[cols].copy()
        f["Protocol"] = f.Protocol.replace({"original": "P1", "matched-k": "P2"})
        parts.append(f)
    if tuned is not None:
        t = tuned[cols].copy()
        t["Protocol"] = "P3"
        parts.append(t)
    d["all"] = pd.concat(parts, ignore_index=True) if parts else None
    d["models"] = [m for m in ORDER if d["all"] is not None
                   and m in set(d["all"].Model)]
    rec = os.path.join(folder, "prediction_records")
    ps = os.path.join(rec, "records_per_prediction.csv.gz")
    nb = os.path.join(rec, "records_neighbours.csv.gz")
    d["rec_ps"] = pd.read_csv(ps) if os.path.exists(ps) else None
    d["rec_nb"] = pd.read_csv(nb) if os.path.exists(nb) else None
    return d


# =============================================================================
#  STATISTICS
# =============================================================================

def holm(p):
    return LX.holm(p)


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fd(x, d=4):
    return f"{x:+.{d}f}".replace("-", "$-$")


def dstab(d, proto, noise, met="Accuracy"):
    a = d["all"]
    s = a[(a.Protocol == proto) & (a.Noise == noise)]
    t = s.groupby(["Dataset", "Model"])[met].mean().unstack()
    return t[[m for m in ORDER if m in t.columns]]


def compare(d, proto, noise, ref="LCKNN-F", met="Accuracy"):
    """LCKNN setting against each baseline, at the fold and dataset level."""
    a = d["all"]
    s = a[(a.Protocol == proto) & (a.Noise == noise)]
    piv = s.pivot_table(index=["Dataset", "Seed", "Fold"], columns="Model",
                        values=met)
    dpiv = s.groupby(["Dataset", "Model"])[met].mean().unstack()
    rows = []
    for b in [m for m in BASE if m in piv.columns]:
        x, y = piv[ref].values, piv[b].values
        ok = ~(np.isnan(x) | np.isnan(y))
        x, y = x[ok], y[ok]
        dd = x - y
        pair = dpiv[[ref, b]].dropna()
        e = (pair[ref] - pair[b]).values
        rows.append(dict(
            Ref=ref, Base=b, diff=dd.mean(),
            W=int((dd > TIE).sum()), L=int((dd < -TIE).sum()),
            delta=LX.cliffs_delta(x, y),
            p=wilcoxon(x, y)[1] if np.any(dd != 0) else 1.0,
            dW=int((e > TIE).sum()), dT=int((np.abs(e) <= TIE).sum()),
            dL=int((e < -TIE).sum()), ddiff=e.mean(),
            ddelta=LX.cliffs_delta(pair[ref].values, pair[b].values),
            dp=wilcoxon(pair[ref], pair[b])[1] if np.any(e != 0) else 1.0))
    r = pd.DataFrame(rows)
    if len(r):
        r["p_holm"] = holm(r.p)
        r["dp_holm"] = holm(r.dp)
    return r


def friedman(d, proto, noise):
    a = d["all"]
    s = a[a.Protocol == proto].rename(columns={})
    return LX.friedman_block(s, noise)


# =============================================================================
#  TABLE WRITERS
# =============================================================================

def table(caption, label, colspec, header, rows, size="\\footnotesize",
          rule_end="\\botrule"):
    return "\n".join(
        ["\\begin{table}[htbp]", "\\caption{" + caption + "}\\label{" + label + "}",
         size, "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}" + colspec + "}",
         "\\toprule%"] + header + ["\\midrule"] + rows +
        [rule_end, "\\end{tabular*}", "\\end{table}"]) + "\n"


def bold_row(vals, best, fmt="{:.4f}", tol=5e-5):
    return [("\\textbf{" + fmt.format(v) + "}") if abs(v - best) < tol
            else fmt.format(v) for v in vals]


def t_protocols(d):
    a = d["all"]
    m = a.groupby(["Noise", "Protocol", "Model"]).Accuracy.mean()
    rows = []
    for mo in d["models"]:
        rows.append(mo + " & " + " & ".join(
            f"{m.get((n, p, mo), np.nan):.4f}" for n in (0.0, 0.1)
            for p in ("P1", "P2", "P3")) + " \\\\")
    return table(
        "Mean accuracy over the sixteen datasets under the three protocols. "
        "Each value is a mean over 800 outer folds. LCKNN-F and LCKNN-A search "
        "$k$ under every protocol, so their values do not change; under P3 the "
        "six methods without a decay parameter are the same as under P2",
        "tab:protocols", "lrrrrrr",
        [" & \\multicolumn{3}{c}{Clean} & \\multicolumn{3}{c}{Noisy, $\\sigma=0.1$} "
         "\\\\\\cmidrule{2-4}\\cmidrule{5-7}",
         "Method & P1 & P2 & P3 & P1 & P2 & P3 \\\\"], rows, "\\normalsize")


def t_accuracy(d, noise, label, caption, met="Accuracy"):
    t = dstab(d, "P3", noise, met)
    rows = []
    for ds, r in t.iterrows():
        rows.append(f"{ds} & " + " & ".join(bold_row(r.values, r.max())) + " \\\\")
    rows.append("\\midrule")
    mean = t.mean()
    rows.append("Mean & " + " & ".join(bold_row(mean.values, mean.max())) + " \\\\")
    rk = t.rank(axis=1, ascending=False).mean()
    rows.append("Mean rank & " + " & ".join(
        bold_row(rk.values, rk.min(), "{:.2f}", 1e-9)) + " \\\\")
    return table(caption, label, "l" + "r" * len(t.columns),
                 ["Dataset & " + " & ".join(AB[m] for m in t.columns) + " \\\\"],
                 rows)


def t_pairwise(d):
    rows = []
    for noise, nl in ((0.0, "clean"), (0.1, "noisy, $\\sigma=0.1$")):
        for ref in ("LCKNN-F", "LCKNN-A"):
            rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{ref}, {nl}}}}} \\\\")
            for _, x in compare(d, "P3", noise, ref).iterrows():
                rows.append(
                    f"\\quad {x.Base} & {fd(x['diff'])} & {fd(x.delta, 3)} & "
                    f"{fp(x.p_holm)} & {x.dW}/{x.dT}/{x.dL} & "
                    f"{fd(x.ddelta, 3)} & {fp(x.dp_holm)} \\\\")
        if noise == 0.0:
            rows.append("\\midrule")
    return table(
        "Paired comparisons under P3. $\\Delta$ is the mean accuracy difference "
        "over the 800 outer folds (reference method minus baseline). $\\delta$ "
        "is Cliff's delta on the paired differences, over folds or over the 16 "
        "dataset means. W/T/L counts the datasets on which the reference method "
        "wins, ties (difference below $10^{-4}$) or loses. $p$ values are from "
        "the Wilcoxon signed-rank test with Holm correction over the six "
        "baselines", "tab:pairwise", "lrrrrrr",
        [" & \\multicolumn{3}{c}{Fold level ($n=800$)} & "
         "\\multicolumn{3}{c}{Dataset level ($n=16$)} \\\\\\cmidrule{2-4}\\cmidrule{5-7}",
         "Baseline & $\\Delta$ & $\\delta$ & $p_{\\text{Holm}}$ & W/T/L & "
         "$\\delta$ & $p_{\\text{Holm}}$ \\\\"], rows)


ABL_ORDER = ["none (majority)", "C only", "O only", "d only", "C + O",
             "C + d", "O + d", "C + O + d (full)"]
ABL_NAME = {"none (majority)": "None (plain vote)", "C only": "$C$",
            "O only": "$O$", "d only": "$d$", "C + O": "$C+O$",
            "C + d": "$C+d$", "O + d": "$O+d$",
            "C + O + d (full)": "$C+O+d$ (full rule)"}


def t_ablation(d):
    ab = d["sheet"]("Component_Ablation")
    p = ab.pivot_table(index="Components", columns=["Variant", "Noise"],
                       values="mean")
    cols = [c for c in (("LCKNN-F", 0.0), ("LCKNN-F", 0.1),
                        ("LCKNN-A", 0.0), ("LCKNN-A", 0.1)) if c in p.columns]
    rows = []
    for o in [o for o in ABL_ORDER if o in p.index]:
        cells = []
        for c in cols:
            v, mx = p.loc[o, c], p[c].max()
            cells.append(f"\\textbf{{{v:.4f}}}" if abs(v - mx) < 5e-6 else f"{v:.4f}")
        rows.append(ABL_NAME[o] + " & " + " & ".join(cells) + " \\\\")
    return table(
        "Component ablation. Each row switches on the listed factors of "
        "Equation~\\eqref{eq:weight} and sets the others to one. For each fold, "
        "$k$ is chosen once with all factors on and then held fixed. Values are "
        "mean accuracy over 16 datasets and 30 outer folds (three repetitions); "
        "noise is added after standardisation. The best value in each column "
        "is in bold", "tab:ablation", "lrrrr",
        [" & \\multicolumn{2}{c}{LCKNN-F} & \\multicolumn{2}{c}{LCKNN-A} "
         "\\\\\\cmidrule{2-3}\\cmidrule{4-5}",
         "Factors used & Clean & Noisy & Clean & Noisy \\\\"], rows, "\\normalsize")


def label_tests(d):
    lr = d["sheet"]("LabelNoise_Raw")
    out = {}
    for rate in sorted(r for r in lr.FlipRate.round(2).unique() if r > 0):
        t = (lr[lr.FlipRate.round(2) == rate]
             .groupby(["Dataset", "Model"]).Accuracy.mean().unstack())
        rows = []
        for b in [m for m in BASE if m in t.columns]:
            e = t["LCKNN-F"] - t[b]
            rows.append(dict(Base=b, W=int((e > TIE).sum()),
                             T=int((e.abs() <= TIE).sum()),
                             L=int((e < -TIE).sum()), diff=e.mean(),
                             p=wilcoxon(t["LCKNN-F"], t[b])[1]))
        r = pd.DataFrame(rows)
        r["p_holm"] = holm(r.p)
        out[rate] = r.set_index("Base")
    return out


def _rho(c):
    return "0" if c == 0 else f"{c:.2f}"


def t_labelnoise(d):
    lr = d["sheet"]("LabelNoise_Raw")
    t = lr.groupby(["Model", "FlipRate"]).Accuracy.mean().unstack()
    t = t.loc[[m for m in ORDER if m in t.index]]
    rates = sorted(t.columns)
    rows = [mo + " & " + " & ".join(f"{t.loc[mo, c]:.4f}" for c in rates) +
            f" & {t.loc[mo, rates[0]] - t.loc[mo, rates[-1]]:.4f} \\\\"
            for mo in t.index]
    head = "Method & " + " & ".join(f"$\\rho={_rho(c)}$" for c in rates) + " & Fall \\\\"
    return table(
        "Mean accuracy under label corruption. A share $\\rho$ of training "
        "labels is changed at random; test labels are not. All methods use the "
        "P2 settings, so Distance-KNN and Kernel-KNN keep their default decay "
        "and LMNN and NCA their default settings. Each value is a mean over 16 "
        "datasets and 30 outer folds (three repetitions). The last column is "
        f"the fall in accuracy from $\\rho={_rho(rates[0])}$ to "
        f"$\\rho={_rho(rates[-1])}$",
        "tab:labelnoise", "l" + "r" * (len(rates) + 1), [head], rows, "\\normalsize")


def t_labelnoise_tests(d):
    LT = label_tests(d)
    rates = sorted(LT)
    rows = []
    for b in LT[rates[0]].index:
        rows.append(b + " & " + " & ".join(
            f"{LT[r].loc[b, 'W']}/{LT[r].loc[b, 'T']}/{LT[r].loc[b, 'L']} & "
            f"{fd(LT[r].loc[b, 'diff'])} & {fp(LT[r].loc[b, 'p_holm'])}"
            for r in rates) + " \\\\")
    head1 = " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$\\rho={_rho(r)}$}}"
                               for r in rates) + " \\\\" + "".join(
        f"\\cmidrule{{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(rates)))
    head2 = "Baseline & " + " & ".join(
        "W/T/L & $\\Delta$ & $p_{\\text{Holm}}$" for _ in rates) + " \\\\"
    return table(
        "LCKNN-F against each baseline under label corruption, at the dataset "
        "level ($n=16$). W/T/L and $\\Delta$ as in Table~\\ref{tab:pairwise}; "
        "$p$ values are from the Wilcoxon signed-rank test with Holm correction "
        "over the six baselines at each $\\rho$", "tab:labelnoise_tests",
        "l" + "r" * (3 * len(rates)), [head1, head2], rows,
        "\\footnotesize\n\\setlength{\\tabcolsep}{3pt}")


def t_cases(d):
    ps, nb = d["rec_ps"], d["rec_nb"]
    heads = {("flip20", "Digits"): "(a) Digits, 20\\% of training labels corrupted",
             ("clean", "Glass Identification"): "(b) Glass Identification, clean labels",
             ("clean", "Lung Cancer"): "(c) Lung Cancer, clean labels"}
    rows = []
    for i, (cond, ds, fold, sample) in enumerate(CASES):
        r = ps[(ps.Condition == cond) & (ps.Dataset == ds) & (ps.Fold == fold)
               & (ps.Sample == sample)]
        t = nb[(nb.Condition == cond) & (nb.Dataset == ds) & (nb.Fold == fold)
               & (nb.Sample == sample) & (nb.Variant == "LCKNN-F")].sort_values("Rank")
        if r.empty or t.empty:
            return None
        rows.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{heads[(cond, ds)]}; "
                    f"true class {int(r.iloc[0].y_true)}}}}} \\\\")
        for _, x in t.iterrows():
            lab = f"{int(x.Label)}" + ("$^{\\dagger}$" if bool(x.Flipped) else "")
            rows.append(f"{int(x.Rank)} & {lab} & {x.Distance:.3f} & "
                        f"{x.Credibility:.3f} & {x.Overlap:.3f} & "
                        f"{x.Weight_raw:.3f} & {x.Weight:.3f} & {x.Share:.3f} \\\\")
        if i < len(CASES) - 1:
            rows.append("\\midrule")
    return table(
        "Three predictions with every neighbour's contribution under LCKNN-F "
        "(seed 42, P2). $d$ is the distance to the query, $C$ the credibility "
        "and $O$ the overlap of the neighbour; $\\tilde w$ is the raw weight of "
        "Equation~\\eqref{eq:weight}, $w$ the weight after the cap of "
        "Equation~\\eqref{eq:cap}, and Share the neighbour's fraction of the "
        "total vote. In case (a) a dagger marks a training label that was "
        "corrupted", "tab:cases", "rlrrrrrr",
        ["Rank & Label & $d$ & $C$ & $O$ & $\\tilde w$ & $w$ & Share \\\\"], rows)


def t_statlog(d):
    st = d["sheet"]("Statlog_Diagnostics")
    if st is None:
        return None
    st = st.set_index("Model")
    rows = [f"{m} & {st.loc[m, 'Mean_Accuracy']:.4f} & {int(st.loc[m, 'Failed'])} \\\\"
            for m in ORDER if m in st.index]
    return table(
        "Results on the excluded dataset, \\textsc{Statlog (Vehicle "
        "Silhouettes)}, on clean data under P1 and P2 (five repetitions of "
        "ten-fold cross-validation, so 100 fold runs per method): mean "
        "accuracy over the fold runs that completed, and the number of fold "
        "runs on which the method failed to fit", "tab:statlog", "lrr",
        ["Method & Mean accuracy & Failed fold runs \\\\"], rows, "\\normalsize")


# ---- supplementary --------------------------------------------------------

def s_means(d, met, nm, label):
    a = d["all"]
    m = a.groupby(["Noise", "Protocol", "Model"])[met].mean()
    rows = [mo + " & " + " & ".join(f"{m.get((n, p, mo), np.nan):.4f}"
                                    for n in (0.0, 0.1) for p in ("P1", "P2", "P3"))
            + " \\\\" for mo in d["models"]]
    return table(f"Mean {nm} over the sixteen datasets under the three protocols "
                 f"(800 outer folds per value).", label, "lrrrrrr",
                 [" & \\multicolumn{3}{c}{Clean} & \\multicolumn{3}{c}{Noisy, "
                  "$\\sigma=0.1$} \\\\\\cmidrule{2-4}\\cmidrule{5-7}",
                  "Method & P1 & P2 & P3 & P1 & P2 & P3 \\\\"], rows, "\\small",
                 "\\bottomrule")


def s_tests(d):
    rows = []
    for met, nm in (("Accuracy", "Accuracy"), ("MacroF1", "Macro-$F_1$"),
                    ("BalancedAcc", "Balanced accuracy")):
        for n, nl in ((0.0, "clean"), (0.1, "noisy")):
            r = compare(d, "P3", n, "LCKNN-F", met)
            rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{nm}, {nl}}}}} \\\\")
            rows.append("\\quad W/T/L & " + " & ".join(
                f"{x.dW}/{x.dT}/{x.dL}" for _, x in r.iterrows()) + " \\\\")
            rows.append("\\quad $\\Delta$ & " + " & ".join(
                fd(x.ddiff) for _, x in r.iterrows()) + " \\\\")
            rows.append("\\quad $p_{\\text{Holm}}$ & " + " & ".join(
                fp(x.dp_holm) for _, x in r.iterrows()) + " \\\\")
    bases = [b for b in BASE if b in d["models"]]
    return table("LCKNN-F against each baseline under P3 at the dataset level "
                 "($n=16$), for accuracy and the two class-balanced measures. "
                 "Holm correction over the six baselines within each block.",
                 "tab:s_tests", "l" + "r" * len(bases),
                 ["Statistic & " + " & ".join(bases) + " \\\\"], rows,
                 "\\footnotesize", "\\bottomrule")


def s_f1_ds(d, noise, label, nl):
    t = dstab(d, "P3", noise, "MacroF1")
    rows = [f"{ds} & " + " & ".join(bold_row(r.values, r.max())) + " \\\\"
            for ds, r in t.iterrows()]
    return table(f"Macro-averaged $F_1$ per dataset under P3, {nl}. Best value in "
                 f"each row in bold. Abbreviations as in Table~5 of the main text.",
                 label, "l" + "r" * len(t.columns),
                 ["Dataset & " + " & ".join(AB[m] for m in t.columns) + " \\\\"],
                 rows, "\\footnotesize", "\\bottomrule")


def s_label_ds(d):
    lr = d["sheet"]("LabelNoise_Raw")
    top = lr.FlipRate.max()
    t = (lr[lr.FlipRate == top].groupby(["Dataset", "Model"]).Accuracy.mean()
         .unstack())
    t = t[[m for m in ORDER if m in t.columns]]
    rows = [f"{ds} & " + " & ".join(bold_row(r.values, r.max())) + " \\\\"
            for ds, r in t.iterrows()]
    return table(f"Accuracy per dataset with {top:.0%} of training labels "
                 f"corrupted (P2 settings, 30 outer folds per value). Best value "
                 f"in each row in bold.".replace("%", "\\%"), "tab:s_label",
                 "l" + "r" * len(t.columns),
                 ["Dataset & " + " & ".join(AB[m] for m in t.columns) + " \\\\"],
                 rows, "\\footnotesize", "\\bottomrule")


def s_seeds(d):
    a = d["all"]
    rows = []
    for n, nl in ((0.0, "Clean"), (0.1, "Noisy")):
        ps = (a[(a.Protocol == "P3") & (a.Noise == n)]
              .groupby(["Model", "Seed"]).Accuracy.mean().unstack())
        ps = ps.loc[[m for m in ORDER if m in ps.index]]
        seeds = [s for s in SEEDS if s in ps.columns]
        ps = ps[seeds]
        rows.append(f"\\multicolumn{{{len(seeds) + 3}}}{{l}}{{\\textit{{{nl}}}}} \\\\")
        for mo in ps.index:
            v = ps.loc[mo]
            sd = v.std(ddof=1) if len(v) > 1 else float("nan")
            rows.append(mo + " & " + " & ".join(f"{x:.4f}" for x in v) +
                        f" & {sd:.4f} & {v.max() - v.min():.4f} \\\\")
    return table("Mean accuracy over the sixteen datasets for each of the "
                 "resampling seeds under P3, with the standard deviation and "
                 "range across seeds.", "tab:s_seeds",
                 "l" + "r" * (len(seeds) + 2),
                 ["Method & " + " & ".join(str(s) for s in seeds) +
                  " & SD & Range \\\\"], rows, "\\footnotesize", "\\bottomrule")


def s_k(d):
    k = d["sheet"]("Selected_k")
    k = k[(k.Protocol == "matched-k") & (k.Noise == 0)]
    t = k.groupby(["Dataset", "Model"]).Selected_k.median().unstack()
    t = t[[m for m in ORDER if m in t.columns]]
    rows = [ds + " & " + " & ".join(f"{v:g}" for v in r) + " \\\\"
            for ds, r in t.iterrows()]
    return table("Median neighbourhood size chosen by three-fold inner "
                 "cross-validation under P2 on clean data, over the 50 outer "
                 "folds of each dataset.", "tab:s_k", "l" + "r" * len(t.columns),
                 ["Dataset & " + " & ".join(AB[c] for c in t.columns) + " \\\\"],
                 rows, "\\footnotesize", "\\bottomrule")


def s_cap(d):
    wd = (d["sheet"]("WeightCap_ByDataset")
          .pivot_table(index="Dataset", columns=["Variant", "Setting"],
                       values="Accuracy"))
    rows = []
    for ds, r in wd.iterrows():
        cells = []
        for v in ("LCKNN-F", "LCKNN-A"):
            u, c = r[(v, "uncapped")], r[(v, "capped")]
            cells += [f"{u:.4f}", f"{c:.4f}", fd(c - u)]
        rows.append(ds + " & " + " & ".join(cells) + " \\\\")
    return table("Accuracy per dataset with and without the weight cap "
                 "($\\kappa=3$), clean data, two repetitions (20 outer folds per "
                 "value).", "tab:s_cap", "lrrrrrr",
                 [" & \\multicolumn{3}{c}{LCKNN-F} & \\multicolumn{3}{c}{LCKNN-A} "
                  "\\\\\\cmidrule{2-4}\\cmidrule{5-7}",
                  "Dataset & Uncapped & Capped & Change & Uncapped & Capped & "
                  "Change \\\\"], rows, "\\footnotesize", "\\bottomrule")


# =============================================================================
#  THE CREDIBILITY SIGNAL  (Section 6.1)
# =============================================================================

def auc(flag, score):
    """AUC of 'score' for flagging the positives in 'flag' (Mann-Whitney)."""
    flag = np.asarray(flag, bool)
    score = np.asarray(score, float)
    pos, neg = score[flag], score[~flag]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().values
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def signal_analysis(d):
    nb = d["rec_nb"]
    conds = [c for c in nb.Condition.unique() if c != "clean"]
    if not conds:
        return None
    cond = conds[0]
    f = nb[(nb.Condition == cond) & (nb.Variant == "LCKNN-F")]
    u = f.drop_duplicates(["Dataset", "Fold", "Neighbour"])
    per_ds = u.groupby("Dataset").apply(lambda g: pd.Series(dict(
        n=len(g), fl=g.Flipped.mean(),
        C=auc(g.Flipped, -g.Credibility), O=auc(g.Flipped, -g.Overlap),
        cf=g[g.Flipped].Credibility.mean(), cc=g[~g.Flipped].Credibility.mean())))
    g = f.copy()
    g["inv"] = 1.0 / (g.Distance + LX.EPS)
    g["fw"] = g.Weight.where(g.Flipped, 0.0)
    g["fi"] = g.inv.where(g.Flipped, 0.0)
    agg = g.groupby(["Dataset", "Fold", "Sample"]).agg(
        k=("Rank", "size"), nflip=("Flipped", "sum"),
        fw=("fw", "sum"), w=("Weight", "sum"), fi=("fi", "sum"), i=("inv", "sum"))
    agg = agg[agg.nflip > 0]
    sh = pd.DataFrame(dict(uni=agg.nflip / agg.k, F=agg.fw / agg.w,
                           inv=agg.fi / agg.i))
    shd = sh.groupby(level="Dataset").agg(npred=("uni", "size"), uni=("uni", "mean"),
                                          inv=("inv", "mean"), F=("F", "mean"))
    return dict(cond=cond, u=u, per_ds=per_ds, shares=sh, shd=shd,
                auc_C=auc(u.Flipped, -u.Credibility),
                auc_O=auc(u.Flipped, -u.Overlap))


def flip_counts(d):
    ps = d["rec_ps"]
    out = {}
    for cond in ps.Condition.unique():
        c = ps[ps.Condition == cond]
        for tag, mj, pr in (("F", "F_majority_same_nbhd", "LCKNN-F_pred"),
                            ("A", "A_majority_same_nbhd", "LCKNN-A_pred")):
            ch = c[c[mj] != c[pr]]
            out[f"{cond}_{tag}"] = dict(
                n_predictions=int(len(c)), changed=int(len(ch)),
                share=float(len(ch) / len(c)),
                fixed=int((ch[pr] == ch.y_true).sum()),
                broken=int((ch[mj] == ch.y_true).sum()))
    return out


def s_signal(d, S):
    T = S["per_ds"].join(S["shd"])
    rows = [f"{ds} & {int(r.n)} & {100 * r.fl:.1f} & {r.cf:.2f} & {r.cc:.2f} & "
            f"{r.C:.3f} & {r.O:.3f} & {int(r.npred)} & {100 * r.uni:.1f} & "
            f"{100 * r.inv:.1f} & {100 * r.F:.1f} \\\\" for ds, r in T.iterrows()]
    return table(
        "Signal quality per dataset under 20\\% label corruption (seed 42, P2). "
        "Pairs: training-point--fold pairs seen as neighbours; Corr.: share with "
        "a corrupted label; $\\bar C$: mean credibility of corrupted and correct "
        "points; AUC of low credibility ($C$) and low overlap ($O$) for flagging "
        "corrupted points; Preds: predictions with at least one corrupted "
        "neighbour; last three columns: vote share (\\%) of corrupted neighbours "
        "under the plain vote, inverse-distance weights and capped LCKNN-F "
        "weights.", "tab:s_signal", "lrrrrrrrrrr",
        [" & & & \\multicolumn{2}{c}{$\\bar C$} & \\multicolumn{2}{c}{AUC} & & "
         "\\multicolumn{3}{c}{Vote share (\\%)} \\\\\\cmidrule{4-5}\\cmidrule{6-7}"
         "\\cmidrule{9-11}",
         "Dataset & Pairs & Corr. (\\%) & corr. & correct & $C$ & $O$ & Preds & "
         "plain & $1/d$ & LC-F \\\\"], rows, "\\scriptsize", "\\bottomrule")


# =============================================================================
#  FIGURES
# =============================================================================

def _rename(old, new):
    for ext in ("pdf", "png"):
        a = os.path.join(LX.FIGDIR, f"{old}.{ext}")
        b = os.path.join(LX.FIGDIR, f"{new}.{ext}")
        if os.path.exists(a):
            os.replace(a, b)


def fig_protocols(d):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    a = d["all"]
    for ax, noise, title in ((axes[0], 0.0, "Clean"),
                             (axes[1], 0.1, r"Noisy, $\sigma=0.1$")):
        g = (a[a.Noise == noise].groupby(["Protocol", "Model"]).Accuracy.mean()
             .unstack("Protocol").reindex(d["models"]))
        x, w = np.arange(len(g)), 0.27
        for off, pr, lab, c in ((-w, "P1", "P1: baselines at defaults", LX.C_BLUE),
                                (0, "P2", "P2: matched $k$", LX.C_RED),
                                (w, "P3", r"P3: matched $k$ and $\gamma$", LX.C_GREEN)):
            if pr in g.columns:
                ax.bar(x + off, g[pr], w, label=lab, color=c, edgecolor="k", lw=.4)
        ax.set_xticks(x)
        ax.set_xticklabels(g.index, rotation=42, ha="right", fontsize=8.5)
        ax.set_ylabel("Mean accuracy")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(float(np.nanmin(g.values)) - 0.006,
                    float(np.nanmax(g.values)) + 0.004)
        ax.grid(True, axis="y", alpha=.3, ls=":")
        ax.legend(fontsize=8.5, loc="upper left")
    plt.tight_layout()
    LX.savefig("Fig2_Protocol_Comparison")


def fig_signal(S):
    pdd, shd = S["per_ds"], S["shd"]
    order = pdd.sort_values("C").index.tolist()
    y = np.arange(len(order))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 4.3), sharey=True,
                                 gridspec_kw=dict(wspace=0.08))
    blue, orange, grey = "#1f5a96", "#c25a1c", "#8c8c8c"
    a1.axvline(0.5, color=grey, lw=0.8, ls=":")
    a1.scatter(pdd.loc[order, "O"], y, marker="o", facecolors="white",
               edgecolors=grey, s=28, label="Structural overlap", zorder=3)
    a1.scatter(pdd.loc[order, "C"], y, marker="o", color=blue, s=30,
               label="Local credibility", zorder=4)
    a1.set_yticks(y)
    a1.set_yticklabels(order, fontsize=8)
    a1.set_xlim(0.4, 1.03)
    a1.set_xlabel("AUC for corrupted neighbours (0.5 = chance)", fontsize=9)
    a1.set_title("Which signal flags corrupted labels", loc="left", fontsize=9)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
              frameon=False, fontsize=8)
    s = shd.loc[order]
    for i, (u0, f0) in enumerate(zip(s.uni, s.F)):
        a2.plot([f0, u0], [i, i], color="#bdbdbd", lw=1.2, zorder=1)
    a2.scatter(s.uni, y, color=grey, s=26, label="Plain vote", zorder=3)
    a2.scatter(s.F, y, color=orange, s=30, label="LCKNN-F weights", zorder=4)
    a2.set_xlabel("Vote share of corrupted neighbours", fontsize=9)
    a2.set_title("How much of their vote is removed", loc="left", fontsize=9)
    a2.set_xlim(0.13, 0.32)
    a2.xaxis.set_major_locator(mticker.FixedLocator([0.15, 0.20, 0.25, 0.30]))
    a2.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
              frameon=False, fontsize=8)
    for a in (a1, a2):
        a.margins(y=0.03)
        a.tick_params(labelsize=8)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    a1.text(-0.42, 1.02, "a", transform=a1.transAxes, fontweight="bold")
    a2.text(-0.05, 1.02, "b", transform=a2.transAxes, fontweight="bold")
    LX.savefig("Fig8_Credibility_Signal")


def make_figures(d, S, skipped):
    def safe(name, fn, *a):
        try:
            fn(*a)
        except Exception as e:
            skipped.append(f"{name}: {type(e).__name__}: {e}")
            plt.close("all")

    a = d["all"]
    p3 = a[a.Protocol == "P3"]
    safe("Fig2", fig_protocols, d)

    def fig3():
        perf = p3.copy()
        ct = {n: LX.comparison_table(perf, n) for n in (0.0, 0.1)}
        LX.fig_forest(ct[0.0], ct[0.1])
        _rename("EffectSizes_Forest_P2", "Fig3_EffectSizes_Forest")
    safe("Fig3", fig3)
    safe("Fig4", lambda: LX.fig_cd(LX.friedman_block(p3, 0.0),
                                   LX.friedman_block(p3, 0.1), "Fig4_CD_P3"))

    def fig5():
        rt = d["sheet"]("Runtime_Raw")
        LX.fig_runtime(rt, "matched-k")
        _rename("Runtime_P2", "Fig5_Runtime")
    safe("Fig5", fig5)

    def fig6():
        LX.fig_sensitivity(d["sheet"]("Sensitivity_k_Raw"))
        _rename("Sensitivity_k", "Fig6_Sensitivity_k")
    safe("Fig6", fig6)

    def fig7():
        LX.fig_noise_sweep(d["sheet"]("Noise_Sweep_Raw"))
        _rename("Noise_Sweep", "Fig7_Noise_Sweep")
    safe("Fig7", fig7)
    if S is not None:
        safe("Fig8", fig_signal, S)
    else:
        skipped.append("Fig8: no prediction-level records with label corruption")

    def fig9():
        LX.fig_ablation(d["sheet"]("Component_Ablation_Raw"))
        _rename("Component_Ablation", "Fig9_Ablation")
    safe("Fig9", fig9)

    def fig10():
        LX.fig_label_noise(d["sheet"]("LabelNoise_Raw"))
        _rename("Label_Noise", "Fig10_Label_Noise")
    safe("Fig10", fig10)

    def fig11():
        cc = d["sheet"]("Component_Contribution")
        LX.fig_components(cc)
        _rename("Exponents_LCKNN_A", "Fig11_Exponents")
    safe("Fig11", fig11)

    def fig12():
        LX.fig_clipping(d["sheet"]("WeightCap_Raw"))
        _rename("Weight_Cap", "Fig12_Weight_Cap")
    safe("Fig12", fig12)

    def figs1():
        LX.fig_scalability(d["sheet"]("Scalability"))
        _rename("Scalability", "FigS1_Scalability")
    safe("FigS1", figs1)


# =============================================================================
#  KEY NUMBERS
# =============================================================================

def key_numbers(d, S):
    a = d["all"]
    K = {}
    m = a.groupby(["Noise", "Protocol", "Model"]).Accuracy.mean()
    K["mean_accuracy"] = {f"{p}|{'clean' if n == 0 else 'noisy'}|{mo}": round(v, 4)
                          for (n, p, mo), v in m.items()}
    K["friedman_p"] = {}
    for p in ("P1", "P2", "P3"):
        for n in (0.0, 0.1):
            fr = LX.friedman_block(a[a.Protocol == p], n)
            if fr:
                K["friedman_p"][f"{p}|{'clean' if n == 0 else 'noisy'}"] = round(fr["p"], 3)
                if p == "P3":
                    K.setdefault("mean_rank_P3", {})[
                        "clean" if n == 0 else "noisy"] = {
                        k: round(v, 2) for k, v in fr["ranks"].items()}
                K["critical_difference"] = round(fr["cd"], 3)
    K["pairwise"] = {}
    for p in ("P1", "P2", "P3"):
        for n in (0.0, 0.1):
            for ref in ("LCKNN-F", "LCKNN-A"):
                r = compare(d, p, n, ref)
                for _, x in r.iterrows():
                    K["pairwise"][f"{p}|{'clean' if n == 0 else 'noisy'}|{ref}|{x.Base}"] = dict(
                        fold_diff=round(x["diff"], 4), fold_delta=round(x.delta, 3),
                        fold_p_holm=round(x.p_holm, 4),
                        ds_WTL=f"{x.dW}/{x.dT}/{x.dL}", ds_delta=round(x.ddelta, 3),
                        ds_p_holm=round(x.dp_holm, 4))
    if S is not None:
        K["signal"] = dict(
            condition=S["cond"], pairs=int(len(S["u"])),
            corrupted_share=round(float(S["u"].Flipped.mean()), 3),
            auc_credibility=round(S["auc_C"], 3), auc_overlap=round(S["auc_O"], 3),
            auc_credibility_by_dataset={k: round(v, 3) for k, v in S["per_ds"].C.items()},
            auc_overlap_range=[round(S["per_ds"].O.min(), 3), round(S["per_ds"].O.max(), 3)],
            mean_credibility_corrupted=round(float(S["u"][S["u"].Flipped].Credibility.mean()), 3),
            mean_credibility_correct=round(float(S["u"][~S["u"].Flipped].Credibility.mean()), 3),
            predictions_with_corrupted_neighbour=int(len(S["shares"])),
            vote_share_plain=round(float(S["shares"].uni.mean()), 4),
            vote_share_inverse_distance=round(float(S["shares"].inv.mean()), 4),
            vote_share_LCKNN_F=round(float(S["shares"].F.mean()), 4))
    if d["rec_ps"] is not None:
        K["decision_changes"] = flip_counts(d)
    try:
        LT = label_tests(d)
        K["label_noise_tests"] = {f"{r:g}|{b}": dict(
            WTL=f"{int(x['W'])}/{int(x['T'])}/{int(x['L'])}", diff=round(x["diff"], 4),
            p_holm=round(x.p_holm, 4)) for r, t in LT.items()
            for b, x in t.iterrows()}
        lr = d["sheet"]("LabelNoise_Raw")
        lm = lr.groupby(["Model", "FlipRate"]).Accuracy.mean()
        K["label_noise_mean"] = {f"{mo}|{r:g}": round(v, 4) for (mo, r), v in lm.items()}
    except Exception:
        pass
    rt = d["sheet"]("Runtime")
    if rt is not None:
        r = rt[(rt.Protocol == "matched-k") & (rt.Noise == 0)].set_index("Model").Total
        K["runtime_P2_clean_s"] = {k: round(v, 4) for k, v in r.items()}
        if "LMNN" in r and "LCKNN-F" in r:
            K["runtime_ratio_LMNN_over_LCKNN_F"] = round(r["LMNN"] / r["LCKNN-F"], 1)
    ab = d["sheet"]("Component_Ablation")
    if ab is not None:
        K["ablation"] = {f"{v}|{c}|{n:g}": round(x, 5) for (v, c, n), x in
                         ab.set_index(["Variant", "Components", "Noise"])["mean"].items()}
    wc = d["sheet"]("WeightCap")
    if wc is not None:
        K["weight_cap"] = {f"{v}|{s}": round(x, 5) for (v, s), x in
                           wc.set_index(["Variant", "Setting"])["mean"].items()}
    nb = d["rec_nb"]
    if nb is not None:
        for cond in nb.Condition.unique():
            z = nb[(nb.Condition == cond) & (nb.Variant == "LCKNN-F")]
            b = (z.Weight < z.Weight_raw - 1e-12).groupby(
                [z.Dataset, z.Fold, z.Sample]).any()
            n_all = int((d["rec_ps"].Condition == cond).sum())
            K.setdefault("cap_binds_LCKNN_F", {})[cond] = dict(
                recorded=int(len(b)), all_predictions=n_all,
                share_of_recorded=round(float(b.mean()), 3))
    st = d["sheet"]("Statlog_Diagnostics")
    if st is not None:
        K["statlog_clean"] = st.set_index("Model")[["Mean_Accuracy", "Failed",
                                                    "N_Folds"]].to_dict("index")
    gt = d["sheet"]("GammaTuning_Raw")
    if gt is not None:
        K["gamma_selected_median"] = {f"{mo}|{n:g}": float(v) for (mo, n), v in
                                      gt.groupby(["Model", "Noise"]).Sel_gamma.median().items()}
    return K


# =============================================================================
#  MAIN
# =============================================================================

def build(folder, out=None, quiet=False):
    d = load_run(folder)
    if d["all"] is None:
        sys.exit("the workbook has no fold-level records")
    out = out or os.path.join(folder, "paper")
    tdir, fdir = os.path.join(out, "tables"), os.path.join(out, "figures")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)
    LX.FIGDIR = fdir
    if quiet:
        LX.log = lambda *a, **k: None
    skipped = []

    S = None
    if d["rec_nb"] is not None:
        try:
            S = signal_analysis(d)
        except Exception as e:
            skipped.append(f"signal analysis: {type(e).__name__}: {e}")

    writers = [
        ("Table04_protocols", lambda: t_protocols(d)),
        ("Table05_accuracy_clean", lambda: t_accuracy(
            d, 0.0, "tab:acc_clean",
            "Accuracy on clean data under P3, the protocol in which every method "
            "is tuned on the same inner folds. Each value is the mean over 50 "
            "outer folds (five repetitions of ten-fold cross-validation). The "
            "best value in each row is in bold. Column abbreviations: VW, VW-KNN; "
            "Dist., Distance-KNN; Kern., Kernel-KNN; LC-F, LCKNN-F; LC-A, LCKNN-A. "
            "Ranks are computed within each dataset, 1 being best")),
        ("Table06_accuracy_noisy", lambda: t_accuracy(
            d, 0.1, "tab:acc_noisy",
            "Accuracy under feature noise ($\\sigma=0.1$, added after "
            "standardisation) under P3. Layout and abbreviations as in "
            "Table~\\ref{tab:acc_clean}")),
        ("Table07_pairwise", lambda: t_pairwise(d)),
        ("Table08_ablation", lambda: t_ablation(d)),
        ("Table09_labelnoise", lambda: t_labelnoise(d)),
        ("Table10_labelnoise_tests", lambda: t_labelnoise_tests(d)),
        ("Table11_cases", lambda: t_cases(d)),
        ("Table12_statlog", lambda: t_statlog(d)),
        ("TableS1_macroF1_means", lambda: s_means(d, "MacroF1", "macro-averaged $F_1$",
                                                  "tab:s_means_MacroF1")),
        ("TableS2_balanced_means", lambda: s_means(d, "BalancedAcc", "balanced accuracy",
                                                   "tab:s_means_BalancedAcc")),
        ("TableS3_tests_all_measures", lambda: s_tests(d)),
        ("TableS4_macroF1_clean", lambda: s_f1_ds(d, 0.0, "tab:s_f1_0", "clean data")),
        ("TableS5_macroF1_noisy", lambda: s_f1_ds(d, 0.1, "tab:s_f1_1",
                                                  "feature noise ($\\sigma=0.1$)")),
        ("TableS6_labelnoise_by_dataset", lambda: s_label_ds(d)),
        ("TableS7_signal_by_dataset", lambda: s_signal(d, S) if S else None),
        ("TableS8_seed_stability", lambda: s_seeds(d)),
        ("TableS9_selected_k", lambda: s_k(d)),
        ("TableS10_weight_cap", lambda: s_cap(d)),
    ]
    written = []
    for name, fn in writers:
        try:
            txt = fn()
            if txt is None:
                skipped.append(f"{name}: data not present in this run")
                continue
            with open(os.path.join(tdir, name + ".tex"), "w") as f:
                f.write(txt)
            written.append(name)
        except Exception as e:
            skipped.append(f"{name}: {type(e).__name__}: {e}")

    make_figures(d, S, skipped)
    K = key_numbers(d, S)
    with open(os.path.join(out, "key_numbers.json"), "w") as f:
        json.dump(K, f, indent=1, default=float)

    if not quiet:
        print(f"run folder : {folder}")
        print(f"output     : {out}")
        print(f"tables     : {len(written)} written")
        figs = sorted(f for f in os.listdir(fdir) if f.endswith(".pdf"))
        print(f"figures    : {len(figs)} written ({', '.join(f[:-4] for f in figs)})")
        if skipped:
            print("skipped    :")
            for s in skipped:
                print("   -", s)
        else:
            print("skipped    : nothing")
    return d, S, K, skipped


if __name__ == "__main__":
    build(find_run(sys.argv[1] if len(sys.argv) > 1 else None))
