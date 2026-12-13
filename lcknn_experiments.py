#!/usr/bin/env python3
# =============================================================================
#  LCKNN — experiment pipeline
#
#  Runs every experiment reported in the paper, and the additional analyses,
#  in one pass:
#
#     core            three tuning protocols (P1 defaults, P2 matched k,
#                     P3 matched k and gamma), five resampling seeds, clean
#                     data and additive feature noise
#     label noise     0, 5, 10 and 20 per cent of training labels corrupted
#     weight cap      capped against uncapped weights, per dataset
#     noise sweep     feature noise over six values of sigma
#     ablation        all eight on/off combinations of credibility, overlap
#                     and distance
#     scalability     wall-clock time against training-set size
#     sensitivity     accuracy at each fixed neighbourhood size
#     records         every test prediction of one partition, with each
#                     neighbour's distance, credibility, overlap and weight
#
#  RUN
#     python lcknn_experiments.py --smoke    # a few minutes, checks the plumbing
#     python lcknn_experiments.py --full     # the full run
#
#  OUTPUT
#     LCKNN_results_<timestamp>/   workbook, prediction records, figures,
#                                  LaTeX tables and a run manifest
#     LCKNN_results_<timestamp>.zip
#  make_paper_results.py turns that folder into the tables and figures of the
#  paper.
#
#  CHECKPOINTING
#     Each stage is written to _checkpoints_<mode>/ as it completes. Running
#     again skips finished stages, so an interruption costs only the stage in
#     progress.
# =============================================================================
import os, sys, time, json, pickle, shutil, warnings, itertools, subprocess
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import (load_breast_cancer, load_digits,
                              make_moons, make_circles, make_classification)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             matthews_corrcoef, cohen_kappa_score)
from scipy.stats import wilcoxon, friedmanchisquare, norm

try:
    import certifi
except ImportError:        # handled by the TLS block below
    certifi = None

warnings.filterwarnings("ignore")

# =============================================================================
#  TLS CERTIFICATES
#
#  ucimlrepo fetches the dataset metadata with an explicit certifi bundle but
#  reads the data CSV with a bare pandas.read_csv(url), which uses the system
#  certificate store, and then reports any failure as the generic
#  "Error reading data csv file". On a macOS Python whose certificates were
#  never installed, the metadata call therefore succeeds and the CSV read
#  fails, which looks like a broken loader but is a TLS problem. The OpenML
#  fallback fails the same way, with CERTIFICATE_VERIFY_FAILED stated plainly.
#
#  Pointing SSL_CERT_FILE at certifi's bundle fixes every urllib-based
#  download in this process, including pandas.read_csv(url). It must happen
#  before the first TLS connection, so it is done here rather than in the
#  loader. Existing values are respected.
# =============================================================================
try:
    import certifi as _certifi
    _CA = _certifi.where()
    if os.path.exists(_CA):
        os.environ.setdefault("SSL_CERT_FILE", _CA)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", _CA)
except Exception:
    _CA = None

# =============================================================================
#  CONFIGURATION
# =============================================================================

MODE  = "full"
QUICK = False               # smoke run: built-in datasets only, no LMNN/NCA

SEEDS          = [42, 7, 2024, 1337, 99]
N_SPLITS       = 10
K_CANDIDATES   = [3, 5, 7, 9, 11, 15, 21]
INNER_SPLITS   = 3
EPS            = 1e-8
TIE_THRESHOLD  = 1e-4
ALPHA          = 0.05
N_BOOTSTRAP    = 2000

NOISE_MAIN     = [0.0, 0.1]                       # clean and noisy conditions
NOISE_SWEEP    = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]  # feature-noise sweep
SCALE_SIZES    = [500, 1000, 2000, 5000, 10000]

# Feature noise is added AFTER standardisation, so sigma is in units of a
# feature's standard deviation and means the same thing on every dataset.

# Label corruption: a share of TRAINING labels is moved to another class.
LABEL_FLIP     = [0.0, 0.05, 0.10, 0.20]
LABEL_SEEDS    = 3

# A query that coincides with a training point gives that point a weight of
# order 1/eps. Each weight is therefore capped at KAPPA times the median
# weight of its own neighbourhood.
WEIGHT_CAP     = True
KAPPA          = 3.0

# Statlog (Vehicle Silhouettes) is retrieved and run through the core stage
# so that its diagnostics can be reported, then excluded from every analysis.
TRY_STATLOG    = True

# Decay grid for the joint (k, gamma) search of Distance-KNN and Kernel-KNN
# (protocol P3). It contains both library defaults (1.0 and 0.5).
GAMMA_GRID     = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]

# Dataset removed in the single-dataset influence check. Exact match:
# "Heart Disease" is a different dataset and is not removed.
INFLUENTIAL_DATASET = "Disease"

# Prediction-level records: one partition, P2 settings, clean labels and
# this share of corrupted training labels.
RECORD_SEED    = 42
RECORD_FLIP    = 0.20

_CAP = KAPPA if WEIGHT_CAP else None

# Stages. Set any to False to skip.
RUN = dict(core=True, label_noise=True, ablation=True, clipping=True,
           noise_sweep=True, scalability=True, sensitivity=True,
           gamma_tuning=True, records=True)

# Methods excluded from the expensive sweeps, for compute reasons.
SWEEP_METHODS  = ["KNN", "VW-KNN", "Distance-KNN", "Kernel-KNN",
                  "LCKNN-F", "LCKNN-A"]
SCALE_LMNN_CAP = 2000        # LMNN/NCA skipped above this n

STAMP  = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT    = f"LCKNN_results_{STAMP}"
CKPT   = os.path.abspath("_checkpoints_full")
FIGDIR = os.path.join(OUT, "figures")
TEXDIR = os.path.join(OUT, "latex_tables")
RECDIR = os.path.join(OUT, "prediction_records")


def configure(mode):
    """Set the run mode and create the output folders. Called once, by the
    command-line entry point. Importing this module creates no folders."""
    global MODE, QUICK, SEEDS, N_SPLITS, K_CANDIDATES, GAMMA_GRID
    global NOISE_SWEEP, SCALE_SIZES, LABEL_FLIP, LABEL_SEEDS, N_BOOTSTRAP
    global TRY_STATLOG, CKPT
    MODE = mode
    QUICK = (mode == "smoke")
    # The checkpoint folder sits beside the script, not inside the
    # timestamped output folder, so an interrupted run resumes. It is keyed
    # by mode, so a smoke run can never feed a full one.
    CKPT = os.path.abspath(f"_checkpoints_{MODE}")
    if QUICK:
        SEEDS        = SEEDS[:1]
        N_SPLITS     = 3
        K_CANDIDATES = [3, 5, 7]
        GAMMA_GRID   = [0.5, 1.0]
        NOISE_SWEEP  = [0.0, 0.1]
        SCALE_SIZES  = [500]
        LABEL_FLIP   = [0.0, 0.20]
        LABEL_SEEDS  = 1
        N_BOOTSTRAP  = 200
        TRY_STATLOG  = False
    for d in (OUT, CKPT, FIGDIR, TEXDIR, RECDIR):
        os.makedirs(d, exist_ok=True)


MODEL_ORDER = ["KNN", "VW-KNN", "Distance-KNN", "Kernel-KNN",
               "LMNN", "NCA", "LCKNN-F", "LCKNN-A"]
BASELINES   = ["KNN", "VW-KNN", "Distance-KNN", "Kernel-KNN", "LMNN", "NCA"]
PROPOSED    = ["LCKNN-F", "LCKNN-A"]

plt.rcParams.update({"font.family": "serif", "font.size": 10,
                     "axes.linewidth": 0.8, "figure.dpi": 110,
                     "mathtext.fontset": "dejavuserif"})

def _patch_sklearn_for_metric_learn():
    """metric-learn calls check_X_y(..., force_all_finite=...). scikit-learn
    renamed that keyword to ensure_all_finite in 1.6 and REMOVED it in 1.8,
    which makes every LMNN and NCA fit fail. Translate the old keyword to the
    new one. This restores a keyword name only; no numerical behaviour is
    altered."""
    import sklearn
    import sklearn.utils as _su
    import sklearn.utils.validation as _sv

    def _wrap(orig):
        def wrapper(*a, **kw):
            if "force_all_finite" in kw:
                kw["ensure_all_finite"] = kw.pop("force_all_finite")
            return orig(*a, **kw)
        wrapper.__name__ = getattr(orig, "__name__", "patched")
        wrapper._lcknn_patched = True
        return wrapper

    patched = []
    for mod in (_su, _sv):
        for fname in ("check_X_y", "check_array"):
            fn = getattr(mod, fname, None)
            if fn is None or getattr(fn, "_lcknn_patched", False):
                continue
            try:
                import inspect
                if "ensure_all_finite" in inspect.signature(fn).parameters:
                    setattr(mod, fname, _wrap(fn))
                    patched.append(f"{mod.__name__}.{fname}")
            except (ValueError, TypeError):
                continue
    return sklearn.__version__, patched


SKLEARN_VERSION, _PATCHED = _patch_sklearn_for_metric_learn()

try:
    from metric_learn import LMNN, NCA
    HAS_ML = True
except ImportError:
    HAS_ML = False

C_BLUE, C_RED, C_GREEN, C_GREY = "#3B6FA0", "#C0603A", "#4C8B5B", "#8899AA"


def log(msg, level=0):
    print(("  " * level) + msg, flush=True)


_STATUS = {"stage": "starting", "started": time.time()}


def set_status(**kw):
    """Write a heartbeat the status script can read while the run continues."""
    _STATUS.update(kw)
    _STATUS["elapsed_min"] = round((time.time() - _STATUS["started"]) / 60, 1)
    _STATUS["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(os.path.join(OUT, "_status.json"), "w") as f:
            json.dump(_STATUS, f, indent=2)
    except Exception:
        pass


def banner(msg):
    print("\n" + "=" * 76 + f"\n{msg}\n" + "=" * 76, flush=True)
    set_status(stage=msg, detail="")


def save_ckpt(name, obj):
    with open(os.path.join(CKPT, name + ".pkl"), "wb") as f:
        pickle.dump(obj, f)


def load_ckpt(name):
    p = os.path.join(CKPT, name + ".pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    return None


# =============================================================================
#  MODELS
# =============================================================================

class LCKNN:
    """Adaptive exponents. Manuscript label: LCKNN-A."""

    def __init__(self, k=5, eps=EPS, mask=(1, 1, 1), cap=None):
        self.k, self.eps, self.mask = k, eps, mask
        self.cap = cap          # None = no cap; float = kappa

    def _build(self, X, y):
        n = len(X)
        self.k_eff_ = min(self.k, max(1, n - 1))
        kk = min(self.k_eff_ + 1, n)
        _, idx = NearestNeighbors(n_neighbors=kk).fit(X).kneighbors(X)
        self.train_nbrs_ = idx[:, 1:min(self.k_eff_ + 1, idx.shape[1])]
        self.cred_ = np.array([
            np.mean(y[self.train_nbrs_[i]] == y[i]) if len(self.train_nbrs_[i]) else 0.0
            for i in range(n)])
        self.nn_ = NearestNeighbors(
            n_neighbors=max(1, min(self.k_eff_, n))).fit(X)

    def fit(self, X, y):
        self.X_ = np.asarray(X, float)
        self.y_ = np.asarray(y)
        self._build(self.X_, self.y_)
        return self

    def _exponents(self, dist_row, ind_row, overlap):
        labels = self.y_[ind_row]
        if len(labels):
            _, cnt = np.unique(labels, return_counts=True)
            g_c = cnt.max() / len(labels)
        else:
            g_c = 1.0
        g_o = float(np.mean(overlap)) if len(overlap) else 0.0
        md = np.mean(dist_row)
        g_d = 0.0 if md < self.eps else float(np.var(dist_row) / (md ** 2))
        return g_c, g_o, g_d

    def _parts(self, dist_row, ind_row):
        s = set(ind_row)
        norm_ = max(len(ind_row), 1)
        overlap = np.array([len(s.intersection(self.train_nbrs_[i]))
                            for i in ind_row], float) / norm_
        cred = self.cred_[ind_row]
        a, b, c = self._exponents(dist_row, ind_row, overlap)
        ma, mb, mc = self.mask
        w = (((1.0 + cred) ** (a * ma)) *
             ((1.0 + overlap) ** (b * mb)) /
             ((dist_row + self.eps) ** (c * mc)))
        if self.cap is not None and len(w) > 1:
            # Bound any single neighbour's influence relative to the
            # neighbourhood itself, so a duplicate cannot dominate the vote.
            med = float(np.median(w))
            if med > 0 and np.isfinite(med):
                w = np.minimum(w, self.cap * med)
        return w, cred, overlap, a, b, c

    def predict(self, X):
        X = np.asarray(X, float)
        dists, inds = self.nn_.kneighbors(X)
        out = []
        for d_row, i_row in zip(dists, inds):
            w, *_ = self._parts(d_row, i_row)
            lab = self.y_[i_row]
            score = {l: w[lab == l].sum() for l in np.unique(lab)}
            out.append(max(score, key=score.get))
        return np.array(out)

    def explain(self, X):
        X = np.asarray(X, float)
        dists, inds = self.nn_.kneighbors(X)
        res = []
        for d_row, i_row in zip(dists, inds):
            w, cred, ov, a, b, c = self._parts(d_row, i_row)
            lab = self.y_[i_row]
            score = {l: w[lab == l].sum() for l in np.unique(lab)}
            res.append(dict(pred=max(score, key=score.get), g_c=a, g_o=b, g_d=c,
                            neighbours=i_row.copy(), distances=d_row.copy(),
                            credibility=cred.copy(), overlap=ov.copy(),
                            weights=w.copy(), labels=lab.copy()))
        return res


class LCKNNFixed(LCKNN):
    """Unit exponents. Manuscript label: LCKNN-F."""

    def _exponents(self, dist_row, ind_row, overlap):
        return 1.0, 1.0, 1.0


class VWKNN:
    """Validity-weighted KNN: the validity score of MKNN (Parvin et al. 2008)
    times inverse distance. Manuscript label: VW-KNN."""

    def __init__(self, k=5, eps=EPS):
        self.k, self.eps = k, eps

    def fit(self, X, y):
        self.X, self.y = np.asarray(X, float), np.asarray(y)
        n = len(self.y)
        self.k_eff = min(self.k, max(1, n - 1))
        self.nn = NearestNeighbors(
            n_neighbors=min(self.k_eff + 1, n)).fit(self.X)
        _, inds = self.nn.kneighbors(self.X)
        self.train_nbrs_ = inds[:, 1:min(self.k_eff + 1, inds.shape[1])]
        self.validity = np.array([
            np.sum(self.y[self.train_nbrs_[i]] == self.y[i]) /
            max(len(self.train_nbrs_[i]), 1) for i in range(n)])
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        dists, inds = self.nn.kneighbors(X)
        out = []
        for d, idx in zip(dists, inds):
            d, idx = d[:self.k_eff], idx[:self.k_eff]
            w = (1.0 / (d + self.eps)) * self.validity[idx]
            lab = self.y[idx]
            score = {l: w[lab == l].sum() for l in np.unique(lab)}
            out.append(max(score, key=score.get))
        return np.array(out)


class DistanceKNN:
    def __init__(self, k=5, gamma=1.0):
        self.k, self.gamma = k, gamma

    def fit(self, X, y):
        self.X, self.y = np.asarray(X, float), np.asarray(y)
        self.k_eff = min(self.k, len(self.y))
        self.nn = NearestNeighbors(n_neighbors=self.k_eff).fit(self.X)
        return self

    def predict(self, X):
        dists, inds = self.nn.kneighbors(np.asarray(X, float))
        out = []
        for d, idx in zip(dists, inds):
            w = np.exp(-self.gamma * d)
            lab = self.y[idx]
            score = {l: w[lab == l].sum() for l in np.unique(lab)}
            out.append(max(score, key=score.get))
        return np.array(out)


class KernelKNN:
    def __init__(self, k=5, gamma=0.5):
        self.k, self.gamma = k, gamma

    def fit(self, X, y):
        self.X, self.y = np.asarray(X, float), np.asarray(y)
        self.k_eff = min(self.k, len(self.y))
        return self

    def predict(self, X):
        K = rbf_kernel(np.asarray(X, float), self.X, gamma=self.gamma)
        out = []
        for row in K:
            idx = np.argsort(-row)[:self.k_eff]
            w, lab = row[idx], self.y[idx]
            score = {l: w[lab == l].sum() for l in np.unique(lab)}
            out.append(max(score, key=score.get))
        return np.array(out)


class AdaptiveK:
    """Inner-CV neighbourhood selection. Applied to EVERY method under the
    matched-k protocol; applied only to LCKNN under the original protocol."""

    def __init__(self, factory, seed, k_candidates=None, n_splits=INNER_SPLITS):
        self.factory = factory
        self.seed = seed
        self.k_candidates = k_candidates or K_CANDIDATES
        self.n_splits = n_splits
        self.k_ = None
        self.model_ = None
        self.min_class_ = None

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        n = len(y)
        counts = np.bincount(y)
        self.min_class_ = int(counts[counts > 0].min())
        valid = [k for k in self.k_candidates if k < self.min_class_]
        if n < self.n_splits * 2 or not valid:
            self.k_ = min(valid[0] if valid else 1, max(1, n - 1))
            self.model_ = self.factory(self.k_).fit(X, y)
            return self
        try:
            cv = StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                                 random_state=self.seed)
            splits = list(cv.split(X, y))
        except ValueError:
            self.k_ = min(valid[0], max(1, n - 1))
            self.model_ = self.factory(self.k_).fit(X, y)
            return self

        best_k, best = None, -np.inf
        for k in valid:
            scores = []
            for tr, va in splits:
                inner = np.bincount(y[tr])
                if k >= int(inner[inner > 0].min()) or k >= len(tr):
                    continue
                try:
                    m = self.factory(k).fit(X[tr], y[tr])
                    scores.append(np.mean(m.predict(X[va]) == y[va]))
                except Exception:
                    continue
            if not scores:
                continue
            avg = float(np.mean(scores))
            if avg > best or (abs(avg - best) < 1e-9 and
                              (best_k is None or k < best_k)):
                best, best_k = avg, k
        self.k_ = min(best_k or valid[0], max(1, n - 1))
        self.model_ = self.factory(self.k_).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class AdaptiveKGamma:
    """Joint inner-CV selection of the neighbourhood size and the decay
    parameter. Used for Distance-KNN and Kernel-KNN under the tuned protocol,
    so that neither carries an untuned hyperparameter into the comparison.

    The search is nested inside the training partition exactly as AdaptiveK's
    is; the held-out fold is never seen."""

    def __init__(self, factory, seed, k_candidates=None, gammas=None,
                 n_splits=INNER_SPLITS):
        self.factory = factory
        self.seed = seed
        self.k_candidates = k_candidates or K_CANDIDATES
        self.gammas = gammas or GAMMA_GRID
        self.n_splits = n_splits
        self.k_ = None
        self.gamma_ = None
        self.model_ = None

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        nn = len(y)
        counts = np.bincount(y)
        min_class = int(counts[counts > 0].min())
        valid = [k for k in self.k_candidates if k < min_class]
        g0 = self.gammas[len(self.gammas) // 2]
        if nn < self.n_splits * 2 or not valid:
            self.k_ = min(valid[0] if valid else 1, max(1, nn - 1))
            self.gamma_ = g0
            self.model_ = self.factory(self.k_, self.gamma_).fit(X, y)
            return self
        try:
            cv = StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                                 random_state=self.seed)
            splits = list(cv.split(X, y))
        except ValueError:
            self.k_ = min(valid[0], max(1, nn - 1))
            self.gamma_ = g0
            self.model_ = self.factory(self.k_, self.gamma_).fit(X, y)
            return self

        best, best_kg = -np.inf, None
        for k in valid:
            for g in self.gammas:
                scores = []
                for tr, va in splits:
                    inner = np.bincount(y[tr])
                    if k >= int(inner[inner > 0].min()) or k >= len(tr):
                        continue
                    try:
                        m = self.factory(k, g).fit(X[tr], y[tr])
                        scores.append(np.mean(m.predict(X[va]) == y[va]))
                    except Exception:
                        continue
                if not scores:
                    continue
                avg = float(np.mean(scores))
                # ties broken towards the smaller k, then the smaller gamma,
                # so the choice is deterministic and does not favour
                # complexity.
                if avg > best or (abs(avg - best) < 1e-9 and best_kg is not None
                                  and (k, g) < best_kg):
                    best, best_kg = avg, (k, g)
        if best_kg is None:
            best_kg = (valid[0], g0)
        self.k_ = min(best_kg[0], max(1, nn - 1))
        self.gamma_ = best_kg[1]
        self.model_ = self.factory(self.k_, self.gamma_).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class MetricLearnWrapper:
    """LMNN / NCA. Learns the metric once, then optionally searches k for the
    final KNN in the transformed space. Learning the metric inside the k loop
    is computationally prohibitive and would not change the metric anyway."""

    def __init__(self, kind, seed, search_k=False, k=5):
        self.kind, self.seed, self.search_k, self.k = kind, seed, search_k, k

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.learner_ = LMNN(k=5) if self.kind == "LMNN" else NCA()
        self.learner_.fit(X, y)
        Xt = self.learner_.transform(X)
        if not self.search_k:
            self.k_ = self.k
            self.clf_ = KNeighborsClassifier(n_neighbors=self.k_).fit(Xt, y)
            return self
        counts = np.bincount(y)
        valid = [k for k in K_CANDIDATES if k < int(counts[counts > 0].min())]
        if not valid:
            valid = [1]
        best_k, best = valid[0], -np.inf
        try:
            cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True,
                                 random_state=self.seed)
            for k in valid:
                sc = []
                for tr, va in cv.split(Xt, y):
                    inner = np.bincount(y[tr])
                    if k >= int(inner[inner > 0].min()):
                        continue
                    c = KNeighborsClassifier(n_neighbors=k).fit(Xt[tr], y[tr])
                    sc.append(np.mean(c.predict(Xt[va]) == y[va]))
                if sc and np.mean(sc) > best:
                    best, best_k = float(np.mean(sc)), k
        except ValueError:
            pass
        self.k_ = best_k
        self.clf_ = KNeighborsClassifier(n_neighbors=self.k_).fit(Xt, y)
        return self

    def predict(self, X):
        return self.clf_.predict(self.learner_.transform(np.asarray(X, float)))


def build_models(seed, matched_k):
    """matched_k=False: protocol P1 (baselines at library defaults).
       matched_k=True: protocol P2 (every method searches k by inner CV)."""
    m = {}
    if matched_k:
        m["KNN"] = AdaptiveK(lambda k: KNeighborsClassifier(n_neighbors=k), seed)
        m["VW-KNN"] = AdaptiveK(lambda k: VWKNN(k=k), seed)
        m["Distance-KNN"] = AdaptiveK(lambda k: DistanceKNN(k=k, gamma=1.0), seed)
        m["Kernel-KNN"] = AdaptiveK(lambda k: KernelKNN(k=k, gamma=0.5), seed)
    else:
        m["KNN"] = KNeighborsClassifier(n_neighbors=5)
        m["VW-KNN"] = VWKNN(k=5)
        m["Distance-KNN"] = DistanceKNN(k=5, gamma=1.0)
        m["Kernel-KNN"] = KernelKNN(k=5, gamma=0.5)
    if HAS_ML and not QUICK:
        m["LMNN"] = MetricLearnWrapper("LMNN", seed, search_k=matched_k)
        m["NCA"] = MetricLearnWrapper("NCA", seed, search_k=matched_k)
    cap = KAPPA if WEIGHT_CAP else None
    m["LCKNN-F"] = AdaptiveK(lambda k: LCKNNFixed(k=k, cap=cap), seed)
    m["LCKNN-A"] = AdaptiveK(lambda k: LCKNN(k=k, cap=cap), seed)
    return m


# =============================================================================
#  DATA
# =============================================================================

def _uci_direct(rid):
    """UCI without ucimlrepo's CSV step.

    Asks the same public API for the dataset's data_url, then reads the CSV
    through an explicit certifi-backed TLS context. This is immune to the
    certificate problem described at the top of this file and to ucimlrepo
    swallowing the underlying error behind a generic message.
    """
    import json, ssl, urllib.request, io
    ctx = ssl.create_default_context(
        cafile=certifi.where() if certifi else None)
    api = f"https://archive.ics.uci.edu/api/dataset?id={int(rid)}"
    with urllib.request.urlopen(api, context=ctx, timeout=60) as resp:
        meta = json.load(resp)
    if meta.get("status") != 200:
        raise RuntimeError(meta.get("message", "UCI API error"))
    d = meta["data"]
    url = d.get("data_url")
    if not url:
        raise RuntimeError("no data_url for this dataset")
    with urllib.request.urlopen(url, context=ctx, timeout=120) as resp:
        df = pd.read_csv(io.BytesIO(resp.read()))
    return _uci_split(df, d.get("variables", []))


def _uci_split(df, variables):
    """Split a UCI CSV into features and target using the metadata roles.

    Kept separate from the download so it can be tested without network.
    """
    if df is None or df.empty:
        raise RuntimeError("UCI returned an empty CSV")
    tgt = [v["name"] for v in variables if v.get("role") == "Target"]
    if not tgt or tgt[0] not in df.columns:
        raise RuntimeError(f"target column not found (metadata says {tgt})")
    y = df[tgt[0]]
    drop = [v["name"] for v in variables
            if v.get("role") in ("Target", "ID") and v["name"] in df.columns]
    X = df.drop(columns=drop)
    if X.shape[1] == 0:
        raise RuntimeError("no feature columns left after dropping roles")
    return _clean(X, y)


def _clean(Xr, yr):
    """Encode any non-numeric column and impute missing values.

    The dtype test uses pandas' is_numeric_dtype rather than `== object`.
    Under pandas 3.x a text column reports dtype 'str', not 'object', so the
    older test silently missed it and the later .astype(float) raised
    'could not convert string to float'."""
    if isinstance(Xr, pd.DataFrame):
        df = Xr.copy()
        for c in df.columns:
            if not pd.api.types.is_numeric_dtype(df[c]):
                col = df[c].astype(str)
                col = col.replace({"nan": np.nan, "None": np.nan,
                                   "": np.nan, "?": np.nan})
                mv = col.mode()
                col = col.fillna(mv.iloc[0] if len(mv) else "missing")
                df[c] = LabelEncoder().fit_transform(col)
            elif pd.api.types.is_bool_dtype(df[c]):
                df[c] = df[c].astype(int)
        X = df.to_numpy(dtype=float, na_value=np.nan)
    else:
        X = np.asarray(Xr, float)
    if np.any(np.isnan(X)):
        X = SimpleImputer(strategy="mean").fit_transform(X)

    y = yr.values.ravel() if hasattr(yr, "values") else np.asarray(yr).ravel()
    ys = pd.Series(y)
    if not pd.api.types.is_numeric_dtype(ys):
        y = LabelEncoder().fit_transform(ys.astype(str))
    else:
        y = LabelEncoder().fit_transform(ys.astype(str))
    return X, np.asarray(y).astype(int)


def load_datasets():
    """The sixteen analysis datasets, plus Statlog when TRY_STATLOG is set."""
    S = 42          # generator seed, fixed
    ds = {
        "Breast Cancer":      load_breast_cancer(return_X_y=True),
        "Digits":             load_digits(return_X_y=True),
        "Moons":              make_moons(n_samples=800, noise=0.15, random_state=S),
        "Circles":            make_circles(n_samples=800, noise=0.1, factor=0.5,
                                           random_state=S),
        "Synthetic-HighDim":  make_classification(n_samples=1000, n_features=20,
                                n_informative=5, n_redundant=5, random_state=S),
        "Synthetic-Noisy":    make_classification(n_samples=1000, n_features=15,
                                n_informative=3, n_redundant=5, flip_y=0.15,
                                class_sep=0.5, random_state=S),
        "Synthetic-Distance": make_classification(n_samples=1000, n_features=20,
                                n_informative=10, n_redundant=5, class_sep=2.5,
                                flip_y=0.0, random_state=S),
        "Synthetic-Overlap":  make_moons(n_samples=1000, noise=0.25, random_state=S),
    }
    if QUICK:
        log(f"QUICK mode: {len(ds)} built-in datasets only")
        return ds
    # UCI, with an OpenML fallback. ucimlrepo intermittently fails to parse
    # the CSV for some datasets; OpenML serves the same data independently.
    UCI_SPECS = [("Heart Disease", 45, "heart-statlog"),
                 ("Sonar", 151, "sonar"),
                 ("Ionosphere", 52, "ionosphere"),
                 ("Glass Identification", 42, "glass")]
    if TRY_STATLOG:
        # Statlog is retrieved for its diagnostics table only; it is
        # excluded from every analysis.
        UCI_SPECS.append(("Statlog Vehicle", 149, "vehicle"))

    def _via_ucimlrepo(rid):
        from ucimlrepo import fetch_ucirepo
        r = fetch_ucirepo(id=rid)
        return _clean(r.data.features.copy(), r.data.targets.iloc[:, 0])

    def _via_openml(slug):
        from sklearn.datasets import fetch_openml
        b = fetch_openml(name=slug, version=1, as_frame=True, parser="auto")
        return _clean(b.data.copy(), b.target)

    for name, rid, slug in UCI_SPECS:
        got = False
        for label, fn in (("UCI", lambda: _via_ucimlrepo(rid)),
                          ("UCI-direct", lambda: _uci_direct(rid)),
                          ("OpenML", lambda: _via_openml(slug))):
            try:
                ds[name] = fn()
                log(f"[{label}] {name:<24} {ds[name][0].shape}", 1)
                got = True
                break
            except Exception as e:
                log(f"[retry]  {name:<24} via {label}: "
                    f"{str(e)[:70]}", 1)
        if not got:
            log(f"[FAIL]   {name:<24} both sources failed", 1)
    try:
        import kagglehub
        from kagglehub import KaggleDatasetAdapter
        # kagglehub renamed load_dataset -> dataset_load and deprecated the
        # old name. Prefer whichever this installation provides, so a
        # kagglehub upgrade cannot stop the run at the loading stage.
        _kag_load = getattr(kagglehub, "dataset_load", None) \
            or kagglehub.load_dataset
        loaders = [
            ("Lung Cancer", "vasanth3406/survey-lung-cancer-dataset", None, "LUNG_CANCER"),
            ("Disease", "uom190346a/disease-symptoms-and-patient-profile-dataset",
             "Disease_symptom_and_patient_profile_dataset.csv", "Outcome Variable"),
            ("Titanic", "yasserh/titanic-dataset", "Titanic-Dataset.csv", "Survived"),
            ("Diabetes", "saurabh00007/diabetescsv", "diabetes.csv", "Outcome"),
        ]
        for name, path, file, target in loaders:
            try:
                if file is None:
                    p = kagglehub.dataset_download(path)
                    csv = next(f for f in os.listdir(p) if f.endswith(".csv"))
                    df = pd.read_csv(os.path.join(p, csv))
                elif name == "Titanic":
                    df = pd.read_csv(kagglehub.dataset_download(path, file))
                    df = df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)
                else:
                    df = _kag_load(KaggleDatasetAdapter.PANDAS, path, file)
                ds[name] = _clean(df.drop(target, axis=1), df[target])
                log(f"[Kaggle] {name:<24} {ds[name][0].shape}", 1)
            except Exception as e:
                log(f"[FAIL]   {name:<24} {e}", 1)
    except ImportError:
        log("kagglehub not installed — Kaggle datasets skipped", 1)
    return ds


def add_noise(X, sigma, rng):
    return X if sigma <= 0 else X + rng.normal(0, sigma, X.shape)


def preprocess(a, b):
    sc = StandardScaler()
    return sc.fit_transform(a), sc.transform(b)


def prepare_fold(Xtr, Xte, sigma, rng):
    """Standardise with the training part, then add Gaussian noise of
    standard deviation sigma to both parts, so sigma is expressed in
    standard-deviation units and means the same thing on every dataset."""
    Xtr, Xte = preprocess(Xtr, Xte)
    if sigma > 0:
        Xtr, Xte = add_noise(Xtr, sigma, rng), add_noise(Xte, sigma, rng)
    return Xtr, Xte


def flip_labels(y, rate, rng):
    """Corrupt a fraction of TRAINING labels by reassigning each
    selected instance uniformly among the other classes. Test labels are
    never touched."""
    if rate <= 0:
        return y.copy(), 0
    y = np.asarray(y).copy()
    classes = np.unique(y)
    if len(classes) < 2:
        return y, 0
    n_flip = int(round(rate * len(y)))
    if n_flip == 0:
        return y, 0
    idx = rng.choice(len(y), n_flip, replace=False)
    for i in idx:
        alt = classes[classes != y[i]]
        y[i] = rng.choice(alt)
    return y, int(n_flip)


def all_metrics(y_true, y_pred):
    return dict(
        Accuracy=accuracy_score(y_true, y_pred),
        WeightedF1=f1_score(y_true, y_pred, average="weighted"),
        MacroF1=f1_score(y_true, y_pred, average="macro"),
        BalancedAcc=balanced_accuracy_score(y_true, y_pred),
        MCC=matthews_corrcoef(y_true, y_pred),
        Kappa=cohen_kappa_score(y_true, y_pred),
    )


NAN_METRICS = dict(Accuracy=np.nan, WeightedF1=np.nan, MacroF1=np.nan,
                   BalancedAcc=np.nan, MCC=np.nan, Kappa=np.nan)


# =============================================================================
#  STATISTICS
# =============================================================================

def rank_biserial(a, b):
    """Matched-pairs rank-biserial correlation: the effect size that belongs
    with the Wilcoxon signed-rank test. Range [-1, 1]."""
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = pd.Series(np.abs(d)).rank().values
    pos, neg = r[d > 0].sum(), r[d < 0].sum()
    tot = pos + neg
    return 0.0 if tot == 0 else float((pos - neg) / tot)


def cliffs_delta(a, b):
    """Cliff's delta on the paired differences."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n == 0:
        return 0.0
    d = a - b
    return float((np.sum(d > 0) - np.sum(d < 0)) / n)


def interpret_delta(d):
    ad = abs(d)
    return ("negligible" if ad < 0.147 else "small" if ad < 0.33
            else "medium" if ad < 0.474 else "large")


def hodges_lehmann(a, b):
    """Median of the paired differences (the HL location estimator for the
    one-sample signed-rank setting)."""
    d = np.asarray(a) - np.asarray(b)
    return float(np.median(d))


def bootstrap_ci(a, b, n_boot=None, alpha=ALPHA, seed=42):
    """Percentile bootstrap CI on the mean paired difference."""
    n_boot = n_boot or N_BOOTSTRAP
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    n = len(d)
    if n == 0:
        return (np.nan, np.nan)
    boots = np.array([np.mean(rng.choice(d, n, replace=True))
                      for _ in range(n_boot)])
    return (float(np.percentile(boots, 100 * alpha / 2)),
            float(np.percentile(boots, 100 * (1 - alpha / 2))))


def mean_ci(vals, n_boot=None, alpha=ALPHA, seed=42):
    n_boot = n_boot or N_BOOTSTRAP
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    boots = np.array([np.mean(rng.choice(v, len(v), replace=True))
                      for _ in range(n_boot)])
    return (float(v.mean()),
            float(np.percentile(boots, 100 * alpha / 2)),
            float(np.percentile(boots, 100 * (1 - alpha / 2))))


def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        run = max(run, min(1.0, p[idx] * (m - rank)))
        adj[idx] = run
    return adj


def stars(p):
    return ("***" if p < 0.001 else "**" if p < 0.01
            else "*" if p < 0.05 else "n.s.")


def paired_vectors(df, ref, comp, noise, metric="Accuracy", seed=None):
    d = df[df.Noise == noise]
    if seed is not None:
        d = d[d.Seed == seed]
    a, b = [], []
    keys = ["Dataset", "Fold"] + ([] if seed is not None else ["Seed"])
    for _, g in d.groupby(keys):
        rv = g.loc[g.Model == ref, metric]
        cv = g.loc[g.Model == comp, metric]
        if len(rv) and len(cv):
            rv, cv = rv.values[0], cv.values[0]
            if not (pd.isna(rv) or pd.isna(cv)):
                a.append(rv)
                b.append(cv)
    return np.array(a), np.array(b)


def comparison_table(df, noise, metric="Accuracy", seed=None, refs=PROPOSED):
    """Full pairwise table with p-values, Holm correction and effect sizes."""
    rows = []
    for ref in refs:
        raws, recs = [], []
        for b in BASELINES:
            if b not in df.Model.unique():
                continue
            x, y = paired_vectors(df, ref, b, noise, metric, seed)
            if len(x) < 3:
                continue
            w = int((x > y + TIE_THRESHOLD).sum())
            l = int((x < y - TIE_THRESHOLD).sum())
            try:
                p = float(wilcoxon(x, y)[1])
            except Exception:
                p = 1.0
            lo, hi = bootstrap_ci(x, y)
            raws.append(p)
            recs.append(dict(
                Reference=ref, Baseline=b, N_Pairs=len(x),
                Wins=w, Ties=len(x) - w - l, Losses=l,
                Mean_Diff=float(np.mean(x - y)),
                CI_Low=lo, CI_High=hi,
                HL_Median=hodges_lehmann(x, y),
                Rank_Biserial=rank_biserial(x, y),
                Cliffs_Delta=cliffs_delta(x, y),
                Effect_Size=interpret_delta(cliffs_delta(x, y)),
                p_raw=p))
        if not recs:
            continue
        adj = holm(raws)
        for r, a in zip(recs, adj):
            r["p_holm"] = float(a)
            r["Sig_raw"] = stars(r["p_raw"])
            r["Sig_holm"] = stars(a)
            r["Metric"] = metric
            r["Noise"] = noise
            rows.append(r)
    # head-to-head, outside the correction family
    x, y = paired_vectors(df, "LCKNN-F", "LCKNN-A", noise, metric, seed)
    if len(x) >= 3:
        w = int((x > y + TIE_THRESHOLD).sum())
        l = int((x < y - TIE_THRESHOLD).sum())
        try:
            p = float(wilcoxon(x, y)[1])
        except Exception:
            p = 1.0
        lo, hi = bootstrap_ci(x, y)
        rows.append(dict(
            Reference="LCKNN-F", Baseline="LCKNN-A (head-to-head)",
            N_Pairs=len(x), Wins=w, Ties=len(x) - w - l, Losses=l,
            Mean_Diff=float(np.mean(x - y)), CI_Low=lo, CI_High=hi,
            HL_Median=hodges_lehmann(x, y),
            Rank_Biserial=rank_biserial(x, y),
            Cliffs_Delta=cliffs_delta(x, y),
            Effect_Size=interpret_delta(cliffs_delta(x, y)),
            p_raw=p, p_holm=np.nan, Sig_raw=stars(p), Sig_holm="unadjusted",
            Metric=metric, Noise=noise))
    return pd.DataFrame(rows)


def dataset_level_table(df, noise, metric="Accuracy", refs=PROPOSED,
                        protocol=None):
    """Demsar (2006) treats the DATASET as the unit of comparison: folds
    from one dataset share training data and are not independent, so pooling
    them overstates the sample size. Each dataset contributes one mean here,
    giving n=16 rather than n=160."""
    sub = df[df.Noise == noise]
    if protocol is not None and "Protocol" in sub.columns:
        sub = sub[sub.Protocol == protocol]
    piv = sub.groupby(["Dataset", "Model"])[metric].mean().unstack("Model")
    rows = []
    for ref in refs:
        if ref not in piv.columns:
            continue
        raws, recs = [], []
        for b in BASELINES:
            if b not in piv.columns:
                continue
            pair = piv[[ref, b]].dropna()
            if len(pair) < 5:
                continue
            a, c = pair[ref].values, pair[b].values
            try:
                p = float(wilcoxon(a, c)[1])
            except Exception:
                p = 1.0
            raws.append(p)
            recs.append(dict(
                Reference=ref, Baseline=b, N_Datasets=len(pair),
                Wins=int((a > c + TIE_THRESHOLD).sum()),
                Ties=int((np.abs(a - c) <= TIE_THRESHOLD).sum()),
                Losses=int((a < c - TIE_THRESHOLD).sum()),
                Mean_Diff=float(np.mean(a - c)),
                HL_Median=hodges_lehmann(a, c),
                Cliffs_Delta=cliffs_delta(a, c),
                Effect_Size=interpret_delta(cliffs_delta(a, c)),
                p_raw=p))
        if not recs:
            continue
        for r, q in zip(recs, holm(raws)):
            r["p_holm"] = float(q)
            r["Sig_raw"] = stars(r["p_raw"])
            r["Sig_holm"] = stars(q)
            r["Metric"] = metric
            r["Noise"] = noise
            r["Unit"] = "dataset"
            rows.append(r)
    return pd.DataFrame(rows)


def friedman_block(df, noise, metric="Accuracy"):
    sub = df[df.Noise == noise]
    piv = (sub.groupby(["Dataset", "Model"])[metric].mean()
           .unstack("Model"))
    cols = [m for m in MODEL_ORDER if m in piv.columns]
    piv = piv[cols].dropna()
    if len(piv) < 3 or len(cols) < 3:
        return None
    stat, p = friedmanchisquare(*[piv[c].values for c in cols])
    ranks = piv.rank(axis=1, ascending=False, method="average").mean(axis=0)
    k, n = len(cols), len(piv)
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
         7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}.get(k, 3.164)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    return dict(chi2=float(stat), df=k - 1, p=float(p), n=n, k=k,
                ranks=ranks, cd=float(cd))


# =============================================================================
#  STAGE A/B/C/D  — core experiment, both protocols, all seeds
# =============================================================================

def run_core(datasets):
    """Checkpoints after every (seed, protocol) block. A crash costs at most
    one block, not the whole stage."""
    ck = load_ckpt("core")
    if ck is not None:
        log("core: loaded from checkpoint (complete)")
        return ck["perf"], ck["runtime"], ck["comp"], ck["ksel"]

    perf, runtime, comp, ksel = [], [], [], []
    total = len(SEEDS) * 2 * len(NOISE_MAIN) * len(datasets)
    done = 0
    t0 = time.time()

    for seed in SEEDS:
        for matched in (False, True):
            block = f"core_s{seed}_{'m' if matched else 'o'}"
            cached = load_ckpt(block)
            if cached is not None:
                perf += cached["perf"]
                runtime += cached["runtime"]
                comp += cached["comp"]
                ksel += cached["ksel"]
                done += len(NOISE_MAIN) * len(datasets)
                log(f"resumed block {block} from checkpoint "
                    f"({len(cached['perf'])} records)", 1)
                continue
            b_perf, b_rt, b_comp, b_ksel = [], [], [], []
            proto = "matched-k" if matched else "original"
            for noise in NOISE_MAIN:
                for dname, (X, y) in datasets.items():
                    rng = np.random.default_rng(seed)
                    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                          random_state=seed)
                    for fold, (tr, te) in enumerate(skf.split(X, y)):
                        Xtr, Xte = prepare_fold(X[tr].copy(), X[te].copy(),
                                                noise, rng)
                        ytr, yte = y[tr], y[te]
                        models = build_models(seed, matched)
                        for mname, model in models.items():
                            t_fit = t_pred = np.nan
                            try:
                                s = time.perf_counter()
                                model.fit(Xtr, ytr)
                                t_fit = time.perf_counter() - s
                                s = time.perf_counter()
                                pred = model.predict(Xte)
                                t_pred = time.perf_counter() - s
                                mets = all_metrics(yte, pred)
                            except Exception as e:
                                mets = dict(NAN_METRICS)
                                if fold == 0:
                                    log(f"[warn] {mname}/{dname}: {e}", 2)
                            b_perf.append(dict(Seed=seed, Protocol=proto, Noise=noise,
                                               Dataset=dname, Fold=fold, Model=mname,
                                               **mets))
                            b_rt.append(dict(Seed=seed, Protocol=proto, Noise=noise,
                                             Dataset=dname, Fold=fold, Model=mname,
                                             Train=t_fit, Pred=t_pred,
                                             Total=(t_fit or 0) + (t_pred or 0)))
                            kv = getattr(model, "k_", None)
                            if kv is not None:
                                b_ksel.append(dict(Seed=seed, Protocol=proto, Noise=noise,
                                                   Dataset=dname, Fold=fold, Model=mname,
                                                   Selected_k=kv,
                                                   Min_Class=getattr(model, "min_class_", np.nan)))
                            # component exponents, LCKNN-A only, original protocol
                            if (mname == "LCKNN-A" and not matched
                                    and seed == SEEDS[0]
                                    and isinstance(model, AdaptiveK)):
                                try:
                                    for e in model.model_.explain(Xte):
                                        tot = e["g_c"] + e["g_o"] + e["g_d"]
                                        if tot > 1e-10:
                                            b_comp.append(dict(
                                                Dataset=dname, Noise=noise, Fold=fold,
                                                g_c=e["g_c"], g_o=e["g_o"], g_d=e["g_d"],
                                                c_norm=e["g_c"] / tot,
                                                o_norm=e["g_o"] / tot,
                                                d_norm=e["g_d"] / tot))
                                except Exception:
                                    pass
                    done += 1
                    if done % 5 == 0 or done == total:
                        el = time.time() - t0
                        eta = el / done * (total - done)
                        log(f"[{done}/{total}] seed {seed} | {proto} | "
                            f"sigma={noise} | {dname}  "
                            f"(elapsed {el/60:.1f}m, eta {eta/60:.1f}m)", 1)
            save_ckpt(block, dict(perf=b_perf, runtime=b_rt,
                                  comp=b_comp, ksel=b_ksel))
            perf += b_perf
            runtime += b_rt
            comp += b_comp
            ksel += b_ksel
            log(f"checkpoint written: {block}", 1)

    out = (pd.DataFrame(perf), pd.DataFrame(runtime),
           pd.DataFrame(comp), pd.DataFrame(ksel))
    save_ckpt("core", dict(perf=out[0], runtime=out[1], comp=out[2], ksel=out[3]))
    return out


# =============================================================================
#  STAGE — label noise
#  Training labels are corrupted; test labels stay clean.
# =============================================================================

def run_label_noise(datasets):
    ck = load_ckpt("label_noise")
    if ck is not None:
        log("label noise: loaded from checkpoint")
        return ck
    rows = []
    seeds = SEEDS[:LABEL_SEEDS]
    total = len(seeds) * len(LABEL_FLIP) * len(datasets)
    done = 0
    t0 = time.time()
    for seed in seeds:
        for rate in LABEL_FLIP:
            for dname, (X, y) in datasets.items():
                rng = np.random.default_rng(seed)
                skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                      random_state=seed)
                for fold, (tr, te) in enumerate(skf.split(X, y)):
                    Xtr, Xte = X[tr].copy(), X[te].copy()
                    ytr, yte = y[tr].copy(), y[te]
                    ytr_noisy, n_flip = flip_labels(ytr, rate, rng)
                    Xtr, Xte = prepare_fold(Xtr, Xte, 0.0, rng)
                    for mname, model in build_models(seed, True).items():
                        try:
                            model.fit(Xtr, ytr_noisy)
                            mets = all_metrics(yte, model.predict(Xte))
                        except Exception:
                            mets = dict(NAN_METRICS)
                        rows.append(dict(Seed=seed, FlipRate=rate, Dataset=dname,
                                         Fold=fold, Model=mname,
                                         N_Flipped=n_flip, **mets))
                done += 1
                if done % 10 == 0 or done == total:
                    el = time.time() - t0
                    log(f"[{done}/{total}] label noise  "
                        f"(elapsed {el/60:.1f}m, eta {el/done*(total-done)/60:.1f}m)", 1)
    df = pd.DataFrame(rows)
    save_ckpt("label_noise", df)
    return df


# =============================================================================
#  STAGE — weight cap
#  Same folds, capped against uncapped weights.
# =============================================================================

def run_clipping(datasets):
    ck = load_ckpt("clipping")
    if ck is not None:
        log("clipping: loaded from checkpoint")
        return ck
    rows = []
    seeds = SEEDS[:2]
    for seed in seeds:
        for dname, (X, y) in datasets.items():
            rng = np.random.default_rng(seed)
            skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                  random_state=seed)
            for fold, (tr, te) in enumerate(skf.split(X, y)):
                Xtr, Xte = X[tr].copy(), X[te].copy()
                ytr, yte = y[tr], y[te]
                Xtr, Xte = prepare_fold(Xtr, Xte, 0.0, rng)
                # how many test points coincide with a training point?
                try:
                    nn0 = NearestNeighbors(n_neighbors=1).fit(Xtr)
                    d0, _ = nn0.kneighbors(Xte)
                    n_dup = int((d0[:, 0] < 1e-8).sum())
                except Exception:
                    n_dup = 0
                for variant, cls in (("LCKNN-F", LCKNNFixed), ("LCKNN-A", LCKNN)):
                    for setting, capval in (("uncapped", None), ("capped", KAPPA)):
                        try:
                            m = AdaptiveK(
                                lambda k, c=cls, cv=capval: c(k=k, cap=cv), seed)
                            m.fit(Xtr, ytr)
                            mets = all_metrics(yte, m.predict(Xte))
                        except Exception:
                            mets = dict(NAN_METRICS)
                        rows.append(dict(Seed=seed, Dataset=dname, Fold=fold,
                                         Variant=variant, Setting=setting,
                                         N_Duplicates=n_dup, **mets))
        log(f"clipping seed {seed} done", 1)
    df = pd.DataFrame(rows)
    save_ckpt("clipping", df)
    return df


# =============================================================================
#  STAGE E — noise sweep
# =============================================================================

def run_noise_sweep(datasets):
    ck = load_ckpt("noise_sweep")
    if ck is not None:
        log("noise sweep: loaded from checkpoint")
        return ck
    rows = []
    seeds = SEEDS[:3]
    total = len(seeds) * len(NOISE_SWEEP) * len(datasets)
    done = 0
    for seed in seeds:
        for sigma in NOISE_SWEEP:
            for dname, (X, y) in datasets.items():
                rng = np.random.default_rng(seed)
                skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                      random_state=seed)
                for fold, (tr, te) in enumerate(skf.split(X, y)):
                    Xtr, Xte = X[tr].copy(), X[te].copy()
                    ytr, yte = y[tr], y[te]
                    if sigma > 0:
                        pass
                    Xtr, Xte = prepare_fold(Xtr, Xte, sigma, rng)
                    models = {k: v for k, v in build_models(seed, True).items()
                              if k in SWEEP_METHODS}
                    for mname, model in models.items():
                        try:
                            model.fit(Xtr, ytr)
                            mets = all_metrics(yte, model.predict(Xte))
                        except Exception:
                            mets = dict(NAN_METRICS)
                        rows.append(dict(Seed=seed, Sigma=sigma, Dataset=dname,
                                         Fold=fold, Model=mname, **mets))
                done += 1
                if done % 10 == 0 or done == total:
                    log(f"[{done}/{total}] noise sweep", 1)
    df = pd.DataFrame(rows)
    save_ckpt("noise_sweep", df)
    return df


# =============================================================================
#  STAGE F — component ablation
# =============================================================================

ABLATIONS = {
    "none (majority)":   (0, 0, 0),
    "C only":            (1, 0, 0),
    "O only":            (0, 1, 0),
    "d only":            (0, 0, 1),
    "C + O":             (1, 1, 0),
    "C + d":             (1, 0, 1),
    "O + d":             (0, 1, 1),
    "C + O + d (full)":  (1, 1, 1),
}


def run_ablation(datasets):
    ck = load_ckpt("ablation")
    if ck is not None:
        log("ablation: loaded from checkpoint")
        return ck
    rows = []
    seeds = SEEDS[:3]
    total = len(seeds) * len(NOISE_MAIN) * len(datasets)
    done = 0
    for seed in seeds:
        for noise in NOISE_MAIN:
            for dname, (X, y) in datasets.items():
                rng = np.random.default_rng(seed)
                skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                      random_state=seed)
                for fold, (tr, te) in enumerate(skf.split(X, y)):
                    Xtr, Xte = X[tr].copy(), X[te].copy()
                    ytr, yte = y[tr], y[te]
                    if noise > 0:
                        pass
                    Xtr, Xte = prepare_fold(Xtr, Xte, noise, rng)
                    # k is selected once per (variant, fold) using the full
                    # component set, then held fixed across ablations. This
                    # isolates the effect of removing a component from the
                    # effect of re-tuning k, which is the comparison of
                    # interest, and avoids 16 redundant inner-CV searches.
                    for variant, cls in (("LCKNN-F", LCKNNFixed),
                                         ("LCKNN-A", LCKNN)):
                        try:
                            sel = AdaptiveK(
                                lambda k, c=cls: c(k=k, cap=_CAP), seed)
                            sel.fit(Xtr, ytr)
                            k_fixed = sel.k_
                        except Exception:
                            k_fixed = 5
                        for label, mask in ABLATIONS.items():
                            try:
                                mdl = cls(k=k_fixed, mask=mask,
                                          cap=_CAP).fit(Xtr, ytr)
                                mets = all_metrics(yte, mdl.predict(Xte))
                            except Exception:
                                mets = dict(NAN_METRICS)
                            rows.append(dict(Seed=seed, Noise=noise, Dataset=dname,
                                             Fold=fold, Variant=variant,
                                             Components=label, k=k_fixed, **mets))
                done += 1
                if done % 10 == 0 or done == total:
                    log(f"[{done}/{total}] ablation", 1)
    df = pd.DataFrame(rows)
    save_ckpt("ablation", df)
    return df


# =============================================================================
#  STAGE G — scalability
# =============================================================================

def run_scalability():
    ck = load_ckpt("scalability")
    if ck is not None:
        log("scalability: loaded from checkpoint")
        return ck
    rows = []
    for n in SCALE_SIZES:
        X, y = make_classification(n_samples=n, n_features=20, n_informative=10,
                                   n_redundant=5, random_state=42)
        tr = int(0.8 * n)
        Xtr, Xte, ytr, yte = X[:tr], X[tr:], y[:tr], y[tr:]
        Xtr, Xte = preprocess(Xtr, Xte)
        for mname, model in build_models(42, False).items():
            if mname in ("LMNN", "NCA") and n > SCALE_LMNN_CAP:
                continue
            try:
                s = time.perf_counter()
                model.fit(Xtr, ytr)
                t_fit = time.perf_counter() - s
                s = time.perf_counter()
                model.predict(Xte)
                t_pred = time.perf_counter() - s
                rows.append(dict(n=n, Model=mname, Train=t_fit, Pred=t_pred,
                                 Pred_per_query=t_pred / max(len(Xte), 1),
                                 Total=t_fit + t_pred))
            except Exception as e:
                log(f"[warn] scalability {mname} n={n}: {e}", 2)
        log(f"n={n} done", 1)
    df = pd.DataFrame(rows)
    save_ckpt("scalability", df)
    return df


# =============================================================================
#  STAGE — sensitivity to k
# =============================================================================

def run_sensitivity(datasets):
    ck = load_ckpt("sensitivity")
    if ck is not None:
        log("sensitivity: loaded from checkpoint")
        return ck
    rows = []
    seed = SEEDS[0]
    for noise in NOISE_MAIN:
        for dname, (X, y) in datasets.items():
            rng = np.random.default_rng(seed)
            skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(skf.split(X, y)):
                Xtr, Xte = X[tr].copy(), X[te].copy()
                ytr, yte = y[tr], y[te]
                Xtr, Xte = prepare_fold(Xtr, Xte, noise, rng)
                for k in K_CANDIDATES:
                    for variant, cls in (("LCKNN-F", LCKNNFixed), ("LCKNN-A", LCKNN)):
                        try:
                            mets = all_metrics(
                                yte, cls(k=k, cap=_CAP).fit(Xtr, ytr).predict(Xte))
                        except Exception:
                            mets = dict(NAN_METRICS)
                        rows.append(dict(Noise=noise, Dataset=dname, Fold=fold,
                                         k=k, Variant=variant, **mets))
        log(f"sensitivity sigma={noise} done", 1)
    df = pd.DataFrame(rows)
    save_ckpt("sensitivity", df)
    return df


# =============================================================================
#  STAGE I  — joint (k, gamma) tuning for the two decay-parameter baselines
# =============================================================================

def run_gamma_tuning(datasets):
    """Distance-KNN and Kernel-KNN with gamma selected by the same inner CV
    that selects k.

    Only these two methods are re-run. Under the tuned protocol the other six
    are identical to their matched-k results, because none of them has a
    second hyperparameter, so re-running them would only repeat the matched-k
    numbers. The analysis joins this stage's rows to the
    matched-k rows of the other six."""
    ck = load_ckpt("gamma_tuning")
    if ck is not None:
        log("gamma tuning: loaded from checkpoint")
        return ck
    rows = []
    total = len(SEEDS) * len(NOISE_MAIN) * len(datasets)
    done, t0 = 0, time.time()
    for seed in SEEDS:
        for noise in NOISE_MAIN:
            for dname, (X, y) in datasets.items():
                rng = np.random.default_rng(seed)
                skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                      random_state=seed)
                for fold, (tr, te) in enumerate(skf.split(X, y)):
                    Xtr, Xte = prepare_fold(X[tr].copy(), X[te].copy(),
                                            noise, rng)
                    ytr, yte = y[tr], y[te]
                    for mname, fac in (
                            ("Distance-KNN",
                             lambda k, g: DistanceKNN(k=k, gamma=g)),
                            ("Kernel-KNN",
                             lambda k, g: KernelKNN(k=k, gamma=g))):
                        sel_k = sel_g = np.nan
                        try:
                            m = AdaptiveKGamma(fac, seed)
                            m.fit(Xtr, ytr)
                            sel_k, sel_g = m.k_, m.gamma_
                            mets = all_metrics(yte, m.predict(Xte))
                        except Exception:
                            mets = dict(NAN_METRICS)
                        rows.append(dict(Seed=seed, Protocol="tuned",
                                         Noise=noise, Dataset=dname, Fold=fold,
                                         Model=mname, Sel_k=sel_k,
                                         Sel_gamma=sel_g, **mets))
                done += 1
                if done % 5 == 0 or done == total:
                    el = time.time() - t0
                    log(f"[{done}/{total}] gamma tuning "
                        f"(elapsed {el/60:.0f}m, eta "
                        f"{el/done*(total-done)/60:.0f}m)", 1)
                    set_status(stage="STAGE I  JOINT (k, gamma) TUNING",
                               detail=f"{done}/{total}")
    df = pd.DataFrame(rows)
    save_ckpt("gamma_tuning", df)
    return df


def build_tuned_protocol(perf, gamma_df):
    """The tuned protocol: matched-k for the six methods without a decay
    parameter, joint (k, gamma) tuning for the two that have one."""
    if perf is None or gamma_df is None or gamma_df.empty:
        return None
    keep = perf[(perf.Protocol == "matched-k") &
                (~perf.Model.isin(["Distance-KNN", "Kernel-KNN"]))].copy()
    keep["Protocol"] = "tuned"
    g = gamma_df.drop(columns=[c for c in ("Sel_k", "Sel_gamma")
                               if c in gamma_df.columns])
    cols = [c for c in keep.columns if c in g.columns]
    return pd.concat([keep[cols], g[cols]], ignore_index=True)


# =============================================================================
#  STAGE J  — influence of a single dataset
# =============================================================================

def exclusion_tables(perf, drop_dataset=INFLUENTIAL_DATASET):
    """Every headline comparison recomputed with one dataset removed.

    A few datasets with large absolute margins can carry a pooled statistic.
    Exact match, so Heart Disease is not removed."""
    if perf is None or perf.empty:
        return {}
    sub = perf[perf.Dataset != drop_dataset]
    out = {}
    for proto in sorted(sub.Protocol.unique()):
        p = sub[sub.Protocol == proto]
        for noise in NOISE_MAIN:
            tag = f"{proto[:5]}_{'cl' if noise == 0 else 'ns'}"
            try:
                out[f"Excl_{tag}"] = comparison_table(p, noise, "Accuracy")
            except Exception:
                pass
            try:
                out[f"ExclDS_{tag}"] = dataset_level_table(
                    sub, noise, "Accuracy", protocol=proto)
            except Exception:
                pass
    return out


# =============================================================================
#  FIGURES
# =============================================================================

def savefig(name):
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), dpi=300,
                    bbox_inches="tight")
    plt.close()
    log(f"figure: {name}", 1)


def fig_cd(fr_clean, fr_noisy, name):
    if fr_clean is None or fr_noisy is None:
        return
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 9.0))
    for ax, fr, title in [(axes[0], fr_clean, "Clean condition"),
                          (axes[1], fr_noisy, r"Noisy condition, $\sigma=0.1$")]:
        s = fr["ranks"].sort_values()
        methods, vals, k, cd = list(s.index), s.values, len(s), fr["cd"]
        lo = max(1, int(np.floor(vals.min() - 0.5)))
        hi = int(np.ceil(vals.max() + 0.5))
        n_left = (k + 1) // 2
        gap, y0 = 0.60, -0.75
        ybot = y0 - gap * max(n_left, k - n_left) - 0.55
        ax.set_xlim(lo - 0.55, hi + 0.55)
        ax.set_ylim(ybot - 1.15, 1.85)
        ax.set_yticks([])
        ax.set_xticks(range(lo, hi + 1))
        ax.tick_params(axis="x", labelsize=9, length=4, top=True,
                       labeltop=True, bottom=False, labelbottom=False)
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.plot([lo, hi], [0, 0], "k-", lw=1.1, zorder=3)
        for t in range(lo, hi + 1):
            ax.plot([t, t], [0, 0.13], "k-", lw=1.0, zorder=3)
        ax.set_title(f"{title}  ($n={fr['n']}$ datasets)",
                     fontsize=11.5, fontweight="bold", pad=26)
        ycd = 1.15
        ax.plot([lo, lo + cd], [ycd, ycd], "k-", lw=2.0)
        for xx in (lo, lo + cd):
            ax.plot([xx, xx], [ycd - .10, ycd + .10], "k-", lw=2.0)
        ax.text(lo + cd / 2, ycd + .16, f"CD = {cd:.3f}", ha="center",
                va="bottom", fontsize=9.5, fontweight="bold")
        xl, xr = lo - 0.42, hi + 0.42
        for i, (m, r) in enumerate(zip(methods, vals)):
            emph = m.startswith("LCKNN")
            lw = 1.5 if emph else 1.0
            fw = "bold" if emph else "normal"
            if i < n_left:
                yy = y0 - gap * i
                ax.plot([r, r], [0, yy], "k-", lw=lw)
                ax.plot([r, xl], [yy, yy], "k-", lw=lw)
                ax.text(xl - .10, yy, f"{m}  ({r:.3f})", ha="right",
                        va="center", fontsize=9, fontweight=fw)
            else:
                yy = y0 - gap * (k - 1 - i)
                ax.plot([r, r], [0, yy], "k-", lw=lw)
                ax.plot([r, xr], [yy, yy], "k-", lw=lw)
                ax.text(xr + .10, yy, f"({r:.3f})  {m}", ha="left",
                        va="center", fontsize=9, fontweight=fw)
            ax.plot(r, 0, "ko", ms=5.5, zorder=5)
        groups = []
        for i in range(k):
            j = i
            while j + 1 < k and (vals[j + 1] - vals[i]) < cd:
                j += 1
            if j > i:
                groups.append((i, j))
        keep = [g for g in groups
                if not any(g != h and h[0] <= g[0] and g[1] <= h[1] for h in groups)]
        yb = ybot
        for a, b in keep:
            ax.plot([vals[a] - .045, vals[b] + .045], [yb, yb], "k-",
                    lw=3.4, solid_capstyle="round")
            yb -= 0.26
        ax.text((lo + hi) / 2, ybot - 0.85, "Average rank",
                ha="center", va="top", fontsize=10)
    plt.tight_layout(h_pad=3.0)
    savefig(name)


def fig_forest(cmp_clean, cmp_noisy):
    """Effect sizes with bootstrap confidence intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, tab, title in [(axes[0], cmp_clean, "Clean"),
                           (axes[1], cmp_noisy, r"Noisy, $\sigma=0.1$")]:
        t = tab[~tab.Baseline.str.contains("head-to-head")].copy()
        t["lab"] = t.Reference + " vs " + t.Baseline
        t = t.sort_values(["Reference", "Baseline"], ascending=[True, False])
        ypos = np.arange(len(t))
        colors = [C_GREEN if s != "n.s." else C_GREY for s in t.Sig_holm]
        ax.errorbar(t.Mean_Diff, ypos,
                    xerr=[t.Mean_Diff - t.CI_Low, t.CI_High - t.Mean_Diff],
                    fmt="o", ms=6, lw=1.4, capsize=3, ecolor=C_GREY,
                    mfc="none", mec="none", zorder=2)
        ax.scatter(t.Mean_Diff, ypos, c=colors, s=55, zorder=3,
                   edgecolors="black", linewidths=.5)
        ax.axvline(0, color="black", ls=":", lw=1.0)
        ax.set_yticks(ypos)
        ax.set_yticklabels(t.lab, fontsize=8.5)
        ax.set_xlabel("Mean accuracy difference (95% bootstrap CI)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="x", alpha=.3, ls=":")
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[
        Line2D([], [], marker="o", ls="", mfc=C_GREEN, mec="k",
               label="significant after Holm"),
        Line2D([], [], marker="o", ls="", mfc=C_GREY, mec="k",
               label="not significant")], fontsize=8.5, loc="lower right")
    plt.tight_layout()
    savefig("EffectSizes_Forest_P2")


def fig_protocol_compare(perf):
    """Original vs matched-k. Directly answers the tuning-asymmetry objection."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, noise, title in [(axes[0], 0.0, "Clean"),
                             (axes[1], 0.1, r"Noisy, $\sigma=0.1$")]:
        sub = perf[perf.Noise == noise]
        g = sub.groupby(["Protocol", "Model"])["Accuracy"].mean().unstack("Protocol")
        order = [m for m in MODEL_ORDER if m in g.index]
        g = g.loc[order]
        x, w = np.arange(len(order)), 0.38
        ax.bar(x - w / 2, g.get("original", pd.Series(dtype=float)), w,
               label="original (baselines at $k=5$)", color=C_BLUE,
               edgecolor="k", lw=.4)
        ax.bar(x + w / 2, g.get("matched-k", pd.Series(dtype=float)), w,
               label="matched-$k$ (all methods tuned)", color=C_RED,
               edgecolor="k", lw=.4)
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=42, ha="right", fontsize=8.5)
        ax.set_ylabel("Mean accuracy")
        ax.set_title(title, fontsize=11, fontweight="bold")
        lo = float(np.nanmin(g.values)) - 0.02
        ax.set_ylim(max(0, lo), float(np.nanmax(g.values)) + 0.01)
        ax.grid(True, axis="y", alpha=.3, ls=":")
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    savefig("Protocol_Comparison_P1_P2")


def fig_seed_stability(perf):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, noise, title in [(axes[0], 0.0, "Clean"),
                             (axes[1], 0.1, r"Noisy, $\sigma=0.1$")]:
        sub = perf[(perf.Noise == noise) & (perf.Protocol == "matched-k")]
        per = sub.groupby(["Model", "Seed"])["Accuracy"].mean().reset_index()
        order = [m for m in MODEL_ORDER if m in per.Model.unique()]
        data = [per[per.Model == m]["Accuracy"].values for m in order]
        bp = ax.boxplot(data, patch_artist=True, widths=.55)
        for patch, m in zip(bp["boxes"], order):
            patch.set_facecolor(C_RED if m.startswith("LCKNN") else C_BLUE)
            patch.set_alpha(.65)
        for med in bp["medians"]:
            med.set_color("black")
        ax.set_xticklabels(order, rotation=42, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=.3, ls=":")
    axes[0].set_ylabel(f"Mean accuracy per seed ({len(SEEDS)} seeds)")
    plt.tight_layout()
    savefig("Seed_Stability_P2")


def fig_noise_sweep(df):
    if df is None or df.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5.6))
    g = df.groupby(["Model", "Sigma"])["Accuracy"].agg(["mean", "std"]).reset_index()
    markers = dict(zip(SWEEP_METHODS, ["o", "s", "^", "v", "D", "P"]))
    for m in SWEEP_METHODS:
        s = g[g.Model == m]
        if s.empty:
            continue
        emph = m.startswith("LCKNN")
        ax.errorbar(s.Sigma, s["mean"], yerr=s["std"] / np.sqrt(len(SEEDS[:3])),
                    marker=markers.get(m, "o"), capsize=3,
                    lw=2.0 if emph else 1.2, ms=6 if emph else 4.5,
                    label=m, zorder=3 if emph else 2,
                    color=None if emph else C_GREY, alpha=1.0 if emph else .8)
    ax.set_xlabel(r"Gaussian noise standard deviation $\sigma$")
    ax.set_ylabel("Mean accuracy")
    ax.set_title("Degradation under increasing input noise",
                 fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=.3, ls=":")
    ax.legend(fontsize=9)
    plt.tight_layout()
    savefig("Noise_Sweep")


def fig_ablation(df):
    if df is None or df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    order = list(ABLATIONS.keys())
    for ax, noise, title in [(axes[0], 0.0, "Clean"),
                             (axes[1], 0.1, r"Noisy, $\sigma=0.1$")]:
        sub = df[df.Noise == noise]
        g = sub.groupby(["Components", "Variant"])["Accuracy"].mean().unstack("Variant")
        g = g.reindex(order)
        x, w = np.arange(len(order)), 0.38
        ax.bar(x - w / 2, g.get("LCKNN-F"), w, label="LCKNN-F",
               color=C_BLUE, edgecolor="k", lw=.4)
        ax.bar(x + w / 2, g.get("LCKNN-A"), w, label="LCKNN-A",
               color=C_RED, edgecolor="k", lw=.4)
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=38, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=.3, ls=":")
        vals = g.values.astype(float)
        ax.set_ylim(max(0, np.nanmin(vals) - .02), np.nanmax(vals) + .01)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Mean accuracy")
    plt.tight_layout()
    savefig("Component_Ablation")


def fig_scalability(df):
    if df is None or df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, col, title, ylab in [
            (axes[0], "Train", "Training / index construction", "Time (s)"),
            (axes[1], "Pred_per_query", "Prediction, per query", "Time per query (s)")]:
        for m in MODEL_ORDER:
            s = df[df.Model == m]
            if s.empty:
                continue
            emph = m.startswith("LCKNN")
            ax.plot(s.n, s[col], marker="o", ms=5 if emph else 4,
                    lw=2.0 if emph else 1.1, label=m,
                    color=None if emph else C_GREY, alpha=1.0 if emph else .85)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training set size $n$")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, which="both", alpha=.3, ls=":")
    axes[1].legend(fontsize=8, ncol=2)
    plt.tight_layout()
    savefig("Scalability")


def fig_sensitivity(df):
    if df is None or df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, noise, title in [(axes[0], 0.0, "Clean"),
                             (axes[1], 0.1, r"Noisy ($\sigma=0.1$)")]:
        sub = df[df.Noise == noise]
        for variant, col, mk in (("LCKNN-F", C_BLUE, "o"), ("LCKNN-A", C_RED, "s")):
            s = (sub[sub.Variant == variant].groupby("k")["Accuracy"]
                 .agg(["mean", "std"]).reset_index())
            ax.errorbar(s.k, s["mean"], yerr=s["std"], marker=mk, capsize=4,
                        color=col, lw=1.6, label=variant)
        ax.set_xlabel("$k$ (neighbourhood size)")
        ax.set_xticks(K_CANDIDATES)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=.3, ls=":")
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Accuracy")
    plt.tight_layout()
    savefig("Sensitivity_k")


def fig_label_noise(df):
    """Accuracy under label corruption, and the advantage over the plain vote."""
    if df is None or df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    g = df.groupby(["Model", "FlipRate"])["Accuracy"].agg(["mean", "std"]).reset_index()
    for m in MODEL_ORDER:
        s = g[g.Model == m]
        if s.empty:
            continue
        emph = m.startswith("LCKNN")
        axes[0].errorbar(s.FlipRate * 100, s["mean"],
                         yerr=None,
                         marker="o", capsize=3, lw=2.0 if emph else 1.1,
                         ms=6 if emph else 4, label=m,
                         color=None if emph else C_GREY, alpha=1.0 if emph else .8)
    axes[0].set_xlabel("Training labels corrupted (%)")
    axes[0].set_ylabel("Mean accuracy")
    axes[0].set_title("Absolute accuracy under label noise",
                      fontsize=11, fontweight="bold")
    axes[0].grid(True, alpha=.3, ls=":")
    axes[0].legend(fontsize=8, ncol=2)

    piv = g.pivot(index="FlipRate", columns="Model", values="mean")
    if "KNN" in piv.columns:
        for m in MODEL_ORDER:
            if m == "KNN" or m not in piv.columns:
                continue
            emph = m.startswith("LCKNN")
            axes[1].plot(piv.index * 100, piv[m] - piv["KNN"], marker="o",
                         lw=2.0 if emph else 1.1, ms=6 if emph else 4, label=m,
                         color=None if emph else C_GREY, alpha=1.0 if emph else .8)
    axes[1].axhline(0, color="black", ls=":", lw=1)
    axes[1].set_xlabel("Training labels corrupted (%)")
    axes[1].set_ylabel("Accuracy advantage over classical $k$-NN")
    axes[1].set_title("Advantage over $k$-NN", fontsize=11, fontweight="bold")
    axes[1].grid(True, alpha=.3, ls=":")
    axes[1].legend(fontsize=8, ncol=2)
    plt.tight_layout()
    savefig("Label_Noise")


def fig_clipping(df):
    """Capped against uncapped weights; * marks datasets with repeated points."""
    if df is None or df.empty:
        return
    g = (df.groupby(["Dataset", "Variant", "Setting"])["Accuracy"].mean()
         .unstack("Setting").reset_index())
    dup = df.groupby("Dataset")["N_Duplicates"].max()
    if "capped" not in g.columns or "uncapped" not in g.columns:
        return
    g["delta"] = g["capped"] - g["uncapped"]
    g["dup"] = g.Dataset.map(dup).fillna(0)
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for variant, col, off in (("LCKNN-F", C_BLUE, -0.19), ("LCKNN-A", C_RED, 0.19)):
        s = g[g.Variant == variant].sort_values("Dataset")
        x = np.arange(len(s))
        ax.bar(x + off, s.delta, 0.36, label=variant, color=col,
               edgecolor="k", lw=.4)
    s0 = g[g.Variant == "LCKNN-F"].sort_values("Dataset")
    ax.set_xticks(np.arange(len(s0)))
    ax.set_xticklabels([f"{d}{'*' if v > 0 else ''}"
                        for d, v in zip(s0.Dataset, s0.dup)],
                       rotation=45, ha="right", fontsize=8)
    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("Accuracy change from capping")
    ax.set_title(f"Effect of the weight cap ($\\kappa={KAPPA:g}$). "
                 f"* marks datasets containing duplicate points.",
                 fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=.3, ls=":")
    ax.legend(fontsize=9)
    plt.tight_layout()
    savefig("Weight_Cap")


def fig_unit_of_analysis(fold_tab, ds_tab, cond):
    """Fold-level against dataset-level results, side by side."""
    if fold_tab is None or ds_tab is None or fold_tab.empty or ds_tab.empty:
        return
    f = fold_tab[~fold_tab.Baseline.str.contains("head-to-head")].copy()
    d = ds_tab.copy()
    key = ["Reference", "Baseline"]
    merged = f[key + ["Mean_Diff", "p_holm"]].merge(
        d[key + ["Mean_Diff", "p_holm"]], on=key, suffixes=("_fold", "_ds"))
    if merged.empty:
        return
    merged["lab"] = merged.Reference + " vs " + merged.Baseline
    y = np.arange(len(merged))
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.scatter(merged.Mean_Diff_fold, y - .12, s=55, color=C_BLUE,
               edgecolors="k", lw=.5, label="fold-level ($n=160$ per seed)")
    ax.scatter(merged.Mean_Diff_ds, y + .12, s=55, color=C_RED,
               edgecolors="k", lw=.5, label="dataset-level ($n=16$)")
    for i, r in merged.iterrows():
        ax.text(max(r.Mean_Diff_fold, r.Mean_Diff_ds) + 0.0006, i,
                f"{stars(r.p_holm_fold)} / {stars(r.p_holm_ds)}",
                va="center", fontsize=7.5)
    ax.axvline(0, color="black", ls=":", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(merged.lab, fontsize=8.5)
    ax.set_xlabel("Mean accuracy difference")
    ax.set_title(f"Unit of analysis, {cond} condition "
                 f"(significance: fold / dataset)",
                 fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", alpha=.3, ls=":")
    ax.legend(fontsize=8.5, loc="lower right")
    plt.tight_layout()
    savefig(f"Unit_of_Analysis_P2_{cond}")


def fig_runtime(rt, protocol="matched-k"):
    """Time per outer fold. Under P2 (matched-k) every method includes the
    same inner search over k, which makes the times comparable."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, noise, title in [(axes[0], 0.0, "Clean"),
                             (axes[1], 0.1, r"Noisy, $\sigma=0.1$")]:
        sub = rt[(rt.Noise == noise) & (rt.Protocol == protocol)]
        g = sub.groupby("Model")[["Train", "Pred", "Total"]].mean()
        order = [m for m in MODEL_ORDER if m in g.index]
        g = g.loc[order]
        x, w = np.arange(len(order)), .27
        ax.bar(x - w, g.Train, w, label="Training", color=C_BLUE, edgecolor="k", lw=.4)
        ax.bar(x, g.Pred, w, label="Prediction", color=C_RED, edgecolor="k", lw=.4)
        ax.bar(x + w, g.Total, w, label="Total", color=C_GREEN, edgecolor="k", lw=.4)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=42, ha="right", fontsize=8.5)
        ax.set_ylabel("Time (s, log scale)")
        ax.set_title(f"Runtime — {title}", fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=.3, ls=":")
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    savefig("Runtime_P2" if protocol == "matched-k" else "Runtime_P1")


def fig_components(comp):
    if comp is None or comp.empty:
        return
    agg = comp.groupby(["Dataset", "Noise"])[["c_norm", "o_norm", "d_norm"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
    for ax, noise, title in [(axes[0], 0.0, "Clean"),
                             (axes[1], 0.1, r"Noisy $\sigma=0.1$")]:
        s = agg[agg.Noise == noise].sort_values("Dataset")
        x, w = np.arange(len(s)), .27
        ax.bar(x - w, s.c_norm, w, label="Credibility", color=C_BLUE, edgecolor="k", lw=.4)
        ax.bar(x, s.o_norm, w, label="Overlap", color=C_RED, edgecolor="k", lw=.4)
        ax.bar(x + w, s.d_norm, w, label="Distance", color=C_GREEN, edgecolor="k", lw=.4)
        ax.set_xticks(x)
        ax.set_xticklabels(s.Dataset, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Normalised contribution")
        ax.set_title(f"LCKNN-A component contribution — {title}",
                     fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=.3, ls=":")
        ax.legend(fontsize=9)
    plt.tight_layout()
    savefig("Exponents_LCKNN_A")


# =============================================================================
#  LATEX
# =============================================================================

def esc(s):
    return str(s).replace("_", r"\_").replace("&", r"\&")


def tex_comparison(tab, caption, label):
    t = tab[~tab.Baseline.str.contains("head-to-head")]
    head = tab[tab.Baseline.str.contains("head-to-head")]
    o = ["\\begin{table}[htbp]", "\\centering\\scriptsize",
         f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         "\\begin{tabular}{llrrrrrl}", "\\toprule",
         "Reference & Baseline & W/T/L & Diff. & 95\\% CI & $\\delta$ & "
         "$p_{\\mathrm{Holm}}$ & \\\\", "\\midrule"]
    for _, r in t.iterrows():
        o.append(f"{esc(r.Reference)} & {esc(r.Baseline)} & "
                 f"{int(r.Wins)}/{int(r.Ties)}/{int(r.Losses)} & "
                 f"{r.Mean_Diff:+.4f} & "
                 f"[{r.CI_Low:+.4f}, {r.CI_High:+.4f}] & "
                 f"{r.Cliffs_Delta:+.3f} & {r.p_holm:.4f} & {r.Sig_holm} \\\\")
    if len(head):
        r = head.iloc[0]
        o += ["\\midrule",
              "\\multicolumn{8}{l}{\\textit{Head-to-head, unadjusted:}} \\\\",
              f"{esc(r.Reference)} & {esc(r.Baseline)} & "
              f"{int(r.Wins)}/{int(r.Ties)}/{int(r.Losses)} & "
              f"{r.Mean_Diff:+.4f} & [{r.CI_Low:+.4f}, {r.CI_High:+.4f}] & "
              f"{r.Cliffs_Delta:+.3f} & -- & {r.Sig_raw} \\\\"]
    o += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(o)


def tex_summary(df, metric, noise, protocol, caption, label):
    sub = df[(df.Noise == noise) & (df.Protocol == protocol)]
    piv = sub.groupby(["Dataset", "Model"])[metric].agg(["mean", "std"])
    means = piv["mean"].unstack("Model")
    stds = piv["std"].unstack("Model")
    cols = [m for m in MODEL_ORDER if m in means.columns]
    means, stds = means[cols], stds[cols]
    best = means.idxmax(axis=1)
    o = ["\\begin{sidewaystable}[htbp]", "\\centering\\tiny",
         f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         "\\begin{tabular*}{\\textheight}{@{\\extracolsep\\fill}l" + "c" * len(cols) + "}",
         "\\toprule",
         "Dataset & " + " & ".join(esc(c) for c in cols) + " \\\\", "\\midrule"]
    for d in means.index:
        cells = []
        for c in cols:
            v = f"{means.loc[d, c]:.4f}$\\pm${stds.loc[d, c]:.4f}"
            if c == best[d]:
                v = "\\textbf{" + v + "}"
            cells.append(v)
        o.append(esc(d) + " & " + " & ".join(cells) + " \\\\")
    o += ["\\midrule",
          "Mean & " + " & ".join(f"{means[c].mean():.4f}" for c in cols) + " \\\\",
          "\\botrule", "\\end{tabular*}", "\\end{sidewaystable}", ""]
    return "\n".join(o)


# =============================================================================
#  MAIN
# =============================================================================


# =============================================================================
#  STAGE — prediction-level records
#  Every test prediction of one partition (seed RECORD_SEED, P2 settings),
#  with each neighbour's distance, credibility, overlap, raw and capped
#  weight. Run on clean labels and with RECORD_FLIP of the training labels
#  corrupted exactly as in the label-noise stage, so the corrupted
#  neighbours are known.
# =============================================================================

def _explain_capped_and_raw(model, Xte):
    inner = model.model_
    capped = inner.explain(Xte)
    keep = inner.cap
    inner.cap = None
    try:
        raw = inner.explain(Xte)
    finally:
        inner.cap = keep
    return capped, raw


def run_records(datasets):
    ck = load_ckpt("records")
    if ck is not None:
        log("prediction records: loaded from checkpoint")
        return ck["per_sample"], ck["neighbours"]
    seed = RECORD_SEED
    sumrows, nbrrows = [], []
    conditions = ("clean", f"flip{int(round(RECORD_FLIP * 100))}")
    for cond in conditions:
        for dname, (X, y) in datasets.items():
            rng = np.random.default_rng(seed)
            skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                  random_state=seed)
            for fold, (tr, te) in enumerate(skf.split(X, y)):
                Xtr, Xte = X[tr].copy(), X[te].copy()
                ytr, yte = y[tr].copy(), y[te]
                flipped = np.zeros(len(ytr), bool)
                if cond != "clean":
                    ytr_new, _ = flip_labels(ytr, RECORD_FLIP, rng)
                    flipped = ytr_new != ytr
                    ytr = ytr_new
                Xtr, Xte = prepare_fold(Xtr, Xte, 0.0, rng)
                mk = {
                    "KNN": AdaptiveK(
                        lambda k: KNeighborsClassifier(n_neighbors=k), seed),
                    "Distance-KNN": AdaptiveK(
                        lambda k: DistanceKNN(k=k, gamma=1.0), seed),
                    "LCKNN-F": AdaptiveK(
                        lambda k: LCKNNFixed(k=k, cap=_CAP), seed),
                    "LCKNN-A": AdaptiveK(
                        lambda k: LCKNN(k=k, cap=_CAP), seed),
                }
                pred = {}
                for name, m in mk.items():
                    m.fit(Xtr, ytr)
                    pred[name] = m.predict(Xte)
                exF, rawF = _explain_capped_and_raw(mk["LCKNN-F"], Xte)
                exA, rawA = _explain_capped_and_raw(mk["LCKNN-A"], Xte)

                for j in range(len(te)):
                    row = dict(Condition=cond, Dataset=dname, Fold=fold,
                               Sample=int(te[j]), y_true=int(yte[j]))
                    for name in mk:
                        row[f"{name}_pred"] = int(pred[name][j])
                        row[f"{name}_k"] = int(mk[name].k_)
                    for tag, ex in (("F", exF[j]), ("A", exA[j])):
                        labs = ex["labels"]
                        u, c = np.unique(labs, return_counts=True)
                        row[f"{tag}_majority_same_nbhd"] = int(u[np.argmax(c)])
                        tot = ex["weights"].sum()
                        sc = sorted(((ex["weights"][labs == l].sum(), l)
                                     for l in u), reverse=True)
                        row[f"{tag}_margin"] = float(
                            (sc[0][0] - (sc[1][0] if len(sc) > 1 else 0)) / tot)
                        row[f"{tag}_n_flipped_nbrs"] = int(
                            flipped[ex["neighbours"]].sum())
                    row["A_g_c"], row["A_g_o"], row["A_g_d"] = (
                        exA[j]["g_c"], exA[j]["g_o"], exA[j]["g_d"])
                    sumrows.append(row)

                    preds = {row[f"{n}_pred"] for n in mk}
                    if (len(preds) == 1 and row["F_n_flipped_nbrs"] == 0
                            and row["A_n_flipped_nbrs"] == 0):
                        continue      # every method agrees: no detail kept
                    for tag, ex, raw in (("LCKNN-F", exF[j], rawF[j]),
                                         ("LCKNN-A", exA[j], rawA[j])):
                        tot = ex["weights"].sum()
                        for r in range(len(ex["neighbours"])):
                            ni = ex["neighbours"][r]
                            nbrrows.append(dict(
                                Condition=cond, Dataset=dname, Fold=fold,
                                Sample=int(te[j]), Variant=tag, Rank=r + 1,
                                Neighbour=int(tr[ni]),
                                Label=int(ex["labels"][r]),
                                Flipped=bool(flipped[ni]),
                                Distance=float(ex["distances"][r]),
                                Credibility=float(ex["credibility"][r]),
                                Overlap=float(ex["overlap"][r]),
                                Weight_raw=float(raw["weights"][r]),
                                Weight=float(ex["weights"][r]),
                                Share=float(ex["weights"][r] / tot),
                                g_c=ex["g_c"], g_o=ex["g_o"], g_d=ex["g_d"]))
            log(f"records | {cond:<6} | {dname}", 1)
    per_sample, neighbours = pd.DataFrame(sumrows), pd.DataFrame(nbrrows)
    save_ckpt("records", dict(per_sample=per_sample, neighbours=neighbours))
    return per_sample, neighbours


# =============================================================================
#  MAIN
# =============================================================================

def main():
    t_start = time.time()
    banner("LCKNN EXPERIMENT PIPELINE")
    log(f"mode        : {'SMOKE' if QUICK else 'FULL'}")
    log(f"seeds       : {SEEDS}")
    log(f"metric-learn: {'available' if HAS_ML else 'NOT INSTALLED (LMNN/NCA skipped)'}")
    log(f"output      : {OUT}/")

    banner("LOADING DATASETS")
    datasets = load_datasets()
    log(f"{len(datasets)} datasets: {sorted(datasets)}")
    if not QUICK:
        # The sixteen analysis datasets are required. Statlog is not, because
        # it contributes only a diagnostics table.
        n_analysis = sum(1 for k in datasets if "statlog" not in k.lower())
        if n_analysis != 16:
            log("")
            log("!" * 68)
            log(f"!!  {n_analysis} analysis datasets loaded, expected 16.")
            log(f"!!  Loaded: {sorted(datasets)}")
            log("!!  Results would not be comparable with the paper.")
            log("!!  Check Kaggle credentials and the UCI loaders. Aborting.")
            log("!" * 68)
            sys.exit(1)
        if TRY_STATLOG and n_analysis == len(datasets):
            log("")
            log("note: Statlog could not be retrieved. The run continues; "
                "only its")
            log("      diagnostics table will be missing from the workbook.")
        if not HAS_ML:
            log("")
            log("!" * 68)
            log("!!  metric-learn unavailable: LMNN and NCA would be skipped.")
            log("!!  Only 6 of 8 methods would run. Aborting.")
            log("!" * 68)
            sys.exit(1)

    # Statlog goes through the core stage so its diagnostics can be
    # reported, and is excluded from every analysis.
    datasets_all = dict(datasets)
    datasets = {k: v for k, v in datasets_all.items()
                if "statlog" not in k.lower()}
    if len(datasets_all) != len(datasets):
        log(f"Statlog retained for diagnostics only; "
            f"{len(datasets)} datasets enter the analysis")

    def _analysis_only(df):
        """Drop Statlog from anything carrying a Dataset column."""
        if df is None or not hasattr(df, "columns") or "Dataset" not in df.columns:
            return df
        return df[~df.Dataset.astype(str).str.lower()
                  .str.contains("statlog", na=False)].copy()

    meta = pd.DataFrame([
        dict(Dataset=n, n=X.shape[0], p=X.shape[1],
             Classes=len(np.unique(y)),
             Minority_pct=100 * np.bincount(y)[np.bincount(y) > 0].min() / len(y))
        for n, (X, y) in datasets.items()]).sort_values("Dataset")

    # ---------------------------------------------------------------- core
    perf = runtime = comp = ksel = None
    statlog_diag = None
    if RUN["core"]:
        banner("STAGE 1  CORE EXPERIMENT  (protocols P1 and P2, all seeds)")
        perf, runtime, comp, ksel = run_core(datasets_all)
        log(f"{len(perf):,} fold-level records (all retrieved datasets)")
        # Statlog diagnostics, clean data only (both protocols, all seeds)
        st = perf[perf.Dataset.astype(str).str.lower()
                  .str.contains("statlog", na=False) & (perf.Noise == 0)]
        if not st.empty:
            statlog_diag = pd.DataFrame([
                dict(Model=m,
                     N_Folds=int((st.Model == m).sum()),
                     Failed=int(st.loc[st.Model == m, "Accuracy"].isna().sum()),
                     Failure_pct=round(
                         100 * st.loc[st.Model == m, "Accuracy"].isna().mean(), 1),
                     Mean_Accuracy=round(
                         st.loc[st.Model == m, "Accuracy"].mean(), 4))
                for m in MODEL_ORDER if (st.Model == m).any()])
        perf = _analysis_only(perf)
        runtime = _analysis_only(runtime)
        comp = _analysis_only(comp)
        ksel = _analysis_only(ksel)
        log(f"{len(perf):,} fold-level records enter the analysis")

    # ------------------------------------------------------------ analyses
    banner("STAGE 2  STATISTICAL ANALYSIS")
    tables, ds_tables, fried = {}, {}, {}
    if perf is not None:
        for proto in ("original", "matched-k"):
            sub = perf[perf.Protocol == proto]
            for metric in ("Accuracy", "MacroF1", "BalancedAcc"):
                for noise in NOISE_MAIN:
                    tables[f"{proto}|{metric}|{noise}"] = comparison_table(
                        sub, noise, metric)
            for noise in NOISE_MAIN:
                ds_tables[f"{proto}|{noise}"] = dataset_level_table(
                    perf, noise, "Accuracy", protocol=proto)
                fried[f"{proto}|{noise}"] = friedman_block(sub, noise)
        log("\nDataset-level comparisons (n = datasets), P2:")
        for noise in NOISE_MAIN:
            t = ds_tables[f"matched-k|{noise}"]
            for _, r in t.iterrows():
                if r.Baseline in ("KNN", "VW-KNN", "Distance-KNN"):
                    log(f"sigma={noise}  {r.Reference} vs {r.Baseline}: "
                        f"diff={r.Mean_Diff:+.4f}  p_holm={r.p_holm:.4f} "
                        f"{r.Sig_holm}", 1)

    # --------------------------------------------------------- other stages
    noise_df = ablate_df = scale_df = sens_df = None
    label_df = clip_df = None
    rec_samples = rec_nbrs = None
    if RUN["label_noise"]:
        banner("STAGE 3  LABEL NOISE")
        label_df = run_label_noise(datasets)
    if RUN["clipping"]:
        banner("STAGE 4  WEIGHT CAP")
        clip_df = run_clipping(datasets)
    if RUN["noise_sweep"]:
        banner("STAGE 5  FEATURE-NOISE SWEEP")
        noise_df = run_noise_sweep(datasets)
    if RUN["ablation"]:
        banner("STAGE 6  COMPONENT ABLATION")
        ablate_df = run_ablation(datasets)
    if RUN["scalability"]:
        banner("STAGE 7  SCALABILITY")
        scale_df = run_scalability()
    if RUN["sensitivity"]:
        banner("STAGE 8  SENSITIVITY TO k")
        sens_df = run_sensitivity(datasets)
    gamma_df = perf_tuned = None
    tuned_tables, tuned_ds_tables = {}, {}
    if RUN["gamma_tuning"]:
        banner("STAGE 9  JOINT (k, gamma) TUNING  (protocol P3)")
        gamma_df = run_gamma_tuning(datasets)
        perf_tuned = build_tuned_protocol(perf, gamma_df)
        if perf_tuned is not None:
            for noise in NOISE_MAIN:
                tag = "cl" if noise == 0 else "ns"
                tuned_tables[tag] = comparison_table(perf_tuned, noise, "Accuracy")
                tuned_ds_tables[tag] = dataset_level_table(
                    perf_tuned, noise, "Accuracy", protocol="tuned")
                fried[f"tuned|{noise}"] = friedman_block(perf_tuned, noise)
            log("\nP3 (every hyperparameter selected by inner CV), dataset level:")
            for noise in NOISE_MAIN:
                t = tuned_ds_tables.get("cl" if noise == 0 else "ns")
                for _, r in t.iterrows():
                    if r.Baseline in ("Distance-KNN", "Kernel-KNN", "VW-KNN"):
                        log(f"sigma={noise}  {r.Reference} vs {r.Baseline}: "
                            f"diff={r.Mean_Diff:+.4f}  p_holm={r.p_holm:.4f} "
                            f"{r.Sig_holm}", 1)
    if fried:
        log("\nFriedman:")
        for kk, fr in fried.items():
            if fr:
                log(f"{kk}: chi2={fr['chi2']:.3f}, df={fr['df']}, "
                    f"p={fr['p']:.4f}, n={fr['n']}, CD={fr['cd']:.3f}", 1)
    if RUN["records"]:
        banner("STAGE 10  PREDICTION-LEVEL RECORDS")
        rec_samples, rec_nbrs = run_records(datasets)
        log(f"{len(rec_samples):,} predictions, {len(rec_nbrs):,} neighbour rows")

    banner("STAGE 11  SINGLE-DATASET INFLUENCE")
    excl_tables = exclusion_tables(perf)
    log(f"{INFLUENTIAL_DATASET} removed; {len(excl_tables)} tables recomputed")

    # ------------------------------------------------------------- figures
    banner("STAGE 12  FIGURES")

    def safe(fn, *a, **kw):
        """A figure failure must never discard hours of completed computation.
        The numbers are already in the workbook."""
        try:
            fn(*a, **kw)
        except Exception as e:
            log(f"[FIGURE FAILED] {fn.__name__}: {type(e).__name__}: {e}", 1)

    if perf is not None:
        safe(fig_cd, fried.get("original|0.0"), fried.get("original|0.1"),
             "CD_P1")
        safe(fig_cd, fried.get("matched-k|0.0"), fried.get("matched-k|0.1"),
             "CD_P2")
        if fried.get("tuned|0.0"):
            safe(fig_cd, fried.get("tuned|0.0"), fried.get("tuned|0.1"), "CD_P3")
        safe(fig_forest, tables["matched-k|Accuracy|0.0"],
             tables["matched-k|Accuracy|0.1"])
        safe(fig_protocol_compare, perf)
        if len(SEEDS) > 1:
            safe(fig_seed_stability, perf)
        safe(fig_runtime, runtime)
        safe(fig_components, comp)
    safe(fig_noise_sweep, noise_df)
    safe(fig_ablation, ablate_df)
    safe(fig_scalability, scale_df)
    safe(fig_sensitivity, sens_df)
    safe(fig_label_noise, label_df)
    safe(fig_clipping, clip_df)
    if perf is not None:
        for noise, cond in ((0.0, "clean"), (0.1, "noisy")):
            safe(fig_unit_of_analysis,
                 tables.get(f"matched-k|Accuracy|{noise}"),
                 ds_tables.get(f"matched-k|{noise}"), cond)

    # ------------------------------------------------- prediction records
    if rec_samples is not None:
        rec_samples.to_csv(os.path.join(RECDIR, "records_per_prediction.csv.gz"),
                           index=False, compression="gzip")
        rec_nbrs.to_csv(os.path.join(RECDIR, "records_neighbours.csv.gz"),
                        index=False, compression="gzip")
        log(f"prediction records written to {RECDIR}/")

    # --------------------------------------------------------------- excel
    banner("STAGE 13  EXCEL WORKBOOK")
    xlsx = os.path.join(OUT, "LCKNN_Results.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        readme = pd.DataFrame([
            ("Generated", STAMP),
            ("Mode", "SMOKE" if QUICK else "FULL"),
            ("Seeds", str(SEEDS)),
            ("Datasets", len(datasets)),
            ("Folds", N_SPLITS),
            ("k candidates", str(K_CANDIDATES)),
            ("Bootstrap resamples", N_BOOTSTRAP),
            ("Feature noise", "added after standardisation"),
            ("", ""),
            ("PROTOCOLS", ""),
            ("original (P1)", "baselines at library defaults, k=5; LCKNN searches k"),
            ("matched-k (P2)", "every method searches k by inner CV"),
            ("tuned (P3)", "as P2, and Distance-KNN / Kernel-KNN also search gamma"),
            ("", ""),
            ("SHEET GUIDE", ""),
            ("Dataset_Metadata", "n, p, classes, minority share"),
            ("Foldwise_Raw", "every fold-level record, all metrics, P1 and P2"),
            ("Sum_*", "per-dataset mean and s.d., by protocol, metric, condition"),
            ("Cmp_*", "fold-level Wilcoxon + Holm + effect sizes + bootstrap CI"),
            ("DS_*", "dataset-level Wilcoxon + Holm (n = datasets)"),
            ("Friedman, Friedman_Ranks", "omnibus test and mean ranks, P1 to P3"),
            ("Selected_k*", "k chosen per fold and method"),
            ("Seed_Stability*", "per-seed means and their spread"),
            ("Runtime, Runtime_Raw", "training and prediction time"),
            ("Component_Contribution", "normalised adaptive exponents of LCKNN-A"),
            ("Tuned_*", "protocol P3: fold-level records, summaries, tests"),
            ("GammaTuning_*", "k and gamma chosen under P3"),
            ("LabelNoise*", "training labels corrupted at 5, 10 and 20%"),
            ("WeightCap*", "capped against uncapped weights"),
            ("Noise_Sweep*", "accuracy against feature-noise level"),
            ("Component_Ablation*", "all 8 on/off combinations of C, O, d"),
            ("Scalability", "wall-clock time against n"),
            ("Sensitivity_k*", "accuracy at each fixed k"),
            ("Statlog_Diagnostics", "excluded dataset, clean data"),
            ("Excl_*, ExclDS_*", "comparisons with the Disease dataset removed"),
            ("prediction_records/", "per-prediction and per-neighbour records (csv.gz)"),
        ], columns=["Item", "Detail"])
        readme.to_excel(w, sheet_name="README", index=False)
        meta.to_excel(w, sheet_name="Dataset_Metadata", index=False)

        if perf is not None:
            perf.to_excel(w, sheet_name="Foldwise_Raw", index=False)
            for proto in ("original", "matched-k"):
                for metric in ("Accuracy", "MacroF1", "BalancedAcc"):
                    for noise in NOISE_MAIN:
                        sub = perf[(perf.Protocol == proto) & (perf.Noise == noise)]
                        piv = (sub.groupby(["Dataset", "Model"])[metric]
                               .agg(["mean", "std", "count"]).round(4).reset_index())
                        nm = f"Sum_{proto[:4]}_{metric[:6]}_{'cl' if noise == 0 else 'ns'}"
                        piv.to_excel(w, sheet_name=nm[:31], index=False)
            for key, tab in tables.items():
                proto, metric, noise = key.split("|")
                nm = f"Cmp_{proto[:5]}_{metric[:6]}_{'cl' if float(noise) == 0 else 'ns'}"
                tab.round(6).to_excel(w, sheet_name=nm[:31], index=False)
            for key, tab in ds_tables.items():
                if tab is None or tab.empty:
                    continue
                proto, noise = key.split("|")
                nm = f"DS_{proto[:5]}_{'cl' if float(noise) == 0 else 'ns'}"
                tab.round(6).to_excel(w, sheet_name=nm[:31], index=False)
            fr_rows, rk_rows = [], []
            for kk, fr in fried.items():
                if not fr:
                    continue
                proto, noise = kk.split("|")
                fr_rows.append(dict(Protocol=proto, Noise=float(noise),
                                    Chi2=fr["chi2"], DF=fr["df"], p=fr["p"],
                                    n=fr["n"], k=fr["k"], CD=fr["cd"]))
                for m, r in fr["ranks"].items():
                    rk_rows.append(dict(Protocol=proto, Noise=float(noise),
                                        Model=m, Rank=r))
            if fr_rows:
                pd.DataFrame(fr_rows).to_excel(w, sheet_name="Friedman", index=False)
                pd.DataFrame(rk_rows).to_excel(w, sheet_name="Friedman_Ranks", index=False)
            if ksel is not None and not ksel.empty:
                ksel.to_excel(w, sheet_name="Selected_k", index=False)
                (ksel.groupby(["Protocol", "Noise", "Model", "Dataset"])["Selected_k"]
                 .agg(["mean", "median", "min", "max"]).round(2).reset_index()
                 .to_excel(w, sheet_name="Selected_k_Summary", index=False))
            if len(SEEDS) > 1:
                st = (perf.groupby(["Protocol", "Noise", "Model", "Seed"])["Accuracy"]
                      .mean().reset_index())
                st.to_excel(w, sheet_name="Seed_Stability", index=False)
                (st.groupby(["Protocol", "Noise", "Model"])["Accuracy"]
                 .agg(["mean", "std", "min", "max"]).round(5).reset_index()
                 .to_excel(w, sheet_name="Seed_Stability_Summary", index=False))
            if runtime is not None:
                (runtime.groupby(["Protocol", "Noise", "Model"])
                 [["Train", "Pred", "Total"]].mean().round(5).reset_index()
                 .to_excel(w, sheet_name="Runtime", index=False))
                runtime.to_excel(w, sheet_name="Runtime_Raw", index=False)
            if comp is not None and not comp.empty:
                (comp.groupby(["Dataset", "Noise"])[["c_norm", "o_norm", "d_norm"]]
                 .mean().round(4).reset_index()
                 .to_excel(w, sheet_name="Component_Contribution", index=False))
        if noise_df is not None and not noise_df.empty:
            noise_df.to_excel(w, sheet_name="Noise_Sweep_Raw", index=False)
            (noise_df.groupby(["Model", "Sigma"])["Accuracy"]
             .agg(["mean", "std"]).round(5).reset_index()
             .to_excel(w, sheet_name="Noise_Sweep", index=False))
        if ablate_df is not None and not ablate_df.empty:
            (ablate_df.groupby(["Variant", "Components", "Noise"])["Accuracy"]
             .agg(["mean", "std"]).round(5).reset_index()
             .to_excel(w, sheet_name="Component_Ablation", index=False))
            ablate_df.to_excel(w, sheet_name="Component_Ablation_Raw",
                               index=False)
        if scale_df is not None and not scale_df.empty:
            scale_df.round(6).to_excel(w, sheet_name="Scalability", index=False)
        if label_df is not None and not label_df.empty:
            label_df.to_excel(w, sheet_name="LabelNoise_Raw", index=False)
            (label_df.groupby(["Model", "FlipRate"])["Accuracy"]
             .agg(["mean", "std"]).round(5).reset_index()
             .to_excel(w, sheet_name="LabelNoise", index=False))
            (label_df.groupby(["Model", "FlipRate"])["MacroF1"]
             .agg(["mean", "std"]).round(5).reset_index()
             .to_excel(w, sheet_name="LabelNoise_MacroF1", index=False))
            for rate in sorted(label_df.FlipRate.unique()):
                if rate == 0:
                    continue
                sub = label_df[label_df.FlipRate == rate].copy()
                sub["Noise"] = 0.0
                t = comparison_table(sub, 0.0, "Accuracy")
                if not t.empty:
                    t.round(6).to_excel(
                        w, sheet_name=f"LabelNoise_Cmp_flip{int(round(rate*100))}"[:31],
                        index=False)
        if clip_df is not None and not clip_df.empty:
            clip_df.to_excel(w, sheet_name="WeightCap_Raw", index=False)
            (clip_df.groupby(["Variant", "Setting"])["Accuracy"]
             .agg(["mean", "std"]).round(5).reset_index()
             .to_excel(w, sheet_name="WeightCap", index=False))
            (clip_df.groupby(["Dataset", "Variant", "Setting"])["Accuracy"]
             .mean().round(5).reset_index()
             .to_excel(w, sheet_name="WeightCap_ByDataset", index=False))
        if sens_df is not None and not sens_df.empty:
            (sens_df.groupby(["Variant", "Noise", "k"])["Accuracy"]
             .agg(["mean", "std"]).round(5).reset_index()
             .to_excel(w, sheet_name="Sensitivity_k", index=False))
            sens_df.to_excel(w, sheet_name="Sensitivity_k_Raw", index=False)
        if statlog_diag is not None and not statlog_diag.empty:
            statlog_diag.to_excel(w, sheet_name="Statlog_Diagnostics",
                                  index=False)
        if gamma_df is not None and not gamma_df.empty:
            gamma_df.to_excel(w, sheet_name="GammaTuning_Raw", index=False)
            (gamma_df.groupby(["Model", "Noise"])[["Sel_k", "Sel_gamma"]]
             .agg(["median", "min", "max"]).round(4)
             .to_excel(w, sheet_name="GammaTuning_Selected"))
        if perf_tuned is not None and not perf_tuned.empty:
            perf_tuned.to_excel(w, sheet_name="Tuned_Foldwise_Raw", index=False)
            (perf_tuned.groupby(["Dataset", "Model", "Noise"])["Accuracy"]
             .agg(["mean", "std"]).round(5).reset_index()
             .to_excel(w, sheet_name="Tuned_Summary", index=False))
        for tag, t in tuned_tables.items():
            if t is not None and not t.empty:
                t.to_excel(w, sheet_name=f"Tuned_Cmp_{tag}", index=False)
        for tag, t in tuned_ds_tables.items():
            if t is not None and not t.empty:
                t.to_excel(w, sheet_name=f"Tuned_DS_{tag}", index=False)
        for name, t in excl_tables.items():
            if t is not None and not t.empty:
                t.to_excel(w, sheet_name=name[:31], index=False)
    log(f"workbook: {xlsx}")

    # --------------------------------------------------------------- latex
    banner("STAGE 14  LATEX TABLES")
    if perf is not None:
        for noise, tag in ((0.0, "clean"), (0.1, "noisy")):
            open(os.path.join(TEXDIR, f"Compare_P2_accuracy_{tag}.tex"), "w").write(
                tex_comparison(tables[f"matched-k|Accuracy|{noise}"],
                               f"Wilcoxon signed-rank tests under protocol P2, "
                               f"{tag} condition, pooled over {len(SEEDS)} "
                               f"seeds. Holm adjustment over the six baseline "
                               f"comparisons per variant. $\\delta$ is "
                               f"Cliff's delta.",
                               f"tab:p2_{tag}"))
            open(os.path.join(TEXDIR, f"Compare_P2_macroF1_{tag}.tex"), "w").write(
                tex_comparison(tables[f"matched-k|MacroF1|{noise}"],
                               f"Macro-$F_1$ comparisons under protocol P2, "
                               f"{tag} condition.",
                               f"tab:p2_macrof1_{tag}"))
            open(os.path.join(TEXDIR, f"Accuracy_P2_{tag}.tex"), "w").write(
                tex_summary(perf, "Accuracy", noise, "matched-k",
                            f"Accuracy under protocol P2, {tag} condition, "
                            f"pooled over {len(SEEDS)} seeds.",
                            f"tab:acc_p2_{tag}"))
        log(f"{len(os.listdir(TEXDIR))} LaTeX files")

    # ------------------------------------------------------------ manifest
    manifest = dict(
        generated=STAMP, mode="SMOKE" if QUICK else "FULL",
        seeds=SEEDS, n_datasets=len(datasets), datasets=sorted(datasets),
        n_splits=N_SPLITS, inner_splits=INNER_SPLITS,
        k_candidates=K_CANDIDATES, gamma_grid=GAMMA_GRID,
        noise_main=NOISE_MAIN, noise_sweep=NOISE_SWEEP,
        noise_added="after standardisation",
        scale_sizes=SCALE_SIZES, bootstrap=N_BOOTSTRAP,
        metric_learn_available=HAS_ML, sklearn_version=SKLEARN_VERSION,
        label_flip=LABEL_FLIP, label_seeds=LABEL_SEEDS,
        weight_cap=WEIGHT_CAP, kappa=KAPPA, try_statlog=TRY_STATLOG,
        record_seed=RECORD_SEED, record_flip=RECORD_FLIP,
        runtime_minutes=round((time.time() - t_start) / 60, 1),
        stages={k: v for k, v in RUN.items()},
    )
    with open(os.path.join(OUT, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # ------------------------------------------------- paper tables, figures
    # Built in a separate process, from the files just written, so that the
    # paper's outputs come from the results folder exactly as anyone else
    # would build them from it.
    banner("STAGE 15  PAPER TABLES AND FIGURES")
    builder = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "make_paper_results.py")
    if os.path.exists(builder):
        try:
            rc = subprocess.run([sys.executable, builder, OUT]).returncode
            log("paper outputs written to " + os.path.join(OUT, "paper")
                if rc == 0 else f"make_paper_results.py exited with {rc}")
        except Exception as e:
            log(f"paper outputs not built: {type(e).__name__}: {e}")

    # ----------------------------------------------------------------- zip
    banner("STAGE 16  PACKAGING")
    zname = f"LCKNN_results_{STAMP}"
    shutil.make_archive(zname, "zip", ".", OUT)
    size = os.path.getsize(zname + ".zip") / 1e6
    log(f"{zname}.zip  ({size:.1f} MB)")
    log(f"total runtime: {manifest['runtime_minutes']} minutes")
    log("")
    log("Tables and figures of the paper are in " + os.path.join(OUT, "paper"))
    log("Check the run against the numbers in the paper:")
    log(f"    python verify_results.py {OUT}")
    set_status(stage="DONE", detail="")
    banner("DONE")
    return zname + ".zip"


if __name__ == "__main__":
    _args = set(a.lower() for a in sys.argv[1:])
    if "--smoke" in _args:
        configure("smoke")
    elif "--full" in _args:
        configure("full")
    else:
        print("usage: python lcknn_experiments.py --smoke | --full")
        print("  --smoke  a few minutes: built-in datasets, one seed, small grids.")
        print("           Checks that every stage runs and the workbook is written.")
        print("  --full   the full run. Expect 14-22 hours on a laptop.")
        sys.exit(2)
    main()
