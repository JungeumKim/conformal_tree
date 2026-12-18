"""Data, black box, calibration subsets and tie jitter.

The black box, the train / calibration / test split and the scaling of y are the authors' benchmarks._revision_regression.fit_model, unchanged.
One convention for every experiment:
    n = "max"      the whole calibration set, in the authors' order
    n < max        the first n points of one random permutation per repetition (so smaller n are nested in larger n)
    test points    all of them, or the first n_test of one random permutation per repetition
    tie jitter     authors' perturb_ties with the authors' seed (trial.seeds[4]); used for fitting the tree only
"""
import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from . import ROOT
from benchmarks._benchmark_data import DATASETS, load_dataset          # authors
from benchmarks._revision_regression import fit_model                  # authors
from benchmarks._score_noise import perturb_ties                       # authors

LABEL = {k: v[0] for k, v in DATASETS.items()}          # "s1-large" -> "Data 1", ...
PAPER_K = {k: v[1] for k, v in DATASETS.items()}        # the paper's K per data set
SYNTHETIC = ("s1-large", "s2-large")
CLASSIFICATION = ("legislator", "skin")


@dataclass
class Cell:
    """One (data set, repetition, n): everything a method needs."""
    dataset: str
    rep: int
    n: int
    d: int
    Xc: np.ndarray          # calibration covariates (n, d)
    s: np.ndarray           # calibration scores |y - prediction|; used for the per-leaf quantile
    ts: np.ndarray          # scores used to fit the tree (s with tie jitter)
    dom: np.ndarray         # (d, 2) covariate range that fixes the dyadic midpoints
    yc: np.ndarray = None   # calibration responses and predictions (the 50:50 competitors refit on them)
    pc: np.ndarray = None
    Xt: np.ndarray = None   # test covariates, responses, predictions
    yt: np.ndarray = None
    pt: np.ndarray = None
    seeds: tuple = ()       # the authors' seed stream of this repetition
    defaults: dict = None   # tree settings that come with the data (classification rows only)


@lru_cache(maxsize=2)
def _trial(dataset, rep, seed, data_dir, extra):
    """Authors' fit_model, plus `extra` more calibration points for the synthetic data."""
    t = fit_model(dataset, data_dir, rep, seed, 1)
    Xc, yc, pc = t.X_cal, t.y_cal, t.pred_cal
    if extra and dataset in SYNTHETIC:
        # Refit the authors' black box with the same seeds (fit_model does not return it) and check it is the same model.
        X, y = load_dataset(dataset, data_dir, t.seeds[0])
        train, _ = train_test_split(np.arange(len(y)), train_size=0.3, random_state=t.seeds[1])
        scale = np.mean(np.abs(y[train]))
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, max_features="sqrt", random_state=t.seeds[3], n_jobs=1).fit(X[train], y[train] / scale)
        assert np.allclose(model.predict(t.X_cal), t.pred_cal), "refitted black box differs from the authors' fit"
        g = np.random.default_rng([seed, rep, list(DATASETS).index(dataset), 103])
        x = g.uniform(0, 10, extra)
        mu, sd = (3 * np.sin(4 / x + 0.2) + 1.5, x) if dataset == "s1-large" else (np.sin(x ** (-3)), 0.1)      # the authors' two generators
        y2 = g.normal(mu, sd) / scale
        Xc, yc, pc = np.vstack([Xc, x[:, None]]), np.concatenate([yc, y2]), np.concatenate([pc, model.predict(x[:, None])])
    return Xc, yc, pc, t.X_test, t.y_test, t.pred_test, np.ascontiguousarray(t.domain, dtype=float), t.seeds


def n_max(cfg, dataset, rep=0):
    return len(_trial(dataset, rep, cfg["seed"], str(ROOT / cfg["data_dir"]), cfg["synthetic_extra"])[1])


def cell(cfg, dataset, rep, n):
    """The calibration subset of size n ("max" = all) and the test points of one repetition.  Returns None when n exceeds the data."""
    if dataset in CLASSIFICATION:
        return classification_cell(cfg, dataset, rep)
    Xc, yc, pc, Xt, yt, pt, dom, seeds = _trial(dataset, rep, cfg["seed"], str(ROOT / cfg["data_dir"]), cfg["synthetic_extra"])
    N = len(yc)
    if n == "max" or n == N:
        ix = np.arange(N)
    elif n > N:
        return None
    else:
        ix = np.random.default_rng([cfg["seed"], rep, 101]).permutation(N)[:n]
    if cfg["n_test"] and len(yt) > cfg["n_test"]:
        it = np.sort(np.random.default_rng([cfg["seed"], rep, 102]).permutation(len(yt))[:cfg["n_test"]])
        Xt, yt, pt = Xt[it], yt[it], pt[it]
    Xs = np.ascontiguousarray(Xc[ix], dtype=float)
    s = np.abs(yc[ix] - pc[ix])
    ts = perturb_ties(s, np.random.default_rng(seeds[4])) if cfg["tie_jitter"] else s.copy()
    return Cell(dataset, rep, len(ix), Xs.shape[1], Xs, s, ts, dom, yc[ix], pc[ix], np.ascontiguousarray(Xt, dtype=float), yt, pt, seeds)


@lru_cache(maxsize=2)
def _classification(name):
    """Scores of the two classification examples, read from the files in the authors' repository."""
    base = ROOT / "benchmarks" / "real_selected_leaf_coverage"
    design = json.loads((base / "design.json").read_text())[name]
    if name == "legislator":
        a = np.load(base / "legislator_scores.npz")
        return -1 + (a["bins"].astype(float) + 0.5) / 32, a["scores"], design
    f = pd.read_csv(ROOT / "data" / "dermatology.data", header=None, na_values="?")
    age = f.iloc[:, 33].astype(float)
    f.iloc[:, 33] = age.fillna(age.mean())
    x = f.iloc[:, list(range(11)) + [33]].to_numpy(dtype=float)
    y = f.iloc[:, 34].to_numpy(dtype=int) - 1
    classes = ["psoriasis", "seboreic dermatitis", "lichen planus", "pityriasis rosea", "cronic dermatitis", "pityriasis rubra pilaris"]
    out = json.loads((ROOT / "data" / "dermdata.json").read_text())
    return x, 1 - np.array([float(r[classes[k]]) for r, k in zip(out, y)]), design


def classification_cell(cfg, name, rep):
    """A random calibration subset of the authors' size; score = 1 - probability of the true class.  No test set (stability only)."""
    x, s, design = _classification(name)
    g = np.random.default_rng(100 + rep)
    ix = g.choice(len(s), design["n"], replace=False)
    ts = perturb_ties(s[ix], g) if cfg["tie_jitter"] else s[ix].copy()
    X = np.ascontiguousarray(x[ix], dtype=float)
    return Cell(name, rep, len(ix), X.shape[1], X, s[ix], ts, np.array(design["bounds"], float),
                defaults=dict(m=design["m"], K=design["K"], max_depth=24))
