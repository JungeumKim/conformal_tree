"""Shared regression splits, fitted models and dyadic interval estimates."""
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from conformal_tree._utils.fast_dyadic import DyadicSummaryCache, conformal_threshold
from ._benchmark_data import DATASETS, load_dataset
from ._score_noise import perturb_ties


@dataclass
class Trial:
    X_cal: np.ndarray
    X_test: np.ndarray
    y_cal: np.ndarray
    y_test: np.ndarray
    pred_cal: np.ndarray
    pred_test: np.ndarray
    scores: np.ndarray
    domain: np.ndarray
    seeds: tuple


def fit_model(dataset, data_dir, rep, seed, jobs, prediction_jobs=1):
    stream = np.random.SeedSequence([seed, rep, list(DATASETS).index(dataset)])
    seeds = tuple(map(int, stream.generate_state(7, dtype=np.uint32)))
    X, y = load_dataset(dataset, data_dir, seeds[0])
    train, rest = train_test_split(np.arange(len(y)), train_size=0.3, random_state=seeds[1])
    cal, test = train_test_split(rest, test_size=0.2 / (0.5 + 0.2), random_state=seeds[2])
    y = y / np.mean(np.abs(y[train]))
    model = RandomForestRegressor(
        n_estimators=100,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=seeds[3],
        n_jobs=jobs,
    ).fit(X[train], y[train])
    model.n_jobs = prediction_jobs
    pred_cal = model.predict(X[cal])
    return Trial(
        X[cal],
        X[test],
        y[cal],
        y[test],
        pred_cal,
        model.predict(X[test]),
        np.abs(y[cal] - pred_cal),
        np.column_stack((X.min(0), X.max(0))),
        seeds,
    )


def tree_intervals(trial, cap, eta):
    scores = perturb_ties(trial.scores, np.random.default_rng(trial.seeds[4]))
    tree = DyadicSummaryCache(trial.X_cal, scores, trial.domain, 20, cap, 8, eta).fit()
    offsets = {
        leaf: conformal_threshold(trial.scores[tree.calibration_indices(leaf)], 0.1)
        for leaf in tree.leaves
    }
    radii = np.array([offsets[leaf] for leaf in tree.apply(trial.X_test)])
    return trial.pred_test - radii, trial.pred_test + radii, tree


def split_intervals(trial):
    offset = conformal_threshold(trial.scores, 0.1)
    return trial.pred_test - offset, trial.pred_test + offset


def metrics(lower, upper, trial, split_width):
    width = upper - lower
    loss = (
        width + 20 * np.maximum(lower - trial.y_test, 0) + 20 * np.maximum(trial.y_test - upper, 0)
    )
    return dict(
        coverage=np.mean((lower <= trial.y_test) & (trial.y_test <= upper)),
        mean_width=width.mean(),
        interval_score_loss=loss.mean(),
        proportion_better=np.mean(width <= split_width),
    )
