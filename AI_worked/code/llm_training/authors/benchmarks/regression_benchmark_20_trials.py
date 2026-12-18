"""Compare four regression intervals on 20 paired splits and report standard errors.

The reported results used numpy 1.24.4, pandas 1.5.3 and scikit-learn 1.3.0.

Run from the repository root:
    python -m benchmarks.regression_benchmark_20_trials --data-dir PATH
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ._benchmark_data import DATASETS
from ._revision_regression import fit_model, tree_intervals, split_intervals, metrics
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from conformal_tree._utils.fast_dyadic import conformal_threshold as conformal_quantile

# (minimum leaf size, leaf cap) for the spread tree and the CQR tree.
BASELINES = {
    "s1-large": ((20, 4), (499, 4)),
    "s2-large": ((20, 2), (20, 2)),
    "bike": ((20, 32), (20, 512)),
    "bio": ((20, 32), (2858, 128)),
    "community": ((62, 4), (498, 256)),
    "concrete": ((20, 4), (20, 512)),
    "homes": ((20, 32), (20, 512)),
    "star": ((270, 2), (135, 8)),
}


class EmpiricalQuantileTree:
    def __init__(self, min_samples_leaf: int, max_leaf_nodes: int, random_state: int):
        self.tree = DecisionTreeRegressor(
            min_samples_leaf=min_samples_leaf,
            max_leaf_nodes=max_leaf_nodes,
            random_state=random_state,
        )
        self.leaf_responses = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EmpiricalQuantileTree":
        self.tree.fit(X, y)
        membership = self.tree.apply(X)
        self.leaf_responses = {
            int(leaf): np.sort(y[membership == leaf]) for leaf in np.unique(membership)
        }
        return self

    def predict(self, X: np.ndarray, quantiles: tuple[float, float]) -> np.ndarray:
        membership = self.tree.apply(X)
        result = np.empty((len(X), len(quantiles)), dtype=float)
        for leaf in np.unique(membership):
            mask = membership == leaf
            result[mask] = np.quantile(self.leaf_responses[int(leaf)], quantiles, method="linear")
        return result


def fit_locally_weighted_tree(
    X_auxiliary: np.ndarray,
    y_auxiliary: np.ndarray,
    auxiliary_predictions: np.ndarray,
    X_conformal: np.ndarray,
    y_conformal: np.ndarray,
    conformal_predictions: np.ndarray,
    X_test: np.ndarray,
    test_predictions: np.ndarray,
    alpha: float,
    min_samples_leaf: int,
    max_leaf_nodes: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    spread_model = DecisionTreeRegressor(
        min_samples_leaf=min_samples_leaf,
        max_leaf_nodes=max_leaf_nodes,
        random_state=random_state,
    )
    spread_model.fit(X_auxiliary, np.abs(y_auxiliary - auxiliary_predictions))
    conformal_spreads = np.maximum(spread_model.predict(X_conformal), 1e-8)
    scores = np.abs(y_conformal - conformal_predictions) / conformal_spreads
    offset = conformal_quantile(scores, alpha)
    test_spreads = np.maximum(spread_model.predict(X_test), 1e-8)
    return test_predictions - test_spreads * offset, test_predictions + test_spreads * offset


def fit_cqr_tree(
    X_auxiliary: np.ndarray,
    y_auxiliary: np.ndarray,
    X_conformal: np.ndarray,
    y_conformal: np.ndarray,
    X_test: np.ndarray,
    alpha: float,
    min_samples_leaf: int,
    max_leaf_nodes: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    model = EmpiricalQuantileTree(
        min_samples_leaf=min_samples_leaf,
        max_leaf_nodes=max_leaf_nodes,
        random_state=random_state,
    ).fit(X_auxiliary, y_auxiliary)
    quantiles = (alpha / 2.0, 1.0 - alpha / 2.0)
    calibration_bounds = model.predict(X_conformal, quantiles)
    scores = np.maximum(
        calibration_bounds[:, 0] - y_conformal,
        y_conformal - calibration_bounds[:, 1],
    )
    offset = conformal_quantile(scores, alpha)
    test_bounds = model.predict(X_test, quantiles)
    return test_bounds[:, 0] - offset, test_bounds[:, 1] + offset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="CQR benchmark datasets directory"
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--jobs", type=int, default=1, help="Workers for fitting the random forest")
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/output/regression_benchmark")
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in args.datasets:
        for rep in range(args.repetitions):
            trial = fit_model(dataset, args.data_dir, rep, args.seed, args.jobs)
            lo, hi = split_intervals(trial)
            width = hi - lo
            ct_lo, ct_hi, _ = tree_intervals(trial, DATASETS[dataset][1], 0.05)
            xa, xc, ya, yc, pa, pc = train_test_split(
                trial.X_cal,
                trial.y_cal,
                trial.pred_cal,
                train_size=0.5,
                random_state=trial.seeds[4],
            )
            spread_params, cqr_params = BASELINES[dataset]
            lw = fit_locally_weighted_tree(
                xa,
                ya,
                pa,
                xc,
                yc,
                pc,
                trial.X_test,
                trial.pred_test,
                0.1,
                *spread_params,
                trial.seeds[5],
            )
            cqr = fit_cqr_tree(xa, ya, xc, yc, trial.X_test, 0.1, *cqr_params, trial.seeds[6])
            for method, bounds in (
                ("split_conformal", (lo, hi)),
                ("conformal_tree", (ct_lo, ct_hi)),
                ("locally_weighted_tree", lw),
                ("cqr_tree", cqr),
            ):
                rows.append(
                    dict(
                        dataset=dataset,
                        repetition=rep,
                        method=method,
                        **metrics(*bounds, trial, width),
                    )
                )
        print(f"Finished {dataset}", flush=True)
    trials = pd.DataFrame(rows)
    trials.to_csv(args.output / "trials.csv", index=False)
    cols = ["coverage", "mean_width", "interval_score_loss", "proportion_better"]
    summary = trials.groupby(["dataset", "method"], sort=False)[cols].agg(["mean", "sem"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(args.output / "summary.csv")
    isl = trials.pivot(
        index=["dataset", "repetition"], columns="method", values="interval_score_loss"
    )
    differences = isl.drop(columns="conformal_tree").rsub(isl["conformal_tree"], axis=0)
    paired = differences.stack().rename("tree_minus_comparator").reset_index()
    paired.groupby(["dataset", "method"])["tree_minus_comparator"].agg(["mean", "sem"]).to_csv(
        args.output / "paired_isl.csv"
    )


if __name__ == "__main__":
    main()
