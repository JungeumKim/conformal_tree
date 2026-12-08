"""Measure how averaging tree seeds changes working-day and non-working-day coverage on bike.

For each of the 20 fixed splits, compute the group coverage of each tree. Compare
the variance across 100 trees with the variance across ten disjoint batches of ten.
The batch average integrates over the uniform voting threshold.

Run from the repository root:
    python -m benchmarks.bike_group_coverage_variance --data-dir PATH
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from conformal_tree import ConformalForest
from ._benchmark_data import load_dataset
from .compare_tree_forest import HERE, array_hash


def group_variances(covered, working_day):
    rows = []
    for flag, group in ((1, "working day"), (0, "non-working day")):
        rates = covered[:, working_day == flag].mean(axis=1)
        for size in (1, 10):
            batch_rates = rates.reshape(-1, size).mean(axis=1)
            rows.append(dict(group=group, trees=size, variance=batch_rates.var(ddof=1)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Directory containing bike_train.csv"
    )
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/output/bike_group_variance")
    )
    args = parser.parse_args()
    if not 1 <= args.repetitions <= 20:
        parser.error("the benchmark contains 20 splits")
    X, y = load_dataset("bike", args.data_dir, 0)
    working_day = pd.read_csv(
        args.data_dir / "bike_train.csv", usecols=["workingday"]
    ).workingday.to_numpy()
    rows = []
    with np.load(HERE / "tree_forest_inputs.npz", allow_pickle=False) as saved:
        for rep in range(args.repetitions):
            prefix = f"bike_{rep:03d}__"
            if str(saved[prefix + "feature_sha256"]) != array_hash(X) or str(
                saved[prefix + "response_sha256"]
            ) != array_hash(y):
                raise ValueError("The bike rows differ from those used for the saved splits")
            train, cal, test = (
                saved[prefix + name + "_indices"] for name in ("train", "calibration", "test")
            )
            seeds = saved[prefix + "seeds"]
            scores = saved[prefix + "calibration_scores"]
            tree_scores = scores + np.random.default_rng(seeds[4]).uniform(0, 1e-12, len(scores))
            domain = np.column_stack((X[train].min(0), X[train].max(0)))
            forest = ConformalForest(20, 28, 5, 100, 8, 0.05, int(seeds[5])).fit(
                X[cal], scores, domain, tree_scores
            )
            offsets = forest.predict_component_offsets(X[test], 0.1)
            covered = saved[prefix + "test_scores"] <= offsets
            rows.extend(
                dict(repetition=rep, **row) for row in group_variances(covered, working_day[test])
            )
            print(f"Finished split {rep+1}/{args.repetitions}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    trials = pd.DataFrame(rows)
    trials.to_csv(args.output / "trials.csv", index=False)
    variances = trials.groupby(["group", "trees"]).variance.mean().unstack()
    pd.DataFrame(
        {
            "single_sd_pp": 100 * np.sqrt(variances[1]),
            "ten_sd_pp": 100 * np.sqrt(variances[10]),
            "variance_ratio": variances[10] / variances[1],
        }
    ).to_csv(args.output / "summary.csv")


if __name__ == "__main__":
    main()
