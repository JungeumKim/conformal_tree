"""Compare minimum improvement thresholds on five paired regression splits.

The reported runs used numpy 1.24.4, pandas 1.5.3 and scikit-learn 1.3.0.
Use the archived trial CSV to reconstruct the published entries exactly.
Use --jobs 1 for a fixed prediction order.

Run from the repository root:
    python -m benchmarks.improvement_threshold_sensitivity --data-dir PATH
    python -m benchmarks.improvement_threshold_sensitivity --trials paired_trials.csv
"""
import argparse
from pathlib import Path

import pandas as pd
from ._benchmark_data import DATASETS
from ._revision_regression import fit_model, tree_intervals, split_intervals, metrics


def run_trials(args):
    rows = []
    for dataset in args.datasets:
        for rep in range(args.repetitions):
            trial = fit_model(
                dataset, args.data_dir, rep, args.seed, args.jobs, prediction_jobs=args.jobs
            )
            lo, hi = split_intervals(trial)
            width = hi - lo
            for eta in (0, 0.025, 0.05, 0.1):
                lo, hi, tree = tree_intervals(trial, DATASETS[dataset][1], eta)
                rows.append(
                    dict(
                        dataset=dataset,
                        repetition=rep,
                        eta=eta,
                        realized_leaves=tree.n_leaves,
                        realized_depth=tree.depth,
                        **metrics(lo, hi, trial, width),
                    )
                )
        print(f"Finished {dataset}", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path, help="CQR benchmark datasets directory")
    source.add_argument("--trials", type=Path, help="Summarize a saved trial CSV without refitting")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument(
        "--jobs", type=int, default=-1, help="Workers for forest fitting and prediction"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/output/improvement_threshold")
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.trials is None:
        trials = run_trials(args)
        trials.to_csv(args.output / "trials.csv", index=False)
    else:
        trials = pd.read_csv(args.trials).rename(
            columns={"proportion_no_wider_than_split": "proportion_better"}
        )
        trials = trials[trials.dataset.isin(args.datasets) & (trials.repetition < args.repetitions)]
    columns = [
        "coverage",
        "mean_width",
        "interval_score_loss",
        "proportion_better",
        "realized_leaves",
        "realized_depth",
    ]
    if trials.empty or trials.duplicated(["dataset", "repetition", "eta"]).any():
        parser.error("expected one trial row per dataset, repetition, and threshold")
    trials.groupby(["dataset", "eta"], sort=False)[columns].mean().to_csv(
        args.output / "summary.csv"
    )


if __name__ == "__main__":
    main()
