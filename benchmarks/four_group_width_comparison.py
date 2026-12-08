"""Compare data reuse, half splitting and global calibration on four equal-mass groups.

Run from the repository root:
    python -m benchmarks.four_group_width_comparison
"""

import argparse
import csv
import gzip
import math
from pathlib import Path

import numpy as np
from conformal_tree._utils.fast_dyadic import DyadicSummaryCache, conformal_threshold


ALPHA = 0.1
ETA = 0.05
EDGES = np.linspace(0, 1, 5)
LIMITS = np.array([1.0, 2.0, 3.0, 5.0])
DOMAIN = np.array([[0.0, 1.0]])
METHODS = ("reuse", "half_split", "global")


def fit_tree(x, scores):
    # The manuscript compares the reduction with the parent range. The
    # implementation divides by the mean child range; these gates are equivalent.
    return DyadicSummaryCache(
        x[:, None],
        scores,
        DOMAIN,
        min_samples_leaf=20,
        max_leaves=4,
        max_depth=8,
        threshold=ETA / (1 - ETA),
    ).fit()


def evaluate(leaves):
    # Each tuple holds the geometric bounds, calibration count, and cutoff.
    # S | group ~ Uniform[0,b], hence E[(S-t)_+] = (b-t)_+^2/(2b).
    coverage = width = isl = width_mse = 0.0
    group_widths = np.zeros(4)
    total_mass = 0.0
    for lo, hi, _, t in leaves:
        for g, b in enumerate(LIMITS):
            mass = min(hi, EDGES[g + 1]) - max(lo, EDGES[g])
            if mass <= 0:
                continue
            total_mass += mass
            coverage += mass * min(t / b, 1.0)
            width += mass * 2 * t
            isl += mass * (2 * t + max(b - t, 0.0) ** 2 / (ALPHA * b))
            width_mse += mass * (2 * t - 2 * (1 - ALPHA) * b) ** 2
            group_widths[g] += 4 * mass * 2 * t
    assert total_mass == 1.0
    recovered = sorted((lo, hi) for lo, hi, _, _ in leaves) == list(zip(EDGES[:-1], EDGES[1:]))
    result = dict(
        width=width,
        isl=isl,
        coverage=coverage,
        width_mse=width_mse,
        recovered=int(recovered),
        min_count=min(leaf[2] for leaf in leaves),
    )
    result.update({f"group_{g+1}_width": value for g, value in enumerate(group_widths)})
    return result


def tree_intervals(x_fit, s_fit, x_cal=None, s_cal=None):
    tree = fit_tree(x_fit, s_fit)
    leaves = []
    for path in sorted(tree.leaves):
        lo, hi = tree.cache.bounds(path)[0]
        if x_cal is None:
            scores = s_fit[tree.calibration_indices(path)]
        else:
            scores = s_cal[((x_cal > lo) | (lo == 0)) & (x_cal <= hi)]
        leaves.append((lo, hi, len(scores), conformal_threshold(scores, ALPHA)))
    assert sum(leaf[2] for leaf in leaves) == len(s_fit if x_cal is None else s_cal)
    return leaves


def write_csv(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=291175)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/output/four_group_width"))
    args = parser.parse_args()
    if args.reps < 2:
        parser.error("at least two repetitions are needed for a standard error")
    args.out.mkdir(parents=True, exist_ok=True)
    # At alpha=.1 compare the library cutoff with exact integer arithmetic.
    for count in range(2001):
        expected_rank = (9 * (count + 1) + 9) // 10
        expected = expected_rank if expected_rank <= count else math.inf
        assert conformal_threshold(np.arange(1, count + 1), ALPHA) == expected
    oracle = evaluate(
        [(lo, hi, 1, (1 - ALPHA) * b) for lo, hi, b in zip(EDGES[:-1], EDGES[1:], LIMITS)]
    )
    assert np.allclose([oracle[k] for k in ("width", "isl", "coverage")], [4.95, 5.225, 0.90])
    pooled_oracle = evaluate([(0.0, 1.0, 1, 3.0)])
    assert np.allclose([pooled_oracle[k] for k in ("width", "isl", "coverage")], [6.0, 8.0, 0.90])
    trials, summaries, comparisons = [], [], []
    for n in (200, 500, 2000):
        results = {method: [] for method in METHODS}
        for rep in range(args.reps):
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, n, rep]))
            x = rng.random(n)
            group = np.searchsorted(EDGES[1:-1], x, side="left")
            scores = rng.random(n) * LIMITS[group]
            # Equivalent to |Y| for Y=S times an independent random sign, mu=0.
            h = n // 2
            fitted = {
                "reuse": tree_intervals(x, scores),
                "half_split": tree_intervals(x[:h], scores[:h], x[h:], scores[h:]),
                "global": [(0.0, 1.0, n, conformal_threshold(scores, ALPHA))],
            }
            for method, leaves in fitted.items():
                result = evaluate(leaves)
                results[method].append(result)
                trials.append(dict(n=n, rep=rep, method=method, **result))
        for method, rows in results.items():
            row = dict(n=n, method=method, reps=len(rows))
            for metric in ("width", "isl", "coverage", "recovered"):
                values = np.array([v[metric] for v in rows])
                row[metric] = np.mean(values)
                row[metric + "_se"] = (
                    np.std(values, ddof=1) / np.sqrt(len(rows))
                    if np.isfinite(values).all()
                    else math.nan
                )
                if metric in ("width", "isl"):
                    row[metric + "_median"] = np.median(values)
            row["width_rmse"] = np.sqrt(np.mean([v["width_mse"] for v in rows]))
            row["n_unbounded"] = sum(not np.isfinite(v["width"]) for v in rows)
            summaries.append(row)
        for metric in ("width", "isl", "coverage"):
            diff = np.array(
                [r[metric] - s[metric] for r, s in zip(results["reuse"], results["half_split"])]
            )
            comparisons.append(
                dict(
                    n=n,
                    metric=metric,
                    difference=np.mean(diff),
                    paired_se=(
                        diff.std(ddof=1) / np.sqrt(len(diff))
                        if np.isfinite(diff).all()
                        else math.nan
                    ),
                )
            )
        print(f"Completed {args.reps:,} paired trials at n={n:,}", flush=True)
    write_csv(args.out / "trials.csv.gz", trials)
    write_csv(args.out / "summary.csv", summaries)
    write_csv(args.out / "paired_differences.csv", comparisons)


if __name__ == "__main__":
    main()
