"""Compare four ways of handling score ties on the dermatology data.

Run from the repository root:
    python -m benchmarks.skin_tie_sensitivity
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from conformal_tree._utils.fast_dyadic import DyadicSummaryCache

CLASS_NAMES = (
    "psoriasis",
    "seboreic dermatitis",
    "lichen planus",
    "pityriasis rosea",
    "cronic dermatitis",
    "pityriasis rubra pilaris",
)

DOMAIN = np.array([[-1.0, 4.0]] * 10 + [[-1.0, 2.0], [0.0, 100.0]], dtype=float)


LABELS = {
    "probability_perturbation": "Perturb probabilities for fitting and ranking",
    "score_perturbation": "Score noise for fitting and ranking",
    "no_perturbation": "No perturbation",
    "fit_only": "Score noise for fitting only",
}


def load_data(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clinical_path = data_dir / "dermatology.data"
    probability_path = data_dir / "dermdata.json"
    if not clinical_path.is_file() or not probability_path.is_file():
        raise FileNotFoundError(f"Expected dermatology.data and dermdata.json under {data_dir}")

    raw = np.genfromtxt(clinical_path, delimiter=",", dtype=str)
    if raw.ndim != 2 or raw.shape[1] != 35:
        raise ValueError(f"Unexpected dermatology data shape: {raw.shape}")

    clinical = raw[:, :11].astype(float)
    age_raw = raw[:, 33]
    observed_age = age_raw != "?"
    age = np.empty(len(age_raw), dtype=float)
    age[observed_age] = age_raw[observed_age].astype(float)
    age[~observed_age] = age[observed_age].mean()
    features = np.column_stack((clinical, age))
    labels = raw[:, 34].astype(int) - 1

    with probability_path.open() as handle:
        probability_dicts = json.load(handle)
    if len(probability_dicts) != len(features):
        raise ValueError("Clinical rows and GPT probability rows have different lengths")

    probabilities = np.array(
        [[float(row[name]) for name in CLASS_NAMES] for row in probability_dicts],
        dtype=float,
    )
    if probabilities.shape != (len(features), len(CLASS_NAMES)):
        raise ValueError(f"Unexpected probability array shape: {probabilities.shape}")
    if np.any(probabilities < 0):
        raise ValueError("Predicted probabilities must be nonnegative")
    return features, labels, probabilities


def score_matrices(
    probabilities: np.ndarray,
    probability_rng: np.random.Generator,
    score_rng: np.random.Generator,
    noise_low: float,
    noise_high: float,
) -> dict[str, np.ndarray]:
    probability_noise = probability_rng.uniform(noise_low, noise_high, size=probabilities.shape)
    perturbed_probabilities = probabilities + probability_noise
    perturbed_probabilities /= perturbed_probabilities.sum(axis=1, keepdims=True)

    score_noise = score_rng.uniform(noise_low, noise_high, size=probabilities.shape)
    raw_scores = 1.0 - probabilities
    return {
        "probability_perturbation": 1.0 - perturbed_probabilities,
        "score_perturbation": raw_scores + score_noise,
        "no_perturbation": raw_scores,
    }


def coverage_plot(curves, out):
    fig, ax = plt.subplots(figsize=(7.8, 5.4), layout="constrained")
    ax.plot(
        [0.75, 0.99], [0.75, 0.99], ls="--", color="0.45", lw=1.3, label="Observed equals target"
    )
    styles = {
        "probability_perturbation": ("#075a9c", "-", "o"),
        "score_perturbation": ("#bc5522", "--", "s"),
        "no_perturbation": ("#187255", "-", "^"),
        "fit_only": ("#773d88", "--", "D"),
    }
    for key, (color, ls, marker) in styles.items():
        rows = sorted((r for r in curves if r["method"] == key), key=lambda r: r["target"])
        ax.plot(
            [r["target"] for r in rows],
            [r["coverage"] for r in rows],
            color=color,
            ls=ls,
            lw=1.9,
            marker=marker,
            ms=4,
            markevery=(list(styles).index(key), 4),
            label=LABELS[key],
        )
    ax.set(
        xlim=(0.746, 0.994),
        ylim=(0.744, 1.006),
        xlabel="Target coverage",
        ylabel="Observed marginal coverage",
    )
    ax.set_xticks([0.75, 0.80, 0.85, 0.90, 0.95, 0.99])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="both", alpha=0.17)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(out / ("coverage_curve." + suffix), dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    parser.add_argument("--output", type=Path, default=Path("benchmarks/output/skin_ties"))
    parser.add_argument("--repetitions", type=int, default=500)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    X, y, probs = load_data(args.data_dir)
    targets = np.arange(99, 74, -1)  # Percentages allow exact integer ranks.
    rows = []
    for rep in range(args.repetitions):
        a, b, c = np.random.SeedSequence([20260726, rep]).spawn(3)
        perm = np.random.default_rng(a).permutation(len(y))
        test, cal = perm[:147], perm[147:]
        arms = score_matrices(
            probs, np.random.default_rng(b), np.random.default_rng(c), 0.0001, 0.001
        )
        for arm, matrix in arms.items():
            tree = DyadicSummaryCache(X[cal], matrix[cal, y[cal]], DOMAIN, 50, 4, 24, 0).fit()
            by_leaf = defaultdict(list)
            for i, leaf in enumerate(tree.apply(X[test])):
                by_leaf[leaf].append(test[i])
            scoring = [(arm, matrix)]
            if arm == "score_perturbation":
                scoring.append(("fit_only", 1 - probs))
            for method, ranking in scoring:
                hits = np.zeros(len(targets), dtype=int)
                sizes = np.zeros_like(hits)
                for leaf, indices in by_leaf.items():
                    train = cal[tree.calibration_indices(leaf)]
                    scores = np.sort(ranking[train, y[train]])
                    ranks = ((len(scores) + 1) * targets + 99) // 100
                    cutoff = np.append(scores, np.inf)[ranks - 1]
                    included = ranking[indices, :, None] <= cutoff
                    hits += included[np.arange(len(indices)), y[indices]].sum(axis=0)
                    sizes += included.sum(axis=(0, 1))
                for pct, h, s in zip(targets, hits, sizes):
                    rows.append(
                        dict(
                            method=method,
                            target=pct / 100,
                            coverage=h / len(test),
                            mean_set_size=s / len(test),
                            leaves=tree.n_leaves,
                            depth=tree.depth,
                        )
                    )
    curve = pd.DataFrame(rows).groupby(["method", "target"], sort=False, as_index=False).mean()
    curve.to_csv(args.output / "curve.csv", index=False)
    curve[curve.target == 0.9].to_csv(args.output / "summary.csv", index=False)
    coverage_plot(curve.to_dict("records"), args.output)


if __name__ == "__main__":
    main()
