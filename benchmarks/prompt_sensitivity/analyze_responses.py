"""Measure accuracy, coverage and set size on 500 paired splits of the saved prompt responses.

A refusal counts as an incorrect classification. Its calibration score is one,
and a test refusal receives all six labels.

Run from the repository root:
    python -m benchmarks.prompt_sensitivity.analyze_responses --collection DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from conformal_tree._utils.fast_dyadic import DyadicSummaryCache, conformal_threshold
from .._score_noise import perturb_ties
from .collect_responses import CLINICAL_COLUMNS, LABELS

PROMPT_NAMES = ("Original prompt", "Record-first prompt", "Research-benchmark prompt")
METRICS = ("classification_accuracy", "empirical_coverage", "average_set_size")
DOMAIN = np.asarray([[-1.0, 4.0]] * 10 + [[-1.0, 2.0], [0.0, 100.0]])


def load_collection(collection):
    inputs = pd.read_csv(collection / "input_records.csv")
    if len(inputs) != 366:
        raise ValueError(f"Expected 366 inputs; found {len(inputs)}")
    inputs = inputs.sort_values("observation_index")
    if not np.array_equal(inputs.observation_index, np.arange(len(inputs))):
        raise ValueError("Missing or duplicate observation indices")
    X = inputs[list(CLINICAL_COLUMNS)].to_numpy(dtype=float)
    labels = inputs["true_class"].to_numpy(dtype=int) - 1
    if not np.isin(labels, np.arange(6)).all():
        raise ValueError("True classes are not in 1,...,6")
    if np.any(X < DOMAIN[:, 0]) or np.any(X > DOMAIN[:, 1]):
        raise ValueError("A feature lies outside the fixed paper domain")

    attempts = [
        json.loads(line) for line in (collection / "attempts.jsonl").read_text().splitlines()
    ]
    if len(attempts) != 3 * len(X):
        raise ValueError(f"Expected 1,098 attempts; found {len(attempts)}")
    task_keys = [str(row["key"]) for row in attempts]
    response_ids = [str(row["response_id"]) for row in attempts]
    if len(set(task_keys)) != len(task_keys):
        raise ValueError("An observation--prompt pair was queried more than once")
    if len(set(response_ids)) != len(response_ids):
        raise ValueError("Duplicate API response ID")

    probabilities = np.full((3, len(X), 6), np.nan, dtype=float)
    refusals = np.zeros((3, len(X)), dtype=bool)
    seen = set()
    for row in attempts:
        prompt_index = int(row["prompt_index"]) - 1
        observation_index = int(row["observation_index"])
        pair = (prompt_index, observation_index)
        if not (0 <= prompt_index < 3 and 0 <= observation_index < len(X)) or pair in seen:
            raise ValueError(f"Invalid or duplicate prompt and observation indices: {pair}")
        seen.add(pair)
        parsed = row.get("normalized_probabilities")
        if parsed is None:
            refusals[prompt_index, observation_index] = True
            continue
        probabilities[prompt_index, observation_index] = [float(parsed[label]) for label in LABELS]

    parsed_mask = ~refusals
    if np.isnan(probabilities[parsed_mask]).any():
        raise ValueError("A nominally parsed probability vector contains NaN")
    if (probabilities[parsed_mask] < 0).any():
        raise ValueError("A parsed probability is negative")
    if not np.allclose(probabilities[parsed_mask].sum(axis=1), 1.0, atol=1e-10, rtol=1e-10):
        raise ValueError("A parsed probability vector does not sum to one")
    if not np.isnan(probabilities[refusals]).all():
        raise ValueError("A refusal unexpectedly has parsed probabilities")

    score_matrices = np.ones_like(probabilities)
    score_matrices[parsed_mask] = 1.0 - probabilities[parsed_mask]
    true_scores = score_matrices[np.arange(3)[:, None], np.arange(len(X))[None, :], labels[None, :]]

    predicted_labels = np.full((3, len(X)), -1, dtype=int)
    for prompt_index in range(3):
        valid = ~refusals[prompt_index]
        predicted_labels[prompt_index, valid] = np.argmax(
            probabilities[prompt_index, valid], axis=1
        )

    return X, labels, score_matrices, true_scores, predicted_labels, refusals


def cluster_bootstrap(
    observation_means: np.ndarray,
    repetitions: int,
    seed: int,
    batch_size: int = 500,
) -> np.ndarray:
    """Paired observation-cluster bootstrap for shape (prompt, metric, obs)."""
    n_prompts, n_metrics, n_observations = observation_means.shape
    result = np.empty((repetitions, n_prompts, n_metrics), dtype=float)
    rng = np.random.default_rng(seed)
    for start in range(0, repetitions, batch_size):
        stop = min(start + batch_size, repetitions)
        draws = rng.integers(0, n_observations, size=(stop - start, n_observations))
        for prompt_index in range(n_prompts):
            for metric_index in range(n_metrics):
                result[start:stop, prompt_index, metric_index] = observation_means[
                    prompt_index, metric_index, draws
                ].mean(axis=1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collection",
        type=Path,
        required=True,
        help="Directory with input_records.csv and attempts.jsonl",
    )
    parser.add_argument("--output", type=Path, default=Path("benchmarks/output/prompt_sensitivity"))
    parser.add_argument("--repetitions", type=int, default=500)
    parser.add_argument("--bootstrap-repetitions", type=int, default=20000)
    args = parser.parse_args()
    if args.repetitions < 1 or args.bootstrap_repetitions < 2:
        parser.error("provide at least one split and two bootstrap repetitions")
    X, y, scores, true_scores, predicted, refusals = load_collection(args.collection)
    appearances = np.zeros(len(X), dtype=int)
    sums = np.zeros((3, 3, len(X)))
    splits = np.empty((args.repetitions, 3, 3))
    for rep in range(args.repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([20260829, 1, rep]))
        perm = rng.permutation(len(X))
        test, cal = perm[:147], perm[147:]
        appearances[test] += 1
        for p in range(3):
            rng = np.random.default_rng(np.random.SeedSequence([20260829, 2, rep]))
            fit_scores = perturb_ties(true_scores[p, cal], rng)
            tree = DyadicSummaryCache(X[cal], fit_scores, DOMAIN, 10, 20, 24, 0.05).fit()
            cutoffs = {
                leaf: conformal_threshold(true_scores[p, cal[tree.calibration_indices(leaf)]], 0.1)
                for leaf in tree.leaves
            }
            radius = np.array([cutoffs[leaf] for leaf in tree.apply(X[test])])
            members = scores[p, test] <= radius[:, None]
            members[refusals[p, test]] = True
            values = np.array(
                [
                    predicted[p, test] == y[test],
                    members[np.arange(len(test)), y[test]],
                    members.sum(axis=1),
                ]
            )
            sums[p][:, test] += values
            splits[rep, p] = values.mean(axis=1)
    seen = appearances > 0
    bootstrap = cluster_bootstrap(
        sums[:, :, seen] / appearances[seen], args.bootstrap_repetitions, seed=20270829
    )
    rows = []
    for p, name in enumerate(PROMPT_NAMES):
        row = dict(prompt_name=name, refusals=refusals[p].sum(), refusal_rate=refusals[p].mean())
        for j, metric in enumerate(METRICS):
            row[metric] = splits[:, p, j].mean()
            row[metric + "_cluster_bootstrap_se"] = bootstrap[:, p, j].std(ddof=1)
        rows.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "summary.csv", index=False)


if __name__ == "__main__":
    main()
