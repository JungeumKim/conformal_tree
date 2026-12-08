"""Sensitivity of majority-vote prediction sets to the number of saved responses per case.

Run from the repository root:
    python -m benchmarks.naive_uq_repetitions --responses FILE
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = (
    "psoriasis",
    "seboreic dermatitis",
    "lichen planus",
    "pityriasis rosea",
    "cronic dermatitis",
    "pityriasis rubra pilaris",
)
M_VALUES = (3, 5, 7, 9, 11)


def load_inputs(responses_path: Path, data_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with responses_path.open() as f:
        raw = json.load(f)

    labels_frame = pd.read_csv(data_path, header=None)
    true_class_numbers = labels_frame.iloc[:, -1].to_numpy(dtype=int)

    n_observations = len(true_class_numbers)
    expected_responses = n_observations * 11
    if len(raw) != expected_responses:
        raise ValueError(
            f"Expected {expected_responses} responses (11 for each of "
            f"{n_observations} observations), found {len(raw)}."
        )

    probabilities = np.empty((n_observations, 11, len(LABELS)), dtype=float)
    vectors = probabilities.reshape(-1, len(LABELS))
    for index, response in enumerate(raw):
        if set(response) != set(LABELS):
            raise ValueError(f"Response {index} does not contain the six expected labels")
        vectors[index] = [response[label] for label in LABELS]

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite saved probability encountered.")
    if (probabilities < 0).any():
        raise ValueError("Negative saved probability encountered.")

    row_sums = probabilities.sum(axis=2)
    zero_rows = row_sums == 0
    nonzero_rows = ~zero_rows
    if not np.allclose(row_sums[nonzero_rows], 1.0, atol=1e-10, rtol=1e-10):
        raise ValueError("A nonzero saved probability vector does not sum to one.")

    # Classes in dermatology.data are numbered 1,...,6 in LABELS order.
    true_label_indices = true_class_numbers - 1
    if not np.isin(true_label_indices, np.arange(len(LABELS))).all():
        raise ValueError("Unexpected class number in dermatology.data.")

    return probabilities, true_label_indices


def individual_prediction_sets(probabilities: np.ndarray, alpha: float) -> np.ndarray:
    """Return membership indicators for the manuscript's tie-inclusive rule."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one.")

    memberships = np.zeros_like(probabilities, dtype=bool)
    target = 1.0 - alpha
    flat_probabilities = probabilities.reshape(-1, probabilities.shape[-1])
    flat_memberships = memberships.reshape(-1, memberships.shape[-1])

    for row_index, probs in enumerate(flat_probabilities):
        total = probs.sum()
        if total == 0:
            # A parser failure is handled conservatively: retain every class.
            flat_memberships[row_index] = True
            continue

        probs = probs / total
        ordered = np.sort(probs)[::-1]
        cutoff_position = int(np.searchsorted(np.cumsum(ordered), target, side="left"))
        if cutoff_position >= len(ordered):
            flat_memberships[row_index] = True
            continue
        cutoff = ordered[cutoff_position]
        # The paper defines C(q)={l:q_l >= tau}; this includes every boundary tie.
        flat_memberships[row_index] = probs >= cutoff

    return memberships


def test_indices(n_observations: int) -> np.ndarray:
    indices = np.arange(n_observations)
    _, held_out = train_test_split(indices, test_size=0.2, random_state=42)
    return np.asarray(held_out, dtype=int)


def subset_outcomes(
    memberships: np.ndarray,
    true_label_indices: np.ndarray,
    held_out_indices: np.ndarray,
    M: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute coverage and size for every M-subset of the eleven responses."""
    combinations = np.asarray(list(itertools.combinations(range(11), M)), dtype=int)
    majority = (M + 1) // 2
    n_test = len(held_out_indices)
    coverage = np.empty((n_test, len(combinations)), dtype=float)
    sizes = np.empty((n_test, len(combinations)), dtype=float)

    for test_position, observation_index in enumerate(held_out_indices):
        votes = memberships[observation_index, combinations, :].sum(axis=1)
        combined_sets = votes >= majority
        coverage[test_position] = combined_sets[:, true_label_indices[observation_index]]
        sizes[test_position] = combined_sets.sum(axis=1)

    return combinations, coverage, sizes


def paired_bootstrap_se(
    outcome_arrays: dict[int, tuple[np.ndarray, np.ndarray]],
    repetitions: int,
    seed: int,
) -> dict[int, tuple[float, float]]:
    """Bootstrap test cases and choose one saved-response subset per case.

    Test-case resamples are shared across all M values.  Within a resampled
    test case, an M-subset is selected uniformly from all subsets of the eleven
    saved responses.  The resulting bootstrap standard deviation estimates
    the standard error of each test-set mean while incorporating variation in
    which saved model responses are used.
    """
    rng = np.random.default_rng(seed)
    first_coverage = next(iter(outcome_arrays.values()))[0]
    n_test = first_coverage.shape[0]
    case_draws = rng.integers(0, n_test, size=(repetitions, n_test))

    standard_errors: dict[int, tuple[float, float]] = {}
    for M in M_VALUES:
        coverage, sizes = outcome_arrays[M]
        subset_draws = rng.integers(0, coverage.shape[1], size=(repetitions, n_test))
        sampled_coverage = coverage[case_draws, subset_draws]
        sampled_sizes = sizes[case_draws, subset_draws]
        metrics = np.column_stack((sampled_coverage.mean(axis=1), sampled_sizes.mean(axis=1)))
        standard_errors[M] = (
            float(metrics[:, 0].std(ddof=1)),
            float(metrics[:, 1].std(ddof=1)),
        )

    return standard_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--responses",
        type=Path,
        required=True,
        help="JSON with 11 consecutive probability vectors per observation",
    )
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parents[1] / "data/dermatology.data"
    )
    parser.add_argument("--output", type=Path, default=Path("benchmarks/output/naive_uq"))
    parser.add_argument("--bootstrap-repetitions", type=int, default=20_000)
    args = parser.parse_args()
    if args.bootstrap_repetitions < 2:
        parser.error("at least two bootstrap repetitions are needed")
    probabilities, labels = load_inputs(args.responses, args.data)
    members = individual_prediction_sets(probabilities, 0.1)
    held_out = test_indices(len(labels))
    outcomes = {m: subset_outcomes(members, labels, held_out, m)[1:] for m in M_VALUES}
    errors = paired_bootstrap_se(outcomes, args.bootstrap_repetitions, 20260829)
    rows = []
    for m, (coverage, size) in outcomes.items():
        rows.append(
            dict(
                M=m,
                empirical_coverage=coverage.mean(),
                average_prediction_set_size=size.mean(),
                coverage_bootstrap_se=errors[m][0],
                set_size_bootstrap_se=errors[m][1],
            )
        )
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "summary.csv", index=False)


if __name__ == "__main__":
    main()
