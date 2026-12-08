import numpy as np


def perturb_ties(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Jitter tied fitting scores without reversing any strict order."""
    scores = np.asarray(scores, dtype=float)
    unique = np.unique(scores)
    ties = int(len(scores) - len(unique))
    if ties == 0:
        return scores.copy()
    scale = max(float(np.ptp(scores)), float(np.max(np.abs(scores))), 1.0)
    positive_gaps = np.diff(np.sort(unique))
    positive_gaps = positive_gaps[positive_gaps > 0]
    maximum_noise = 1e-10 * scale
    if len(positive_gaps):
        maximum_noise = min(maximum_noise, 0.25 * float(np.min(positive_gaps)))
    if maximum_noise <= 0:
        maximum_noise = np.finfo(float).eps * scale
    return scores + rng.uniform(0.0, maximum_noise, size=len(scores))
