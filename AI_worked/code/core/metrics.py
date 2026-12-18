"""Interval metrics and the worst-case bound."""
import numpy as np


def interval_metrics(lower, upper, y, split_radius, alpha, pb_rule):
    """coverage, mean width, interval score loss (ISL), and P.B. against split conformal."""
    width = upper - lower
    out = dict(cov=float(np.mean((lower <= y) & (y <= upper))))
    finite = bool(np.isfinite(width).all())
    out["width"] = float(width.mean()) if finite else None
    out["isl"] = float(np.mean(width + (2 / alpha) * np.maximum(lower - y, 0) + (2 / alpha) * np.maximum(y - upper, 0))) if finite else None
    split_width = 2 * split_radius
    if pb_rule == "strict":            # strictly narrower; the tolerance removes floating-point ties when a method returns the split interval
        out["pb"] = float(np.mean(width < split_width * (1 - 1e-9)))
    elif pb_rule == "no_wider":        # the authors' benchmark scripts
        out["pb"] = float(np.mean(width <= split_width))
    else:
        raise ValueError(f"unknown pb rule {pb_rule!r}")
    return out


def worst_case_delta(n, d, m, K, hallucination, criterion="range"):
    """Worst-case bound on P{tree(D_1:n) != tree(D_1:n+1)} from the letter's answer to Reviewer 1, Comment 1:
        range:  delta_hal = min{1, (2 + 2d)(K - 1) / (n + 1)}       delta_std = min{1, delta_hal + (m - 2)(K - 1) / (n + 1)}
        top1:   delta_hal = min{1, (1 + d)(K - 1) / (n + 1)}        delta_std = min{1, delta_hal + (m - 1)(K - 1) / (n + 1)}
    For top1 the extra term of the standard tree is (m - 1)(K - 1)/(n + 1), as in Step 5 of the letter's proof ("each final leaf of size m adds
    at most m - 1 indices").  NOTE: Table R1 of the letter used m - 2 in that column; see EXPERIMENTS.md.
    Only defined for range and top1; returns None for other criteria."""
    if criterion not in ("range", "top1"):
        return None
    r = 2 if criterion == "range" else 1
    hal = r * (1 + d) * (K - 1) / (n + 1)
    if hallucination:
        return min(1.0, hal)
    return min(1.0, hal + (m - r) * (K - 1) / (n + 1))
