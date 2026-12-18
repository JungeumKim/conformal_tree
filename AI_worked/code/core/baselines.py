"""Split conformal and the 50:50 competitors.

Every 50:50 method fits an auxiliary model on a random half A of the n calibration points and calibrates on the other half B.
The half split and the tree seeds are the authors' (trial.seeds[4], [5], [6]), as in benchmarks/regression_benchmark_20_trials.py.

    lw_tree    locally weighted, sigma-hat by a CART tree            authors' function
    cqr_tree   conformalized quantile regression with a CART tree    authors' function
    cart5050   CART on the scores of A, per-leaf quantile from B     AI-written
    ours5050   our tree (ordinary fit) on A, per-leaf quantile from B   AI-written wrapper around the same tree code as the main method
    cqr_nn     CQR with a 2 x 64 ReLU network, pinball loss          AI-written
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from conformal_tree._utils.fast_dyadic import conformal_threshold                                             # authors
from benchmarks.regression_benchmark_20_trials import BASELINES, fit_cqr_tree, fit_locally_weighted_tree      # authors
from benchmarks._score_noise import perturb_ties                                                              # authors
from . import trees

NAMES = ("lw_tree", "cqr_tree", "cart5050", "ours5050", "cqr_nn")


def _mk(cfg, cell, which):
    """(minimum leaf size, leaf cap) of a competitor tree."""
    if cfg["competitor_mK"] == "paper" and which in ("lw_tree", "cqr_tree") and cell.dataset in BASELINES:
        return BASELINES[cell.dataset][0 if which == "lw_tree" else 1]
    return cfg["m"], max(2, (cell.n // 2) // cfg["m"])


def _leaf_quantiles(leaf_b, leaf_t, sb, alpha):
    """Per-leaf quantile from half B; a leaf with too few B points for a finite quantile uses the pooled quantile of B."""
    pooled = conformal_threshold(sb, alpha)
    off = {}
    for l in np.unique(leaf_t):
        q = conformal_threshold(sb[leaf_b == l], alpha) if np.any(leaf_b == l) else np.inf
        off[l] = q if np.isfinite(q) else pooled
    return np.array([off[l] for l in leaf_t])


def _nn_quantiles(Xtr, ytr, Xs, seed, qs, H=64, steps=600, lr=0.01):
    """Two hidden layers of 64 ReLU units, pinball loss at the two levels, Adam, 600 full-batch steps."""
    g = np.random.default_rng(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    ym, ys = ytr.mean(), ytr.std() + 1e-8
    A, t, d, q = (Xtr - mu) / sd, ((ytr - ym) / ys)[:, None], Xtr.shape[1], np.array(qs)[None, :]
    P = [g.normal(0, np.sqrt(2 / d), (d, H)), np.zeros(H), g.normal(0, np.sqrt(2 / H), (H, H)), np.zeros(H), g.normal(0, np.sqrt(1 / H), (H, 2)), np.zeros(2)]
    m1, v1 = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    for k in range(1, steps + 1):
        h1 = np.maximum(A @ P[0] + P[1], 0)
        h2 = np.maximum(h1 @ P[2] + P[3], 0)
        out = h2 @ P[4] + P[5]
        gout = np.where(t > out, -q, 1 - q) / len(A)
        gh2 = (gout @ P[4].T) * (h2 > 0)
        gh1 = (gh2 @ P[2].T) * (h1 > 0)
        for i, gr in enumerate((A.T @ gh1, gh1.sum(0), h1.T @ gh2, gh2.sum(0), h2.T @ gout, gout.sum(0))):
            gr = gr + 1e-4 * P[i] * (i % 2 == 0)
            m1[i] = 0.9 * m1[i] + 0.1 * gr
            v1[i] = 0.999 * v1[i] + 0.001 * gr ** 2
            P[i] -= lr * (m1[i] / (1 - 0.9 ** k)) / (np.sqrt(v1[i] / (1 - 0.999 ** k)) + 1e-8)
    res = []
    for Z in Xs:
        B = (Z - mu) / sd
        o = (np.maximum(np.maximum(B @ P[0] + P[1], 0) @ P[2] + P[3], 0) @ P[4] + P[5]) * ys + ym
        res.append((np.minimum(o[:, 0], o[:, 1]), np.maximum(o[:, 0], o[:, 1])))
    return res


def split(cell, alpha):
    """Split conformal on all n points.  Returns (lower, upper, radius)."""
    r = conformal_threshold(cell.s, alpha)
    return cell.pt - r, cell.pt + r, r


def run(cfg, cell, names, our_arm=None):
    """Intervals of the requested competitors: {name: (lower, upper, extra info)}."""
    alpha, out = cfg["alpha"], {}
    if not names or cell.n < 2 * cfg["m"]:
        return out
    xa, xb, ya, yb, pa, pb = train_test_split(cell.Xc, cell.yc, cell.pc, train_size=0.5, random_state=cell.seeds[4])
    sa, sb = np.abs(ya - pa), np.abs(yb - pb)
    for name in names:
        if name == "lw_tree":
            lo, up = fit_locally_weighted_tree(xa, ya, pa, xb, yb, pb, cell.Xt, cell.pt, alpha, *_mk(cfg, cell, name), cell.seeds[5])
            out[name] = (lo, up, {})
        elif name == "cqr_tree":
            lo, up = fit_cqr_tree(xa, ya, xb, yb, cell.Xt, alpha, *_mk(cfg, cell, name), cell.seeds[6])
            out[name] = (lo, up, {})
        elif name == "cart5050":
            m, K = _mk(cfg, cell, name)
            cart = DecisionTreeRegressor(min_samples_leaf=m, max_leaf_nodes=K, random_state=cell.seeds[4]).fit(xa, sa)
            r = _leaf_quantiles(cart.apply(xb), cart.apply(cell.Xt), sb, alpha)
            out[name] = (cell.pt - r, cell.pt + r, {"leaves": int(cart.get_n_leaves())})
        elif name == "ours5050":
            sp = trees.spec(cfg, cell, {**(our_arm or {}), "hallucination": False}, n=len(sa))
            tsa = perturb_ties(sa, np.random.default_rng(cell.seeds[4])) if cfg["tie_jitter"] else sa
            tree = trees.build(np.ascontiguousarray(xa, dtype=float), tsa, cell.dom, sp)
            r = _leaf_quantiles(tree.apply(xb), tree.apply(cell.Xt), sb, alpha)
            out[name] = (cell.pt - r, cell.pt + r, {"leaves": int(tree.n_leaves)})
        elif name == "cqr_nn":
            (cl, cu), (tl, tu) = _nn_quantiles(xa, ya, (xb, cell.Xt), cell.seeds[4], (alpha / 2, 1 - alpha / 2))
            q = conformal_threshold(np.maximum(cl - yb, yb - cu), alpha)
            out[name] = (tl - q, tu + q, {})
        else:
            raise ValueError(f"unknown baseline {name!r}; choose from {NAMES}")
    return out
