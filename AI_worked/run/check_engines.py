"""Check of the AI-written C engine (AI_worked/code/core/ctree.c) against the authors' code and scikit-learn.

For dyadic cuts and each criterion (range, top1, sse), on the data sets and sizes of LOCAL["check_engines"]:
    partition      the two engines group the calibration points identically
    routing        test points get the same leaf
    radii          the hallucination radius of 40 test points is identical
    loo            the leave-one-out counts (leaf, tree) on 20 points are identical, for the hallucination and the ordinary tree
For free cuts + sse + eta = 0 the partition is compared with scikit-learn's CART (share of points with identical leaf-mates).

    python AI_worked/run/check_engines.py
"""
import _paths  # noqa: F401  (adds AI_worked/code to the import path)
import numpy as np
from sklearn.tree import DecisionTreeRegressor

from core import data, runner, trees

if __name__ == "__main__":
    cfg, args = runner.cli("check_engines", __doc__)
    trees.compile_c()
    bad = 0
    for ds in cfg["datasets"]:
        for rep in range(cfg["reps"]):
            for n in cfg["n_grid"]:
                c = data.cell(cfg, ds, rep, n)
                if c is None:
                    continue
                pts = np.random.default_rng(rep).choice(c.n, min(20, c.n), replace=False)
                msg = []
                for crit in ("range", "top1", "sse"):
                    ok = []
                    for hal in (True, False):
                        arm = dict(cut="dyadic", criterion=crit, hallucination=hal)
                        A = trees.build(c.Xc, c.ts, c.dom, trees.spec(cfg, c, {**arm, "engine": "authors"}))
                        C = trees.build(c.Xc, c.ts, c.dom, trees.spec(cfg, c, {**arm, "engine": "c"}))
                        la, lc = A.loo(pts), C.loo(pts)
                        ok += [trees.same_grouping(A.leaf, C.leaf), trees.same_grouping(A.apply(c.Xt[:300]), C.apply(c.Xt[:300])),
                               np.allclose(A.radii(c.Xt[:40], c.s, cfg["alpha"])[0], C.radii(c.Xt[:40], c.s, cfg["alpha"])[0]),
                               (la["leaf"], la["tree"]) == (lc["leaf"], lc["tree"])]
                    bad += not all(ok)
                    msg.append(f"{crit}: {'same' if all(ok) else 'DIFFERENT ' + str(ok)} ({A.n_leaves} leaves)")
                F = trees.build(c.Xc, c.ts, c.dom, trees.spec(cfg, c, dict(cut="free", criterion="sse", eta=0.0, engine="c", hallucination=False)))
                sk = DecisionTreeRegressor(min_samples_leaf=F.sp.m, max_leaf_nodes=F.sp.K, random_state=0).fit(c.Xc, c.ts).apply(c.Xc)
                share = np.mean([np.array_equal(sk == sk[i], F.leaf == F.leaf[i]) for i in range(c.n)])
                print(f"{data.LABEL[ds]:9s} rep {rep} n={c.n:5d} | dyadic  " + " | ".join(msg) + f" | free+sse vs scikit-learn: {100 * share:.1f}% of points", flush=True)
    print("\nall dyadic checks passed" if not bad else f"\n{bad} dyadic check(s) FAILED")
