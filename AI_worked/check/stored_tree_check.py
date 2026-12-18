"""Check of the stored-tree rule against one fit per test point (every test point, not only flagged ones): same tree, same radius."""
import _paths  # noqa: F401  (adds AI_worked/code to the import path)
import sys, time, numpy as np
sys.path.insert(0, ".")
import configure
from core import data, trees
from conformal_tree._utils.fast_dyadic import conformal_threshold
cfg = configure.get("reviewer_1_3", {})
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2
for ds in cfg["datasets"]:
    for rep in range(reps):
        c = data.cell(cfg, ds, rep, "max")
        sp = trees.spec(cfg, c, {"hallucination": True, "engine": "authors"})
        Xq = c.Xt[:600]
        A = trees.build(c.Xc, c.ts, c.dom, sp); r_new, _ = A.radii(Xq, c.s, cfg["alpha"]); stA = dict(A.last)
        B = trees.build(c.Xc, c.ts, c.dom, sp); r_old, _ = B.radii(Xq, c.s, cfg["alpha"], reuse=False); stB = dict(B.last)
        C = trees.build(c.Xc, c.ts, c.dom, sp)
        r_all = np.array([conformal_threshold(c.s[T.calibration_indices(T.hidden_leaf)], cfg["alpha"]) for T in (C.cache.fit(hidden_x=x) for x in Xq)])
        print(f"{ds:10s} rep{rep} points={len(Xq):4d} flagged={stA['flagged']:4d} trees fitted={stA['fits']:4d}  "
              f"radii: stored==per-point {int(np.sum(np.isclose(r_new, r_all)))}/{len(Xq)}  flagged-rule==per-point {int(np.sum(np.isclose(r_old, r_all)))}/{len(Xq)}", flush=True)
