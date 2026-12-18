"""Reviewer 1, Comment 1  ->  Table R1, the two rows "Data 1 / Data 2 (Section 4.1)" in the setting of the original Section 4.1.

The archived values of these two rows came from the benchmark pipeline (random forest, n = 499).  The paper's Section 4.1 uses a neural
network and n = 500 (regression_demo.ipynb).  This script follows the notebook:
    data        demo_util.gen_sin_data(data, n_train = 1000 (Data 1) or 2000 (Data 2), n_calib = 500, n_test = 500), x ~ Uniform(0, 1)
    black box   MLPRegressor, hidden layers (256,)*5 and max_iter 1200 (Data 1); (64, 128, 256, 256) and max_iter 1000 (Data 2)
    tree        domain [0, 1], m = 100, K_max = 5, depth cap 8, eta = 0.05 (authors' DyadicSummaryCache)
A repetition draws new data and trains a new network (numpy seed and MLP random_state = 59 + repetition; 59 is the notebook's seed).
p_LOOV: every calibration point is removed (Algorithm 2) or has its score hidden (Algorithm 3) in turn; the share for which the set of
leaf regions changes ("tree_region", as in the rest of Table R1).  Range and maximum criterion.  Written by an AI; trees are the authors'.

    python AI_worked/run/reviewer_1_1_sec41.py [repetitions = 20]
Output: AI_worked/results/reviewer_1_1_sec41/  (raw/*.json, table_sec41.txt)
"""
import _paths  # noqa: F401  (adds AI_worked/code to the import path)
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPRegressor

from core import metrics, results_root, trees
from benchmarks._score_noise import perturb_ties
from demo_util import gen_sin_data

OUT = results_root() / "reviewer_1_1_sec41"
SETUP = {1: dict(n_train=1000, layers=(256,) * 5, max_iter=1200), 2: dict(n_train=2000, layers=(64, 128, 256, 256), max_iter=1000)}
M, K, DEPTH, ETA, N_CAL = 100, 5, 8, 0.05, 500


def one(args):
    data, rep = args
    path = OUT / "raw" / f"data{data}__rep{rep}.json"
    if path.exists():
        return json.loads(path.read_text())
    seed = 59 + rep
    np.random.seed(seed)
    su = SETUP[data]
    Xtr, ytr, Xc, yc, Xt, yt = gen_sin_data(data=data, n_train=su["n_train"], n_calib=N_CAL, n_test=500)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MLPRegressor(hidden_layer_sizes=su["layers"], max_iter=su["max_iter"], random_state=seed).fit(Xtr, ytr)
    s = np.abs(yc - model.predict(Xc))
    ts = perturb_ties(s, np.random.default_rng(seed))
    dom = np.array([[0.0, 1.0]])
    rec = dict(data=data, rep=rep, n=len(s), arms={})
    for crit in ("range", "top1"):
        for hal in (False, True):
            sp = trees.Spec("dyadic", crit, ETA, M, K, DEPTH, hal, "authors")
            T = trees.build(np.ascontiguousarray(Xc), ts, dom, sp)
            c = T.loo(np.arange(len(s)))
            rec["arms"][f"{'hal' if hal else 'std'}, {'range' if crit == 'range' else 'max'}"] = dict(
                p_loov=c["tree_region"] / c["tried"], leaves=int(T.n_leaves), delta=metrics.worst_case_delta(len(s), 1, M, K, hal, crit))
    path.write_text(json.dumps(rec))
    return rec


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    with Pool(2) as p:
        recs = []
        for r in p.imap_unordered(one, [(d, rep) for d in (1, 2) for rep in range(reps)]):
            recs.append(r)
            print(f"  Data {r['data']} rep {r['rep']:2d}", flush=True)
    lines = [f"Section 4.1 setting (neural network, n = {N_CAL}, m = {M}, K_max = {K}); mean over {reps} repetitions (SE), largest value, average leaves.",
             f"{'Experiment':22s} {'Alg., criterion':12s} {'delta_worst':>11s} {'p_LOOV':>8s} {'(SE)':>9s} {'largest':>8s} {'leaves':>7s}"]
    for d in (1, 2):
        rs = [r for r in recs if r["data"] == d]
        for arm in ("std, range", "hal, range", "std, max", "hal, max"):
            v = np.array([r["arms"][arm]["p_loov"] for r in rs])
            lines.append(f"{'Data %d (Section 4.1)' % d:22s} {arm:12s} {rs[0]['arms'][arm]['delta']:11.3f} {v.mean():8.4f} {'(%.4f)' % (v.std(ddof=1) / np.sqrt(len(v))):>9s} "
                         f"{v.max():8.4f} {np.mean([r['arms'][arm]['leaves'] for r in rs]):7.1f}")
    (OUT / "table_sec41.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
