"""Reviewer 1, Comment 3 and Appendix B.3  ->  cost and accuracy of the standard tree (Algorithm 2) and the hallucination tree (Algorithm 3).

Part 1, all data sets at the full calibration size (same splits, same black box, only the algorithm differs):
    coverage, width, ISL, P.B.     split conformal, standard tree, hallucination tree; paired ISL difference hal - std
    change rate                    leave-one-out on `loo_points` calibration points, both trees
    trees fitted                   new fits Algorithm 3 needs for all test points when fitted trees are stored and reused (trees.AuthorsTree.radii)
    seconds                        split conformal | tree fit | test prediction, standard | test prediction, hallucination with stored trees (d) | with one fit per tight-cell point (c) |
                                   hallucination refitted for every test point (stored cell summaries reused) | hallucination fitted from scratch
                                   for every test point.  The last two are timed on `time_points` test points and scaled to all test points.
Part 2, runtime against (m, K_max) on `sweep_datasets`: m varied with K_max fixed, then K_max varied with m fixed.

All trees are the authors' DyadicSummaryCache.  Times are wall-clock seconds in one process; compare them as ratios.

    python AI_worked/run/reviewer_1_3.py            settings: LOCAL["reviewer_1_3"] in configure.py
Outputs in AI_worked/results/reviewer_1_3/:  table_std_vs_hal, table_cost, table_runtime_m, table_runtime_K  (.txt .csv .tex);  raw/*.json
"""
import _paths  # noqa: F401  (adds AI_worked/code to the import path)
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from core import baselines, data, metrics, report, runner, trees
from conformal_tree._utils.fast_dyadic import conformal_threshold

NAME = "reviewer_1_3"


def _save(path, rec):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, path)


def part1(args):
    cfg, ds, rep, path = args
    c = data.cell(cfg, ds, rep, "max")
    alpha, n_test = cfg["alpha"], len(c.yt)
    t0 = time.perf_counter()
    lo, up, sq = baselines.split(c, alpha)
    t_split = time.perf_counter() - t0
    rec = dict(row=data.LABEL[ds], dataset=ds, rep=rep, n=c.n, is_max=True, d=c.d, n_test=n_test, baselines={}, arms={},
               split={**metrics.interval_metrics(lo, up, c.yt, sq, alpha, cfg["pb"]), "sec": t_split})
    pts = np.sort(np.random.default_rng([cfg["seed"], rep, c.n, 104]).choice(c.n, min(cfg["loo_points"], c.n), replace=False))
    for arm_name, arm in cfg["arms"].items():
        sp = trees.spec(cfg, c, {**arm, "engine": "authors"})
        t0 = time.perf_counter()
        tree = trees.build(c.Xc, c.ts, c.dom, sp)
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        r, share = tree.radii(c.Xt, c.s, alpha)
        t_pred = time.perf_counter() - t0
        a = dict(K=sp.K, m=sp.m, leaves=int(tree.n_leaves), depth=tree.depth, sec_fit=t_fit, sec_pred=t_pred, refit_share=share,
                 **metrics.interval_metrics(c.pt - r, c.pt + r, c.yt, sq, alpha, cfg["pb"]))
        cnt = tree.loo(pts)
        a["loo"] = {k: (v / cnt["tried"] if k not in ("tried", "refits") else v) for k, v in cnt.items()}
        a.update(flagged_share=tree.last["flagged"] / n_test, fits=tree.last["fits"])
        if sp.hallucination:
            # (c) the earlier rule, on a fresh cache: one new fit for every test point in a tight cell of the calibration-only fit
            fresh = trees.build(c.Xc, c.ts, c.dom, sp)
            t0 = time.perf_counter()
            r_flag, _ = fresh.radii(c.Xt, c.s, alpha, reuse=False)
            a["sec_pred_flagged"] = time.perf_counter() - t0
            a["stored_agrees_flagged"] = bool(np.allclose(r_flag, r))
            # (b) a new fit for every test point, stored cell summaries reused (fresh cache); (a) a new cache for every test point
            k = min(cfg["time_points"], n_test)
            fresh = trees.build(c.Xc, c.ts, c.dom, sp)
            t0 = time.perf_counter()
            rn = [conformal_threshold(c.s[T.calibration_indices(T.hidden_leaf)], alpha) for T in (fresh.cache.fit(hidden_x=x) for x in c.Xt[:k])]
            a["sec_pred_every_point"] = (time.perf_counter() - t0) * n_test / k
            a["shortcut_agrees"] = bool(np.allclose(rn, r[:k]))       # the stored-tree rule must give the same intervals as fitting every time
            t0 = time.perf_counter()
            for x in c.Xt[:k]:
                trees._cache(c.Xc, c.ts, c.dom, sp).fit(hidden_x=x)
            a["sec_pred_from_scratch"] = (time.perf_counter() - t0) * n_test / k
        rec["arms"][arm_name] = a
    _save(path, rec)
    return rec


def part2(args):
    cfg, ds, rep, m, K, path = args
    c = data.cell(cfg, ds, rep, "max")
    alpha = cfg["alpha"]
    t0 = time.perf_counter()
    baselines.split(c, alpha)
    out = dict(dataset=ds, row=data.LABEL[ds], rep=rep, n=c.n, n_test=len(c.yt), m=m, sec_split=time.perf_counter() - t0)
    sp = trees.spec(cfg, c, {"m": m, "K": K, "engine": "authors", "hallucination": True})
    out["K"] = sp.K
    t0 = time.perf_counter()
    tree = trees.build(c.Xc, c.ts, c.dom, sp)
    out["sec_fit"] = time.perf_counter() - t0
    out["leaves"], out["depth"] = int(tree.n_leaves), tree.depth
    t0 = time.perf_counter()
    tree.sp = trees.Spec(**{**sp.__dict__, "hallucination": False})
    tree.radii(c.Xt, c.s, alpha)
    out["sec_pred_std"] = time.perf_counter() - t0
    tree.sp = sp
    t0 = time.perf_counter()
    r, out["refit_share"] = tree.radii(c.Xt, c.s, alpha)
    out["sec_pred_hal"] = time.perf_counter() - t0
    out["fits"], out["flagged_share"] = tree.last["fits"], tree.last["flagged"] / len(c.yt)
    fresh = trees.build(c.Xc, c.ts, c.dom, sp)
    t0 = time.perf_counter()
    r_flag, _ = fresh.radii(c.Xt, c.s, alpha, reuse=False)
    out["sec_pred_flagged"] = time.perf_counter() - t0
    out["agrees"] = bool(np.allclose(r, r_flag))
    _save(path, out)
    return out


def run_jobs(fn, jobs, n_proc, label):
    todo = [j for j in jobs if not j[-1].exists()]
    if todo:
        with Pool(max(1, n_proc)) as p:
            for rec in p.imap_unordered(fn, todo):
                print(f"  {label} {rec['row']:10s} rep {rec['rep']:2d}" + (f"  m={rec['m']} K={rec['K']}" if "m" in rec and "arms" not in rec else ""), flush=True)
    return [json.loads(j[-1].read_text()) for j in jobs]


if __name__ == "__main__":
    cfg, args = runner.cli(NAME, __doc__)
    out = runner.out_dir(cfg)
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    jobs1 = [(cfg, ds, rep, raw / f"full__{ds}__rep{rep}.json") for ds in cfg["datasets"] for rep in range(cfg["reps"])]
    sweep = [(m, "n//m" if False else None) for m in cfg["sweep_m"]]
    jobs2 = []
    for ds in cfg["sweep_datasets"]:
        for rep in range(cfg["sweep_reps"]):
            nmax = data.n_max(cfg, ds, rep)
            for m in cfg["sweep_m"]:
                jobs2.append((cfg, ds, rep, m, max(2, nmax // 20), raw / f"sweep_m__{ds}__rep{rep}__m{m}.json"))
            for K in cfg["sweep_K"]:
                jobs2.append((cfg, ds, rep, 20, K, raw / f"sweep_K__{ds}__rep{rep}__K{K}.json".replace("/", "_").replace("raw_", "raw/")))
    jobs2 = [(*j[:-1], raw / j[-1].name) for j in jobs2]
    if args.report_only:
        records = [json.loads(j[-1].read_text()) for j in jobs1 if j[-1].exists()]
        sweeps = [json.loads(j[-1].read_text()) for j in jobs2 if j[-1].exists()]
    else:
        records = run_jobs(part1, jobs1, cfg["jobs"], "part 1")
        sweeps = run_jobs(part2, jobs2, cfg["jobs"], "part 2")

    # ---------------- part 1 tables ----------------
    rate = "loo." + cfg["loo_definition"]
    perf, cost = [], []
    for (row, n), recs in report.groups(records).items():
        perf.append([row, n, recs[0]["d"], recs[0]["arms"]["std"]["K"],
                     report.pm(*report.stat(recs, "split", "isl")), report.pm(*report.stat(recs, "std", "isl")), report.pm(*report.stat(recs, "hal", "isl")),
                     report.pm(*report.paired(recs, "hal", "std", "isl"), 4, signed=True),
                     report.num(report.stat(recs, "split", "width")[0]), report.num(report.stat(recs, "std", "width")[0]), report.num(report.stat(recs, "hal", "width")[0]),
                     report.num(report.stat(recs, "split", "cov")[0]), report.num(report.stat(recs, "std", "cov")[0]), report.num(report.stat(recs, "hal", "cov")[0]),
                     report.num(report.stat(recs, "std", "pb")[0], 1, True), report.num(report.stat(recs, "hal", "pb")[0], 1, True),
                     report.pm(*report.stat(recs, "std", rate), 2, True), report.pm(*report.stat(recs, "hal", rate), 2, True)])
        g = lambda who, k: report.stat(recs, who, k)[0]
        s_fit, s_std, s_hal, s_flag = g("std", "sec_fit"), g("std", "sec_pred"), g("hal", "sec_pred"), g("hal", "sec_pred_flagged")
        s_every, s_scratch = g("hal", "sec_pred_every_point"), g("hal", "sec_pred_from_scratch")
        ok = all(r["arms"]["hal"]["shortcut_agrees"] and r["arms"]["hal"]["stored_agrees_flagged"] for r in recs)
        cost.append([row, n, recs[0]["n_test"], report.num(g("hal", "fits"), 1), report.num(g("hal", "refit_share"), 1, True), report.num(g("hal", "flagged_share"), 1, True),
                     f"{1000 * g('split', 'sec'):.2f}", report.num(s_fit, 3), report.num(s_std, 3), report.num(s_hal, 3), report.num(s_flag, 3),
                     report.num(s_every, 2), report.num(s_scratch, 1),
                     report.num((s_fit + s_hal) / (s_fit + s_std), 1), report.num((s_fit + s_flag) / (s_fit + s_std), 1),
                     report.num((s_fit + s_every) / (s_fit + s_std), 0), report.num((s_fit + s_scratch) / (s_fit + s_std), 0), "yes" if ok else "NO"])
    print("\n" + report.write_table(out / "table_std_vs_hal",
                                     ["Data", "n", "d", "K_max", "ISL split", "ISL std", "ISL hal", "hal - std", "width split", "width std", "width hal",
                                      "cov split", "cov std", "cov hal", "P.B. std %", "P.B. hal %", "change std %", "change hal %"], perf,
                                     f"Split conformal, standard tree (Algorithm 2) and hallucination tree (Algorithm 3) at the full calibration size; mean (SE) over {cfg['reps']} random splits."))
    print(report.write_table(out / "table_cost",
                             ["Data", "n", "test points", "trees fitted", "trees fitted %", "in a tight cell %", "split (ms)", "tree fit (s)", "predict Alg.2 (s)",
                              "Alg.3 (d) stored trees (s)", "Alg.3 (c) tight-cell points (s)", "Alg.3 (b) every point (s)", "Alg.3 (a) from scratch (s)",
                              "(d) / Alg.2", "(c) / Alg.2", "(b) / Alg.2", "(a) / Alg.2", "same intervals"], cost,
                             "Seconds per random split (mean).  The first tree fit is common to both algorithms.  Algorithm 3 in four implementations with identical intervals: "
                             "(a) a new tree from scratch for every test point; (b) a new fit for every test point, stored cell summaries reused; "
                             "(c) a new fit only for test points in a child cell with m - 1 calibration points of the first fit; "
                             "(d) fitted trees are stored and reused, a new fit only when no stored tree matches (the default).  "
                             f"(a) and (b) are timed on {cfg['time_points']} test points and scaled.  'trees fitted' counts the new fits of (d) beyond the first.  "
                             "Ratios compare first fit + prediction of all test points.  'same intervals': (d) = (c) on all test points and (d) = (b) on the timed ones."))

    # ---------------- part 2 tables ----------------
    for key, var, values in (("m", "m", cfg["sweep_m"]), ("K", "K", cfg["sweep_K"])):
        rows = []
        for ds in cfg["sweep_datasets"]:
            for v in values:
                rs = [r for r in sweeps if r["dataset"] == ds and ((key == "m" and r["m"] == v and r["K"] == max(2, r["n"] // 20)) or
                                                                   (key == "K" and r["m"] == 20 and r["K"] == (max(2, r["n"] // 20) if v == "n//m" else v)))]
                if not rs:
                    continue
                mean = lambda k: float(np.mean([r[k] for r in rs]))
                rows.append([data.LABEL[ds], rs[0]["n"], rs[0]["m"], rs[0]["K"], report.num(mean("leaves"), 1), report.num(mean("depth"), 1),
                             f"{1000 * mean('sec_split'):.2f}", report.num(mean("sec_fit"), 3), report.num(mean("sec_pred_std"), 3),
                             report.num(mean("sec_pred_hal"), 3), report.num(mean("sec_pred_flagged"), 3), report.num(mean("fits"), 1),
                             report.num(mean("refit_share"), 1, True), report.num(mean("flagged_share"), 1, True),
                             "yes" if all(r["agrees"] for r in rs) else "NO"])
        fixed = "K_max = max(2, n // 20)" if key == "m" else "m = 20"
        print(report.write_table(out / f"table_runtime_{key}", ["Data", "n", "m", "K_max", "leaves", "depth", "split (ms)", "tree fit (s)", "predict Alg.2 (s)",
                                                                 "Alg.3 stored trees (s)", "Alg.3 tight-cell points (s)", "trees fitted", "trees fitted %",
                                                                 "in a tight cell %", "same intervals"], rows,
                                 f"Runtime against {var} ({fixed}, eta = {cfg['eta']['range']}), mean of {cfg['sweep_reps']} random splits, full calibration size, all test points."))
    print(f"written to {out}")
