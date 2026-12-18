"""Runs an experiment: every (row, repetition, n) cell, in parallel, one saved file per cell.

    records = runner.run(cfg, performance=True, stability=True)

A cell that is already saved is not recomputed, so an interrupted run continues where it stopped.  Saved cells are kept per settings:
they live in results/<name>/raw/<hash of the settings>/, so changing configure.py never mixes old and new numbers.

One record (= one cell):
    row, dataset, rep, n, is_max, d, n_test
    split      {cov, width, isl, pb}
    arms       {arm name: {cut, criterion, eta, m, K, hallucination, engine, leaves, delta_worst,
                           cov, width, isl, pb, refit_share,                      (performance)
                           loo: {leaf, tree, [leaf_region, tree_region], tried, refits}}}   (stability; rates, not counts)
    baselines  {name: {cov, width, isl, pb, ...}}
"""
import argparse
import hashlib
import json
import os
import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import configure
from . import ROOT, baselines, data, metrics, results_root, trees

NOT_IN_HASH = ("jobs", "tag", "name", "datasets", "reps", "n_grid", "loo_definition")


def cli(name, description):
    """The command line shared by all entry scripts.  Returns (cfg, args)."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", action="store_true", help="print the settings and stop")
    ap.add_argument("--quick", action="store_true", help="small run to see that everything works (not a result)")
    ap.add_argument("--report-only", action="store_true", help="rebuild tables and figures from saved cells; run nothing")
    ap.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="one-off overrides of configure.py, e.g. --set criterion=top1 reps=5")
    ap.add_argument("--tag", help="suffix of the output folder, e.g. --tag top1")
    a = ap.parse_args()
    over = configure.parse_set(a.set)
    if a.tag:
        over["tag"] = a.tag
    cfg = configure.get(name, over, quick=a.quick)
    print(configure.describe(cfg), flush=True)
    if a.show:
        raise SystemExit(0)
    return cfg, a


def out_dir(cfg):
    d = results_root() / (cfg["name"] + ("__" + cfg["tag"] if cfg["tag"] else ""))
    d.mkdir(parents=True, exist_ok=True)
    return d


def rows_of(cfg):
    return cfg.get("rows") or [dict(label=data.LABEL[ds], dataset=ds) for ds in cfg["datasets"]]


def _raw_dir(cfg, flags):
    key = {k: v for k, v in cfg.items() if k not in NOT_IN_HASH}
    h = hashlib.sha1(json.dumps([key, flags], sort_keys=True, default=str).encode()).hexdigest()[:10]
    d = out_dir(cfg) / "raw" / h
    d.mkdir(parents=True, exist_ok=True)
    return d


def _slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def _sizes(cfg, row):
    """The calibration sizes of a row: [(n, is_max)], without repeats and without sizes above the data."""
    if row["dataset"] in data.CLASSIFICATION:
        return [(None, True)]
    N = data.n_max(cfg, row["dataset"])
    seen, out = set(), []
    for g in cfg["n_grid"]:
        n = N if g == "max" else int(g)
        if n <= N and n not in seen:
            seen.add(n)
            out.append((n, n == N))
    return out


def _one_cell(cfg, row, rep, n, is_max, performance, stability):
    c = data.cell(cfg, row["dataset"], rep, "max" if is_max else n)
    alpha = cfg["alpha"]
    rec = dict(row=row["label"], dataset=row["dataset"], rep=rep, n=c.n, is_max=is_max, d=c.d, arms={}, baselines={})
    has_test = c.Xt is not None and performance
    if has_test:
        lo, up, sq = baselines.split(c, alpha)
        rec["n_test"] = int(len(c.yt))
        rec["split"] = metrics.interval_metrics(lo, up, c.yt, sq, alpha, cfg["pb"])
    if stability:
        want = cfg["loo_points"]
        points = np.arange(c.n) if want == "all" or want >= c.n else np.sort(np.random.default_rng([cfg["seed"], rep, c.n, 104]).choice(c.n, want, replace=False))
    for arm_name, arm in cfg["arms"].items():
        sp = trees.spec(cfg, c, arm, row)
        tree = trees.build(c.Xc, c.ts, c.dom, sp)
        a = dict(cut=sp.cut, criterion=sp.criterion, eta=sp.eta, m=sp.m, K=sp.K, hallucination=sp.hallucination, engine=sp.engine,
                 leaves=int(tree.n_leaves), depth=getattr(tree, "depth", None), delta_worst=metrics.worst_case_delta(c.n, c.d, sp.m, sp.K, sp.hallucination, sp.criterion))
        if has_test:
            r, share = tree.radii(c.Xt, c.s, alpha)
            a.update(metrics.interval_metrics(c.pt - r, c.pt + r, c.yt, sq, alpha, cfg["pb"]), refit_share=share)
        if stability:
            cnt = tree.loo(points)
            a["loo"] = {k: (v / cnt["tried"] if k not in ("tried", "refits") else v) for k, v in cnt.items()}
        rec["arms"][arm_name] = a
    if has_test and cfg["baselines"]:
        first_arm = next(iter(cfg["arms"].values()), {})
        for name, (lo, up, info) in baselines.run(cfg, c, cfg["baselines"], first_arm).items():
            rec["baselines"][name] = {**metrics.interval_metrics(lo, up, c.yt, sq, alpha, cfg["pb"]), **info}
    return rec


def _job(args):
    cfg, raw, row, rep, performance, stability = args
    t0, done = time.time(), 0
    for n, is_max in _sizes(cfg, row):
        f = Path(raw) / f"{_slug(row['label'])}__rep{rep}__n{n}.json"
        if f.exists():
            continue
        rec = _one_cell(cfg, row, rep, n, is_max, performance, stability)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, f)
        done += 1
    return row["label"], rep, done, time.time() - t0


def run(cfg, performance=True, stability=False, report_only=False):
    """Computes the missing cells and returns all records of this experiment."""
    flags = dict(performance=performance, stability=stability)
    raw = _raw_dir(cfg, flags)
    rows = rows_of(cfg)
    (out_dir(cfg) / "settings_used.txt").write_text(configure.describe(cfg) + f"\n\nsaved cells: raw/{raw.name}/\n")
    if not report_only:
        trees.compile_c()
        size = {r["label"]: (0 if r["dataset"] in data.CLASSIFICATION else data.n_max(cfg, r["dataset"])) for r in rows}
        jobs = [(cfg, str(raw), r, rep, performance, stability) for r in sorted(rows, key=lambda r: -size[r["label"]]) for rep in range(cfg["reps"])]
        t0 = time.time()
        with Pool(max(1, min(cfg["jobs"], len(jobs)))) as p:
            for label, rep, done, sec in p.imap_unordered(_job, jobs, chunksize=1):
                if done:
                    print(f"  {label:32s} rep {rep:2d}   {done} cell(s)   {sec:6.1f}s", flush=True)
        print(f"finished in {time.time() - t0:.0f}s", flush=True)
    records = []
    for r in rows:
        for rep in range(cfg["reps"]):
            records += [json.loads(f.read_text()) for f in sorted(raw.glob(f"{_slug(r['label'])}__rep{rep}__n*.json"))]
    if not records:
        raise SystemExit("no saved cells for these settings; run without --report-only")
    return records
