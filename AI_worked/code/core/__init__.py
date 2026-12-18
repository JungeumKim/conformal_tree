"""Shared experiment code (AI-written).  Every script in AI_worked/run/ imports from here; the authors' packages conformal_tree/ and
benchmarks/ are imported and never modified.

    data.py        black box, splits, calibration subsets, tie jitter        (authors' fit_model and perturb_ties)
    trees.py       the tree variants behind one interface                    (authors' DyadicSummaryCache, or the AI-written C engine)
    baselines.py   split conformal and the 50:50 competitors                 (authors' LW tree and CQR tree; the others are AI-written)
    metrics.py     coverage, width, ISL, P.B., worst-case delta
    runner.py      runs (row, repetition, n) cells in parallel, saves each cell, resumes
    report.py      tables (txt, csv, tex) and figures from the saved cells
"""
import os
import sys
from pathlib import Path

AIW = Path(__file__).resolve().parents[2]           # .../AI_worked
ROOT = AIW.parent                                   # repository root (holds the authors' conformal_tree/ and benchmarks/)
for p in (str(ROOT), str(AIW / "code")):
    if p not in sys.path:
        sys.path.insert(0, p)


def results_root():
    """Where results are written and read: AI_worked/results/, or the folder named by the environment variable CT_RESULTS."""
    r = Path(os.environ.get("CT_RESULTS", AIW / "results"))
    return r if r.is_absolute() else AIW / r
