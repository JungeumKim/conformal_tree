"""Reviewer 3, Comment 8 (AI application)  ->  the table of prediction intervals for LLM training results.

The experiment itself is AI_worked/code/llm_training/ (written in another AI session; see its README.md).  It carries its own copy of
the authors' files it needs (llm_training/authors/; fast_dyadic.py and regression_benchmark_20_trials.py are byte-identical to the
repository's) and the data of the three source studies (llm_training/data/).  This script runs it:
    run.py         point predictors, split conformal, CART 50:50, LW tree, CQR tree and Conformal Tree (Algorithm 3, m = 10, 20 repetitions
                   of the half splits per test run)
    summarize.py   summary.csv and the per-test-run files
    verify.py      recomputes the LW and CQR intervals from the saved splits and checks them
and then writes the letter's table (mean and standard error over test runs; * = lowest ISL) as table_llm.{txt,csv,tex}.

    python AI_worked/run/reviewer_3_8_llm.py                 everything (about 10 to 20 minutes on two cores)
    python AI_worked/run/reviewer_3_8_llm.py --report-only   rebuild the tables from the saved intervals
    python AI_worked/run/reviewer_3_8_llm.py --table DIR     only the letter's table, from DIR/by_id.csv
Outputs in AI_worked/results/reviewer_3_8_llm/.
"""
import _paths  # noqa: F401  (adds AI_worked/code to the import path)
import os
import subprocess
import sys

from core import AIW, results_root

HERE = AIW / "code" / "llm_training"
OUT = results_root() / "reviewer_3_8_llm"

LABELS = {"RegMix_internal": ("RegMix", 44), "DCLM_33": ("Apple-DCLM", 32), "C4_internal": ("Apple-C4", 30), "Gadre_86": ("Gadre", 85)}
METHODS = [("Split", "Split"), ("LW", "LW"), ("CQR", "CQR"), ("CT", "Conf. Tree")]


def letter_table(res_dir):
    """Table R8 of the letter from res_dir/by_id.csv (one row per test run, averaged over the 20 repetitions)."""
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from core import report
    d = pd.read_csv(Path(res_dir) / "by_id.csv")
    ms = lambda g, m, col, k: (k * g[g.method == m][col].mean(), k * g[g.method == m][col].std(ddof=1) / np.sqrt((g.method == m).sum()))
    rows = []
    for key, (name, n) in LABELS.items():
        g = d[d.dataset == key]
        isl = {m: ms(g, m, "isl", 1) for m, _ in METHODS}
        best = min(isl, key=lambda m: isl[m][0])
        rows.append([name, n, g.id.nunique()]
                    + [("*" if m == best else "") + f"{isl[m][0]:.3f} ({isl[m][1]:.3f})" for m, _ in METHODS]
                    + ["%.1f%% (%.1f)" % ms(g, m, "shorter", 100) for m, _ in METHODS[1:]]
                    + ["%.1f%% (%.1f)" % ms(g, m, "covered", 100) for m, _ in METHODS])
    head = ["Data", "n", "runs"] + [f"ISL {l}" for _, l in METHODS] + [f"P.B. {l}" for _, l in METHODS[1:]] + [f"Coverage {l}" for _, l in METHODS]
    print(report.write_table(Path(res_dir) / "table_llm", head, rows,
                             "Table R8. alpha = 0.1, m = 10; mean over test runs (standard error of the mean over test runs); * = lowest ISL."))


if __name__ == "__main__":
    if "--table" in sys.argv:
        letter_table(sys.argv[sys.argv.index("--table") + 1])
        raise SystemExit(0)
    OUT.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "LLM_OUT": str(OUT)}
    report_only = "--report-only" in sys.argv or "--summary" in sys.argv
    steps = ["summarize.py"] if report_only else ["run.py", "summarize.py", "verify.py"]
    for step in steps:
        print(f"== {step}", flush=True)
        subprocess.run([sys.executable, "-B", step], cwd=HERE, env=env, check=True)
    letter_table(OUT)
    print(f"written to {OUT}")
