"""Reviewer 1, Comment 1  ->  Table R1.

For every experiment of the paper: (n, d, m, K_max), and for the standard tree (Algorithm 2) and the hallucination tree (Algorithm 3), each with
the range and the maximum ("max" = top1) split criterion:
    delta_worst   the worst-case bound on P{tree(D_1:n) != tree(D_1:n+1)}   (core/metrics.py, worst_case_delta)
    p_LOOV        the leave-one-out estimate of the same probability: the share of calibration points j for which removing (X_j, S_j)
                  (hiding only S_j for Algorithm 3) and refitting changes the set of leaf regions.  All n points, mean over random splits.

    python AI_worked/run/reviewer_1_1.py            settings: LOCAL["reviewer_1_1"] in configure.py

Outputs in AI_worked/results/reviewer_1_1/:
    table_R1.txt / .csv / .tex      the table of the letter (two rows per experiment: std and hal)
    table_R1_details.txt / .csv     standard errors over splits, the largest value over splits, average number of leaves
"""
import _paths  # noqa: F401  (adds AI_worked/code to the import path)
from core import report, runner

NAME = "reviewer_1_1"

if __name__ == "__main__":
    cfg, args = runner.cli(NAME, __doc__)
    records = runner.run(cfg, performance=False, stability=True, report_only=args.report_only)
    out, rate = runner.out_dir(cfg), "loo." + cfg["loo_definition"]
    main, detail = [], []
    for (row, n), recs in report.groups(records).items():
        r0 = recs[0]
        for alg in ("std", "hal"):
            rng, mx = f"{alg}, range", f"{alg}, max"
            main.append([row if alg == "std" else "", n if alg == "std" else "", r0["d"] if alg == "std" else "",
                         r0["arms"][rng]["m"] if alg == "std" else "", r0["arms"][rng]["K"] if alg == "std" else "", alg,
                         report.num(r0["arms"][rng]["delta_worst"]), report.num(r0["arms"][mx]["delta_worst"]),
                         report.num(report.stat(recs, rng, rate)[0], 4), report.num(report.stat(recs, mx, rate)[0], 4)])
            for arm in (rng, mx):
                detail.append([row, n, arm, len(recs), report.pm(*report.stat(recs, arm, rate), 4),
                               report.num(max(report.value(r, arm, rate) for r in recs), 4), report.num(report.stat(recs, arm, "leaves")[0], 1)])
    title = (f"Table R1. Worst-case bound delta_worst and leave-one-out estimate p_LOOV ({cfg['loo_definition']}) of the tree change probability; "
             f"p_LOOV is the mean over {cfg['reps']} random splits.")
    print("\n" + report.write_table(out / "table_R1", ["Experiment", "n", "d", "m", "K_max", "Alg.", "delta range", "delta max", "p_LOOV range", "p_LOOV max"],
                                     main, title))
    print(report.write_table(out / "table_R1_details", ["Experiment", "n", "tree", "splits", "p_LOOV (SE)", "largest", "avg. leaves"], detail,
                             "Details: standard error over random splits, largest value over splits, average number of leaves."))
    print(f"written to {out}")
