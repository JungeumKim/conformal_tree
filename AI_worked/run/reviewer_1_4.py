"""Reviewer 1, Comment 4 and Reviewer 2, Comment (ii)  ->  Table R3 (ablation of the three design choices).

Four trees on the same splits; each differs from "All" (dyadic cuts + range criterion + hallucination) in one choice:
    Range -> Variance            split criterion SSE instead of range (eta = 0.01, see configure.py)
    Hallucination -> Standard    Algorithm 2 instead of Algorithm 3
    Dyadic -> Free split         cuts between any two observed values (CART positions) instead of the cell midpoint
"All" and "Hallucination -> Standard" use the authors' DyadicSummaryCache; the other two use the AI-written C engine (core/ctree.c).

    python AI_worked/run/reviewer_1_4.py            settings: LOCAL["reviewer_1_4"] in configure.py

Outputs in AI_worked/results/reviewer_1_4/:
    table_ablation_full_n.txt / .csv / .tex     change rate and P.B. at the full calibration size (the letter's Table R3)
    table_ablation_details.txt / .csv / .tex    the same with ISL, coverage, leaves and standard errors
    table_by_n.txt / .csv                 every calibration size of n_grid
    figure_change_rate_by_n.pdf, figure_pb_by_n.pdf
"""
import _paths  # noqa: F401  (adds AI_worked/code to the import path)
from core import report, runner

NAME = "reviewer_1_4"

if __name__ == "__main__":
    cfg, args = runner.cli(NAME, __doc__)
    records = runner.run(cfg, performance=True, stability=True, report_only=args.report_only)
    out, arms, rate = runner.out_dir(cfg), list(cfg["arms"]), "loo." + cfg["loo_definition"]
    main, detail, by_n = [], [], []
    for (row, n), recs in report.groups(records).items():
        ch = [report.num(report.stat(recs, a, rate)[0], 1, True) for a in arms]
        pb = [report.num(report.stat(recs, a, "pb")[0], 1, True) for a in arms]
        by_n.append([row, n] + ch + pb)
        if recs[0]["is_max"]:
            main.append([row, recs[0]["d"], n] + ch + pb)
            for a in arms:
                detail.append([row, n, a, report.pm(*report.stat(recs, a, rate), 2, True), report.pm(*report.stat(recs, a, "pb"), 1, True),
                               report.pm(*report.stat(recs, a, "isl")), report.num(report.stat(recs, a, "cov")[0]), report.num(report.stat(recs, a, "leaves")[0], 1)])
    head = [f"change: {a}" for a in arms] + [f"P.B.: {a}" for a in arms]
    t = (f"Leave-one-out change rate (%, {cfg['loo_definition']}, {cfg['loo_points']} points per split) and P.B. (%, {cfg['pb']}); "
         f"m = {cfg['m']}, K_max = {cfg['K']}, mean over {cfg['reps']} random splits.")
    print("\n" + report.write_table(out / "table_ablation_full_n", ["Data", "d", "n"] + head, main, "Full calibration size. " + t))
    report.write_table(out / "table_ablation_details", ["Data", "n", "tree", "change % (SE)", "P.B. % (SE)", "ISL (SE)", "coverage", "leaves"], detail, "Full calibration size, with SE.")
    report.write_table(out / "table_by_n", ["Data", "n"] + head, by_n, "All calibration sizes. " + t)
    for metric, label, f in ((rate, "change rate (%)", "figure_change_rate_by_n.pdf"), ("pb", "P.B. (%)", "figure_pb_by_n.pdf")):
        report.curves(out / f, records, {a: (lambda rs, a=a, m=metric: report.stat(rs, a, m)) for a in arms}, label, pct=True)
    print(f"written to {out}")
