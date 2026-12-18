"""Reviewer 1, Comment 6  ->  sensitivity to the minimum improvement threshold eta.

Conformal Tree with eta = 0, 0.025, 0.05, 0.1 on the same data splits, at the full calibration size.

    python AI_worked/run/reviewer_1_6.py            settings: LOCAL["reviewer_1_6"] in configure.py

Outputs in AI_worked/results/reviewer_1_6/:  table_eta.txt / .csv / .tex  (mean and standard error),  table_eta_vs_zero.txt / .csv / .tex  (paired change against eta = 0)
"""
import _paths  # noqa: F401  (adds AI_worked/code to the import path)
from core import report, runner

NAME = "reviewer_1_6"

if __name__ == "__main__":
    cfg, args = runner.cli(NAME, __doc__)
    records = runner.run(cfg, performance=True, stability=False, report_only=args.report_only)
    out, arms = runner.out_dir(cfg), list(cfg["arms"])
    main, diff = [], []
    for (row, n), recs in report.groups(records).items():
        for i, a in enumerate(arms):
            main.append([row if i == 0 else "", n if i == 0 else "", a.replace("eta = ", ""), report.pm(*report.stat(recs, a, "cov")), report.pm(*report.stat(recs, a, "width")),
                         report.pm(*report.stat(recs, a, "isl")), report.pm(*report.stat(recs, a, "pb")), report.num(report.stat(recs, a, "leaves")[0], 1), report.num(report.stat(recs, a, "depth")[0], 2)])
            if i:
                diff.append([row, a.replace("eta = ", ""), report.pm(*report.paired(recs, a, arms[0], "isl"), 4, signed=True),
                             report.pm(*report.paired(recs, a, arms[0], "width"), 4, signed=True), report.pm(*report.paired(recs, a, arms[0], "cov"), 4, signed=True)])
    alg = "Algorithm 3 (hallucination)" if cfg["hallucination"] else "Algorithm 2 (standard)"
    t = f"Sensitivity to eta, {alg}, alpha = {cfg['alpha']}, m = {cfg['m']}, K = {cfg['K']}, P.B. {cfg['pb']}; mean (SE) over {cfg['reps']} random splits."
    print("\n" + report.write_table(out / "table_eta", ["Data", "n", "eta", "Coverage", "Width", "ISL", "P.B.", "Avg. leaves", "Avg. depth"], main, t))
    print(report.write_table(out / "table_eta_vs_zero", ["Data", "eta", "ISL - ISL(eta=0)", "Width - Width(eta=0)", "Cov - Cov(eta=0)"], diff, "Paired change against eta = 0 (SE)."))
    print(f"written to {out}")
