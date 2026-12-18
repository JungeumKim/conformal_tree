"""Reviewer 1, Comment 1 (text)  ->  "In the regression benchmarks the two criteria gave the same interval score loss up to standard error."

Conformal Tree with the range criterion and with the maximum ("max" = top1) criterion on the same random splits, full calibration size.

    python AI_worked/run/reviewer_1_1_criteria.py   settings: LOCAL["reviewer_1_1_criteria"] in configure.py

Outputs in AI_worked/results/reviewer_1_1_criteria/:  table_criteria.txt / .csv / .tex
"""
import _paths  # noqa: F401  (adds AI_worked/code to the import path)
from core import report, runner

NAME = "reviewer_1_1_criteria"

if __name__ == "__main__":
    cfg, args = runner.cli(NAME, __doc__)
    records = runner.run(cfg, performance=True, stability=False, report_only=args.report_only)
    out = runner.out_dir(cfg)
    rows = []
    for (row, n), recs in report.groups(records).items():
        d = report.paired(recs, "max", "range", "isl")
        rows.append([row, n, recs[0]["arms"]["range"]["K"], report.pm(*report.stat(recs, "split", "isl")), report.pm(*report.stat(recs, "range", "isl")),
                     report.pm(*report.stat(recs, "max", "isl")), report.pm(*d, 4, signed=True), report.verdict(*d) or "-",
                     report.num(report.stat(recs, "range", "cov")[0]), report.num(report.stat(recs, "max", "cov")[0]),
                     report.num(report.stat(recs, "range", "leaves")[0], 1), report.num(report.stat(recs, "max", "leaves")[0], 1)])
    t = (f"Range against maximum criterion, {'Algorithm 3' if cfg['hallucination'] else 'Algorithm 2'}, K_max = {cfg['K']}, "
         f"mean (SE) over {cfg['reps']} random splits; 'max - range' is paired (win/tie/loss of max at 2 SE).")
    print("\n" + report.write_table(out / "table_criteria", ["Data", "n", "K_max", "ISL split", "ISL range", "ISL max", "max - range", "max vs range",
                                                             "cov range", "cov max", "leaves range", "leaves max"], rows, t))
    print(f"written to {out}")
