"""Reviewer 3, Comment 8  ->  Figures R3 and R4: 20 repetitions with standard errors, along the calibration size n.

Split conformal, Conformal Tree (Algorithm 3), the LW tree and the CQR tree on the same random splits, for every n of n_grid.  The LW tree and
the CQR tree are the authors' functions; they fit on a random half of the n calibration points and calibrate on the other half.  No tuning:
m = 20, K_max = max(2, n // 20) for Conformal Tree and max(2, (n / 2) // 20) for the half-sample trees.

    python AI_worked/run/reviewer_3_8.py            settings: LOCAL["reviewer_3_8"] in configure.py

Outputs in AI_worked/results/reviewer_3_8/:
    benchmark_by_n_1.pdf / .png, benchmark_by_n_2.pdf / .png   the letter's Figures R3 and R4
    table_full_n.txt / .csv / .tex      mean (SE) at the full calibration size: ISL, width, coverage, P.B.
    table_vs_split.txt / .csv / .tex    paired ISL difference against split conformal at the full calibration size
    table_by_n.txt / .csv               ISL, P.B. and coverage of every method at every n
"""
import _paths  # noqa: F401  (adds AI_worked/code to the import path)
from core import report, runner

NAME = "reviewer_3_8"

if __name__ == "__main__":
    cfg, args = runner.cli(NAME, __doc__)
    records = runner.run(cfg, performance=True, stability=True, report_only=args.report_only)
    out = runner.out_dir(cfg)
    ct = next(iter(cfg["arms"]))
    who = ["split", ct] + cfg["baselines"]
    names = {"split": "Split", ct: "Conf. Tree", **report.LETTER_NAMES}
    full, vs, by_n = [], [], []
    for (row, n), recs in report.groups(records).items():
        by_n.append([row, n] + [report.num(report.stat(recs, w, "isl")[0]) for w in who] + [report.num(report.stat(recs, w, "pb")[0], 1, True) for w in who[1:]]
                    + [report.num(report.stat(recs, w, "cov")[0]) for w in who])
        if not recs[0]["is_max"]:
            continue
        for w in who:
            full.append([row if w == "split" else "", n if w == "split" else "", names.get(w, w), report.pm(*report.stat(recs, w, "width")),
                         report.pm(*report.stat(recs, w, "cov")), report.pm(*report.stat(recs, w, "isl")), "-" if w == "split" else report.pm(*report.stat(recs, w, "pb"))])
        for w in who[1:]:
            m, s = report.paired(recs, w, "split", "isl")
            base = report.stat(recs, "split", "isl")[0]
            vs.append([row, n, names.get(w, w), report.pm(m, s, 4, signed=True), report.num(100 * m / base, 1) + "%", report.num(abs(m) / s if s else 0, 1),
                       report.verdict(m, s) or "-"])
    t = f"mean (SE) over {cfg['reps']} random splits, alpha = {cfg['alpha']}, m = {cfg['m']}, no tuning"
    print("\n" + report.write_table(out / "table_full_n", ["Data", "n", "Method", "Width", "Coverage", "ISL", "P.B."], full, "Full calibration size; " + t))
    print(report.write_table(out / "table_vs_split", ["Data", "n", "Method", "ISL - split ISL (SE)", "% of split", "|diff| / SE", "vs split"], vs,
                             "Paired difference against split conformal at the full calibration size (win = lower ISL by more than 2 SE)."))
    report.write_table(out / "table_by_n", ["Data", "n"] + [f"ISL {names.get(w, w)}" for w in who] + [f"P.B. {names.get(w, w)}" for w in who[1:]]
                       + [f"cov {names.get(w, w)}" for w in who], by_n, "Every calibration size; " + t)
    for k, group in enumerate(cfg["figures"], 1):
        group = [d for d in group if d in cfg["datasets"]]
        if group:
            report.letter_figure(out / f"benchmark_by_n_{k}", records, group, ct, cfg["baselines"], cfg["alpha"], rate="loo." + cfg["loo_definition"])
    print(f"written to {out}")
