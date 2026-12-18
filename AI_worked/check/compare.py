"""Cell-by-cell comparison of result tables.

    python AI_worked/check/compare.py
        compares AI_worked/results/ with the numbers of the letter (AI_worked/letter_values/*.csv) and writes AI_worked/check/REPORT.md
    python AI_worked/check/compare.py --results DIR
        the same for another results folder (for example the output of check/reproduce_all.py)
    python AI_worked/check/compare.py --results DIR --against AI_worked/results
        compares two results folders with each other (your rerun against the results shipped here)

A cell is
    same       the result, rounded to the number of decimals printed in the reference, equals the reference
    differs    otherwise; the report lists both values and the difference
    timing     a time in seconds or a ratio of times: reported, never judged (it depends on the computer)
    missing    the result has no such row (for example a data set that was not run)
Written by an AI.  It only reads csv files; it runs no experiment.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

AIW = Path(__file__).resolve().parents[1]
NUM = re.compile(r"[-+]?\d*\.?\d+")


def first_number(x):
    """'*3.128 (0.296)' -> ('3.128', 3.128); '47.7% (4.5)' -> ('47.7', 47.7); '-' -> (None, None)."""
    m = NUM.search(str(x).replace(",", ""))
    return (m.group(0), float(m.group(0))) if m else (None, None)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# ---- one function per table: builds, from a results folder, a table in the layout of the letter's reference file -------------------------
def t_R1(res):
    d = read(res / "reviewer_1_1" / "table_R1.csv")
    d["Experiment"] = d["Experiment"].replace("", pd.NA).ffill()
    return d[["Experiment", "Alg.", "delta range", "delta max", "p_LOOV range", "p_LOOV max"]]


def t_R3(res):
    rows = []
    m_tab, k_tab = read(res / "reviewer_1_3" / "table_runtime_m.csv"), read(res / "reviewer_1_3" / "table_runtime_K.csv")
    def total(tab, data, m, K):
        r = tab[(tab.Data == data) & (tab.m == str(m)) & (tab.K_max == str(K))]
        if r.empty:
            return "", ""
        r = r.iloc[0]
        fit = float(r["tree fit (s)"])
        return f"{fit + float(r['predict Alg.2 (s)']):.3f}", f"{fit + float(r['Alg.3 stored trees (s)']):.3f}"
    K0 = {d: m_tab[m_tab.Data == d].K_max.iloc[0] for d in ("bike", "community")}
    for m, K in ((10, "K0"), (20, "K0"), (40, "K0"), (80, "K0"), (20, 4), (20, 16)):
        tab = m_tab if K == "K0" else k_tab
        b, c = total(tab, "bike", m, K0["bike"] if K == "K0" else K), total(tab, "community", m, K0["community"] if K == "K0" else K)
        rows.append([str(m), str(K), b[0], b[1], c[0], c[1]])
    return pd.DataFrame(rows, columns=["m", "K_max", "bike Alg. 2", "bike Alg. 3", "community Alg. 2", "community Alg. 3"])


def t_R4(res):
    d = read(res / "reviewer_1_4" / "table_ablation_full_n.csv")
    return d.drop(columns=["d", "n"])


def t_R6(res):
    d = read(res / "reviewer_1_6" / "table_eta.csv")
    d["Data"] = d["Data"].replace("", pd.NA).ffill()
    return d.drop(columns=["n"])


def t_R9(res):
    return read(res / "reviewer_3_8_llm" / "table_llm.csv")


def t_R10(res):
    d = read(res / "reviewer_1_3" / "table_cost.csv")
    return pd.DataFrame({"Data": d["Data"], "test points": d["test points"], "tree fit (s)": d["tree fit (s)"], "predict Alg.2 (s)": d["predict Alg.2 (s)"],
                         "predict Alg.3 (s)": d["Alg.3 (d) stored trees (s)"], "trees fitted": d["trees fitted"], "Alg.3 / Alg.2": d["(d) / Alg.2"],
                         "every point / Alg.2": d["(b) / Alg.2"], "from scratch / Alg.2": d["(a) / Alg.2"]})


TIMING = lambda c: "(s)" in c or "/ Alg.2" in c or "Alg. 2" in c or "Alg. 3" in c
TABLES = [  # (title, letter file, builder, key columns, timing-column test, note)
    ("Table R1: worst-case bound and leave-one-out estimate (Reviewer 1, Comment 1)", "table_R1_delta_and_pLOOV.csv", t_R1, ["Experiment", "Alg."], None,
     "run/reviewer_1_1.py.  The two Section 4.1 rows of the letter came from the benchmark pipeline; the paper's own Section 4.1 setting is run/reviewer_1_1_sec41.py."),
    ("Table R3: runtime against m and K_max (Reviewer 1, Comment 3)", "table_R3_runtime_m_K.csv", t_R3, ["m", "K_max"], TIMING, "run/reviewer_1_3.py, part 2.  Seconds: fit + prediction."),
    ("Table R4: ablation (Reviewer 1, Comment 4)", "table_R4_ablation.csv", t_R4, ["Data"], None,
     "run/reviewer_1_4.py.  The letter's numbers came from an earlier script and another scikit-learn version (see README)."),
    ("Table R6: sensitivity to eta, Algorithm 3 (Reviewer 1, Comment 6)", "table_R6_eta_Algorithm3_proposed.csv", t_R6, ["Data", "eta"], None,
     "run/reviewer_1_6.py.  The reference is the Algorithm 3 table proposed for the letter on 2026-12-18 (the PDF of that day still shows Algorithm 2)."),
    ("Table R9: LLM training records (Reviewer 3, Comment 8)", "table_R9_llm.csv", t_R9, ["Data"], None, "run/reviewer_3_8_llm.py."),
    ("Table R10: computational cost (Reviewer 1, Comment 3, appendix)", "table_R10_cost.csv", t_R10, ["Data"], TIMING,
     "run/reviewer_1_3.py, part 1.  'trees fitted' and 'test points' are counts and must agree; the other columns are times."),
]


def _keyed(d, keys):
    d = d.copy()
    for c in keys:                                               # continuation rows of a printed table have an empty first column
        d[c] = d[c].replace("", pd.NA).ffill()
    d["__key"] = d[keys].agg(" / ".join, axis=1)
    return d


def compare(ref, got, keys, timing):
    out = []
    ref = _keyed(ref, keys)
    got = _keyed(got, keys).set_index("__key") if got is not None else None
    for _, r in ref.iterrows():
        k = r["__key"]
        for c in [c for c in ref.columns if c not in keys and c != "__key"]:
            rs, rv = first_number(r[c])
            if rs is None or (got is not None and c not in got.columns):
                continue
            if got is None or k not in got.index or first_number(got.loc[k, c])[1] is None:
                out.append((k, c, r[c], "", "", "missing"))
                continue
            gs, gv = first_number(got.loc[k, c])
            dec = len(rs.split(".")[1]) if "." in rs else 0
            if timing is not None and timing(c):
                verdict = "timing"
            else:
                verdict = "same" if abs(round(gv, dec) - rv) < 0.5 * 10 ** (-dec) + 1e-12 else "differs"
            out.append((k, c, r[c], got.loc[k, c], f"{gv - rv:+.{max(dec, 1)}f}", verdict))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(AIW / "results"))
    ap.add_argument("--against", help="another results folder instead of the letter's numbers")
    ap.add_argument("--out", default=str(AIW / "check" / "REPORT.md"))
    a = ap.parse_args()
    res = Path(a.results)
    lines = [f"# Comparison report", "",
             f"Results: `{res}`  ", f"Reference: `{a.against or AIW / 'letter_values'}`  ",
             f"Python {sys.version.split()[0]}; " + ", ".join(f"{m} {__import__(m).__version__}" for m in ("numpy", "scipy", "pandas", "sklearn")), "",
             "same = equal after rounding to the reference's decimals; timing = seconds or ratios of seconds, reported only.", ""]
    summary = []
    for title, ref_file, build, keys, timing, note in TABLES:
        try:
            got = build(res)
        except Exception as e:                                    # a table that was not produced
            got, note = None, note + f"  (no result table: {type(e).__name__}: {e})"
        try:
            ref = build(Path(a.against)) if a.against else read(AIW / "letter_values" / ref_file)
        except Exception as e:
            lines += [f"## {title}", "", f"no reference: {e}", ""]
            continue
        cells = compare(ref, got, keys, timing)
        n = {v: sum(c[5] == v for c in cells) for v in ("same", "differs", "timing", "missing")}
        summary.append((title, n))
        lines += [f"## {title}", "", note, "", f"{n['same']} same, {n['differs']} differ, {n['timing']} timing, {n['missing']} missing (of {len(cells)} cells).", ""]
        show = [c for c in cells if c[5] != "same"]
        if show:
            lines += ["| row | column | reference | result | result - reference | |", "|---|---|---|---|---|---|"]
            lines += [f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c[4]} | {c[5]} |" for c in show]
            lines.append("")
    head = ["## Summary", "", "| table | same | differ | timing | missing |", "|---|---|---|---|---|"]
    head += [f"| {t} | {n['same']} | {n['differs']} | {n['timing']} | {n['missing']} |" for t, n in summary] + [""]
    lines[6:6] = head
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(head))
    print(f"written to {a.out}")
