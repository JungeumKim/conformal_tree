"""Runs every experiment of AI_worked/run/ from scratch into a NEW results folder, then compares it with the shipped results and the letter.

    python AI_worked/check/reproduce_all.py                    writes AI_worked/results_rerun/
    python AI_worked/check/reproduce_all.py --out DIR          another folder
    python AI_worked/check/reproduce_all.py --only reviewer_1_6 reviewer_1_3
    python AI_worked/check/reproduce_all.py --ablation-all     also homes and bio in the ablation (about 20 core-minutes per repetition on bio)

Every script saves each finished cell, so a stopped run continues where it stopped when this command is given again.
Afterwards:  check/REPORT_rerun_vs_letter.md  and  check/REPORT_rerun_vs_shipped.md.
Rough times on two cores: check_engines 1 min, reviewer_1_6 2 min, reviewer_1_1_criteria 1 min, reviewer_1_1_sec41 3 min, reviewer_1_3 17 min,
reviewer_3_8_llm 9 min, reviewer_1_1 about 1.5 hours, reviewer_1_4 about 1 hour without homes and bio, reviewer_3_8 about 1 hour.
Written by an AI.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

AIW = Path(__file__).resolve().parents[1]
STEPS = [("check_engines", []), ("reviewer_1_6", []), ("reviewer_1_1_criteria", []), ("reviewer_1_1_sec41", []), ("reviewer_1_3", []),
         ("reviewer_3_8_llm", []), ("reviewer_1_1", []), ("reviewer_1_4", ["--set", "datasets=['s1-large','s2-large','concrete','star','community','bike']"]),
         ("reviewer_3_8", [])]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(AIW / "results_rerun"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--ablation-all", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CT_RESULTS": str(out)}
    for name, extra in STEPS:
        if a.only and name not in a.only:
            continue
        if name == "reviewer_1_4" and a.ablation_all:
            extra = []
        t0 = time.time()
        print(f"\n===== {name} =====", flush=True)
        with open(out / f"log_{name}.txt", "w") as log:
            r = subprocess.run([sys.executable, str(AIW / "run" / f"{name}.py"), *extra], env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"{name}: {'ok' if r.returncode == 0 else 'FAILED (see log_%s.txt)' % name}, {time.time() - t0:.0f} s", flush=True)
    cmp = [sys.executable, str(AIW / "check" / "compare.py"), "--results", str(out)]
    subprocess.run(cmp + ["--out", str(AIW / "check" / "REPORT_rerun_vs_letter.md")])
    subprocess.run(cmp + ["--against", str(AIW / "results"), "--out", str(AIW / "check" / "REPORT_rerun_vs_shipped.md")])
