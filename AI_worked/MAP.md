# Map: letter item → script → result → status

Numbering of the letter PDF of 2026-12-18. "Result" is a folder under `AI_worked/results/`, produced on 2026-12-18 with
Python 3.13, scikit-learn 1.9.1, two cores. "Status" is the outcome of `check/compare.py` against the numbers printed in
the letter (`letter_values/`); the full list of cells is in `check/REPORT.md`.

## Made with AI-written scripts (`AI_worked/run/`)

| Letter | Script | Result | Status against the letter |
|---|---|---|---|
| Table R1 (R1, Comment 1): worst-case bound and p̂_LOOV | `reviewer_1_1.py` | `reviewer_1_1/table_R1.*` | 92 of 96 cells the same. The 4 that differ are the worst-case bounds of the two Section 4.1 rows: the script uses the actual calibration size n = 499 (0.816, 0.808), the letter prints n = 500 (0.814, 0.806). All p̂_LOOV values agree. |
| Table R1, the two Section 4.1 rows in the paper's own setting | `reviewer_1_1_sec41.py` | `reviewer_1_1_sec41/table_sec41.txt` | Not in the letter yet. Neural network, n = 500: p̂_LOOV (range) is 0.0112 (std) and 0.0012 (hal) for Data 1, 0.0019 and 0.0020 for Data 2. The letter prints 0.0001 and 0.0014, which came from the random-forest pipeline with n = 499. |
| R1, Comment 1, sentence "the two criteria gave the same interval score loss up to standard error" | `reviewer_1_1_criteria.py` | `reviewer_1_1_criteria/table_criteria.*` | Holds: the paired ISL difference is within 2 standard errors on all eight data sets. |
| Table R3 (R1, Comment 3): runtime against m and K_max | `reviewer_1_3.py`, part 2 | `reviewer_1_3/table_runtime_m.*`, `table_runtime_K.*` | Times, not judged. This run was up to 20% faster than the run printed in the letter; the ordering is the same. |
| Table R10 (R1, Comment 3, appendix): cost on eight data sets | `reviewer_1_3.py`, part 1 | `reviewer_1_3/table_cost.*` | The counts ("trees fitted", "test points") are the same in all 16 cells. Times are not judged. "Same intervals: yes" on all eight data sets. |
| Table R4 (R1, Comment 4; R2, Comment ii): ablation | `reviewer_1_4.py` | `reviewer_1_4/table_ablation_full_n.*` | Does not reproduce cell by cell: 11 same, 37 differ, 16 missing. See below. |
| Table R6 (R1, Comment 6): sensitivity to η, Algorithm 3 | `reviewer_1_6.py` | `reviewer_1_6/table_eta.*` | 192 of 192 cells the same as the Algorithm 3 table proposed on 2026-12-18. The letter PDF of that day still shows the earlier Algorithm 2 table (five trials), which is `benchmarks/improvement_threshold_sensitivity.py`. |
| Figures X1, X2 (R3, Comment 8): benchmark by n | `reviewer_3_8.py` | `reviewer_3_8/benchmark_by_n_1.*`, `benchmark_by_n_2.*`, `table_vs_split.*` | Redrawn; see below for the sentences of the letter. |
| Table R9 (R3, Comment 8): LLM training records | `reviewer_3_8_llm.py` | `reviewer_3_8_llm/table_llm.*` | 52 of 52 cells the same. |

`check_engines.py` is not a letter item. It checks the AI-written C engine against the authors' engine and passed.

## Made with the authors' own scripts (`benchmarks/`, unchanged)

| Letter | Command (from the repository root) | Result | Status |
|---|---|---|---|
| Table R2, Figure R1 (R1, Comment 2): skin tie sensitivity | `python -m benchmarks.skin_tie_sensitivity` | `authors_scripts/skin_tie_sensitivity/` | Same as the letter (90.64%, 90.58%, 97.07%, 97.14%; set sizes and leaves too). |
| Table R5 (R1, Comment 5): forest on bike | `python -m benchmarks.bike_group_coverage_variance --data-dir AI_worked/data` | `authors_scripts/bike_group_coverage_variance/` | Same as the letter (0.55, 0.17, 0.100; 1.02, 0.36, 0.122). |
| Table R7 (R2, Comment iii): prompt sensitivity | `python -m benchmarks.prompt_sensitivity.analyze_responses --collection DIR` | not run | Needs the saved LLM responses, which are not in the repository. |
| Table R8 (R2, Comment iv): number of repetitions M | `python -m benchmarks.naive_uq_repetitions --responses FILE` | not run | Needs a file with 11 responses per observation (4,026); `data/dermdata.json` has 366. |

## Where the results do not match the letter

**Table R4 (ablation).**
- The letter's numbers came from an earlier script (its own C code, other random seeds for the tie jitter and for the 100
  leave-one-out points) and, for concrete, star and community, from scikit-learn 1.7.2. With scikit-learn 1.9.1 the random
  forest differs, so the scores differ.
- Six data sets were run here. P.B. agrees within 1.5 points except on community, where "All" is 47.7 here and 53.8 in the
  letter (62.4 against 62.2 for the variance tree). Change rates differ by up to 1.8 points.
- homes and bio were not run. The free-split tree with the test point counted has to be refitted for every test point;
  that is about 20 core-minutes per repetition on bio. `check/reproduce_all.py --ablation-all` runs them.
- Statements of the letter, on the six data sets run here: removing a component never lowers the change rate (holds);
  the variance tree has the largest change rate on five of the six (Data 1, concrete, star, community, bike). On star the
  letter has the standard tree largest (8.5 against 6.1); here the variance tree is largest (7.4 against 7.3).

**Figures X1, X2.** The letter's figures came from an earlier script with other seeds, a 2,000-point test subsample and
another generator for the larger synthetic samples. The redrawn curves have the same shape. Sentences of the letter at
the full calibration size, from `reviewer_3_8/table_vs_split.txt`:
- "lower on six of the eight data sets, each by more than five standard errors": holds (Data 1, Data 2, bike, homes, bio,
  community; the smallest ratio is 5.7 standard errors, on community).
- "from 1.5% on bio to 42% on Data 2": here 1.4% and 43.7%.
- "about the same on the other two": concrete is within 2 standard errors. On star, Conformal Tree is 2.4% worse than
  split conformal, by 7.4 standard errors.

**Table R1, Section 4.1 rows.** See the second row of the first table above. With the new values the sentence "the
hallucination tree never has a larger p̂_LOOV than the standard tree under the range criterion" fails by 0.0001 on Data 2.

## Settings

All settings are in `code/configure.py`. Common to the regression benchmarks: α = 0.1, m = 20, K_max = max(2, ⌊n/m⌋),
η = 0.05 for the range criterion, dyadic cuts, depth cap 8, 20 random splits, P.B. = share of test intervals strictly
narrower than split conformal. Table R1 uses the K_max of the original submission and leaves out every calibration point.
The two classification rows of Table R1 use depth cap 8 here (the design file of the authors has 24).
