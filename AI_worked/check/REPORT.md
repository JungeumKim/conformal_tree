# Comparison report

Results: `/home/claude/deliver/conformal_tree-new-main/AI_worked/results`  
Reference: `/home/claude/deliver/conformal_tree-new-main/AI_worked/letter_values`  
Python 3.13.18; numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, sklearn 1.9.1

## Summary

| table | same | differ | timing | missing |
|---|---|---|---|---|
| Table R1: worst-case bound and leave-one-out estimate (Reviewer 1, Comment 1) | 92 | 4 | 0 | 0 |
| Table R3: runtime against m and K_max (Reviewer 1, Comment 3) | 0 | 0 | 24 | 0 |
| Table R4: ablation (Reviewer 1, Comment 4) | 11 | 37 | 0 | 16 |
| Table R6: sensitivity to eta, Algorithm 3 (Reviewer 1, Comment 6) | 192 | 0 | 0 | 0 |
| Table R9: LLM training records (Reviewer 3, Comment 8) | 52 | 0 | 0 | 0 |
| Table R10: computational cost (Reviewer 1, Comment 3, appendix) | 16 | 0 | 48 | 0 |

same = equal after rounding to the reference's decimals; timing = seconds or ratios of seconds, reported only.

## Table R1: worst-case bound and leave-one-out estimate (Reviewer 1, Comment 1)

run/reviewer_1_1.py.  The two Section 4.1 rows of the letter came from the benchmark pipeline; the paper's own Section 4.1 setting is run/reviewer_1_1_sec41.py.

92 same, 4 differ, 0 timing, 0 missing (of 96 cells).

| row | column | reference | result | result - reference | |
|---|---|---|---|---|---|
| Data 1 (Section 4.1) / std | delta range | 0.814 | 0.816 | +0.002 | differs |
| Data 1 (Section 4.1) / std | delta max | 0.806 | 0.808 | +0.002 | differs |
| Data 2 (Section 4.1) / std | delta range | 0.814 | 0.816 | +0.002 | differs |
| Data 2 (Section 4.1) / std | delta max | 0.806 | 0.808 | +0.002 | differs |

## Table R3: runtime against m and K_max (Reviewer 1, Comment 3)

run/reviewer_1_3.py, part 2.  Seconds: fit + prediction.

0 same, 0 differ, 24 timing, 0 missing (of 24 cells).

| row | column | reference | result | result - reference | |
|---|---|---|---|---|---|
| 10 / K0 | bike Alg. 2 | .089 | 0.074 | -0.015 | timing |
| 10 / K0 | bike Alg. 3 | .162 | 0.134 | -0.028 | timing |
| 10 / K0 | community Alg. 2 | .060 | 0.053 | -0.007 | timing |
| 10 / K0 | community Alg. 3 | .472 | 0.385 | -0.087 | timing |
| 20 / K0 | bike Alg. 2 | .066 | 0.059 | -0.007 | timing |
| 20 / K0 | bike Alg. 3 | .107 | 0.092 | -0.015 | timing |
| 20 / K0 | community Alg. 2 | .063 | 0.055 | -0.008 | timing |
| 20 / K0 | community Alg. 3 | .567 | 0.457 | -0.110 | timing |
| 40 / K0 | bike Alg. 2 | .056 | 0.050 | -0.006 | timing |
| 40 / K0 | bike Alg. 3 | .069 | 0.061 | -0.008 | timing |
| 40 / K0 | community Alg. 2 | .059 | 0.048 | -0.011 | timing |
| 40 / K0 | community Alg. 3 | .239 | 0.194 | -0.045 | timing |
| 80 / K0 | bike Alg. 2 | .050 | 0.046 | -0.004 | timing |
| 80 / K0 | bike Alg. 3 | .062 | 0.056 | -0.006 | timing |
| 80 / K0 | community Alg. 2 | .034 | 0.030 | -0.004 | timing |
| 80 / K0 | community Alg. 3 | .119 | 0.103 | -0.016 | timing |
| 20 / 4 | bike Alg. 2 | .012 | 0.011 | -0.001 | timing |
| 20 / 4 | bike Alg. 3 | .012 | 0.011 | -0.001 | timing |
| 20 / 4 | community Alg. 2 | .012 | 0.010 | -0.002 | timing |
| 20 / 4 | community Alg. 3 | .018 | 0.016 | -0.002 | timing |
| 20 / 16 | bike Alg. 2 | .033 | 0.030 | -0.003 | timing |
| 20 / 16 | bike Alg. 3 | .036 | 0.033 | -0.003 | timing |
| 20 / 16 | community Alg. 2 | .049 | 0.042 | -0.007 | timing |
| 20 / 16 | community Alg. 3 | .312 | 0.254 | -0.058 | timing |

## Table R4: ablation (Reviewer 1, Comment 4)

run/reviewer_1_4.py.  The letter's numbers came from an earlier script and another scikit-learn version (see README).

11 same, 37 differ, 0 timing, 16 missing (of 64 cells).

| row | column | reference | result | result - reference | |
|---|---|---|---|---|---|
| Data 1 | change: All | 0.7 | 0.9 | +0.2 | differs |
| Data 1 | change: Hallucination -> Standard | 1.5 | 1.4 | -0.1 | differs |
| Data 1 | change: Dyadic -> Free split | 0.8 | 1.0 | +0.2 | differs |
| Data 2 | change: All | 0.9 | 1.0 | +0.1 | differs |
| Data 2 | change: Range -> Variance | 1.7 | 2.0 | +0.3 | differs |
| Data 2 | change: Hallucination -> Standard | 1.2 | 1.4 | +0.2 | differs |
| Data 2 | change: Dyadic -> Free split | 2.9 | 2.8 | -0.1 | differs |
| concrete | change: All | 2.2 | 2.6 | +0.4 | differs |
| concrete | change: Range -> Variance | 10.3 | 11.8 | +1.5 | differs |
| concrete | change: Dyadic -> Free split | 4.7 | 5.6 | +0.9 | differs |
| concrete | P.B.: All | 52.2 | 52.3 | +0.1 | differs |
| concrete | P.B.: Range -> Variance | 50.4 | 49.3 | -1.1 | differs |
| concrete | P.B.: Hallucination -> Standard | 52.1 | 52.3 | +0.2 | differs |
| concrete | P.B.: Dyadic -> Free split | 48.8 | 48.9 | +0.1 | differs |
| bio | change: All | 0.1 |  |  | missing |
| bio | change: Range -> Variance | 0.1 |  |  | missing |
| bio | change: Hallucination -> Standard | 0.1 |  |  | missing |
| bio | change: Dyadic -> Free split | 2.8 |  |  | missing |
| bio | P.B.: All | 58.3 |  |  | missing |
| bio | P.B.: Range -> Variance | 76.0 |  |  | missing |
| bio | P.B.: Hallucination -> Standard | 57.6 |  |  | missing |
| bio | P.B.: Dyadic -> Free split | 48.6 |  |  | missing |
| bike | change: All | 0.9 | 1.2 | +0.3 | differs |
| bike | change: Range -> Variance | 10.2 | 10.4 | +0.2 | differs |
| bike | change: Hallucination -> Standard | 2.0 | 2.3 | +0.3 | differs |
| bike | change: Dyadic -> Free split | 5.1 | 5.7 | +0.6 | differs |
| bike | P.B.: All | 49.3 | 47.9 | -1.4 | differs |
| bike | P.B.: Range -> Variance | 62.0 | 60.9 | -1.1 | differs |
| bike | P.B.: Hallucination -> Standard | 49.3 | 47.9 | -1.4 | differs |
| bike | P.B.: Dyadic -> Free split | 63.7 | 62.8 | -0.9 | differs |
| homes | change: All | 0.4 |  |  | missing |
| homes | change: Range -> Variance | 3.0 |  |  | missing |
| homes | change: Hallucination -> Standard | 0.9 |  |  | missing |
| homes | change: Dyadic -> Free split | 1.9 |  |  | missing |
| homes | P.B.: All | 66.2 |  |  | missing |
| homes | P.B.: Range -> Variance | 70.0 |  |  | missing |
| homes | P.B.: Hallucination -> Standard | 66.3 |  |  | missing |
| homes | P.B.: Dyadic -> Free split | 58.4 |  |  | missing |
| star | change: All | 2.8 | 3.4 | +0.6 | differs |
| star | change: Range -> Variance | 6.1 | 7.4 | +1.3 | differs |
| star | change: Hallucination -> Standard | 8.5 | 7.3 | -1.2 | differs |
| star | change: Dyadic -> Free split | 5.1 | 6.2 | +1.1 | differs |
| star | P.B.: All | 31.1 | 31.4 | +0.3 | differs |
| star | P.B.: Range -> Variance | 15.3 | 15.4 | +0.1 | differs |
| star | P.B.: Dyadic -> Free split | 39.1 | 39.2 | +0.1 | differs |
| community | change: All | 3.4 | 3.9 | +0.5 | differs |
| community | change: Range -> Variance | 25.4 | 27.2 | +1.8 | differs |
| community | change: Hallucination -> Standard | 9.0 | 9.1 | +0.1 | differs |
| community | change: Dyadic -> Free split | 8.2 | 9.0 | +0.8 | differs |
| community | P.B.: All | 53.8 | 47.7 | -6.1 | differs |
| community | P.B.: Range -> Variance | 62.2 | 62.4 | +0.2 | differs |
| community | P.B.: Hallucination -> Standard | 53.8 | 48.0 | -5.8 | differs |
| community | P.B.: Dyadic -> Free split | 59.2 | 59.1 | -0.1 | differs |

## Table R6: sensitivity to eta, Algorithm 3 (Reviewer 1, Comment 6)

run/reviewer_1_6.py.  The reference is the Algorithm 3 table proposed for the letter on 2026-12-18 (the PDF of that day still shows Algorithm 2).

192 same, 0 differ, 0 timing, 0 missing (of 192 cells).

## Table R9: LLM training records (Reviewer 3, Comment 8)

run/reviewer_3_8_llm.py.

52 same, 0 differ, 0 timing, 0 missing (of 52 cells).

## Table R10: computational cost (Reviewer 1, Comment 3, appendix)

run/reviewer_1_3.py, part 1.  'trees fitted' and 'test points' are counts and must agree; the other columns are times.

16 same, 0 differ, 48 timing, 0 missing (of 64 cells).

| row | column | reference | result | result - reference | |
|---|---|---|---|---|---|
| Data 1 | tree fit (s) | 0.001 | 0.001 | +0.000 | timing |
| Data 1 | predict Alg.2 (s) | 0.002 | 0.002 | +0.000 | timing |
| Data 1 | predict Alg.3 (s) | 0.002 | 0.002 | +0.000 | timing |
| Data 1 | Alg.3 / Alg.2 | 1.1 | 1.1 | +0.0 | timing |
| Data 1 | every point / Alg.2 | 6 | 6 | +0.0 | timing |
| Data 1 | from scratch / Alg.2 | 36 | 36 | +0.0 | timing |
| Data 2 | tree fit (s) | 0.001 | 0.001 | +0.000 | timing |
| Data 2 | predict Alg.2 (s) | 0.002 | 0.001 | -0.001 | timing |
| Data 2 | predict Alg.3 (s) | 0.002 | 0.002 | +0.000 | timing |
| Data 2 | Alg.3 / Alg.2 | 1.1 | 1.1 | +0.0 | timing |
| Data 2 | every point / Alg.2 | 6 | 6 | +0.0 | timing |
| Data 2 | from scratch / Alg.2 | 35 | 35 | +0.0 | timing |
| concrete | tree fit (s) | 0.003 | 0.003 | +0.000 | timing |
| concrete | predict Alg.2 (s) | 0.002 | 0.002 | +0.000 | timing |
| concrete | predict Alg.3 (s) | 0.006 | 0.005 | -0.001 | timing |
| concrete | Alg.3 / Alg.2 | 1.6 | 1.6 | +0.0 | timing |
| concrete | every point / Alg.2 | 9 | 9 | +0.0 | timing |
| concrete | from scratch / Alg.2 | 107 | 107 | +0.0 | timing |
| star | tree fit (s) | 0.024 | 0.023 | -0.001 | timing |
| star | predict Alg.2 (s) | 0.007 | 0.006 | -0.001 | timing |
| star | predict Alg.3 (s) | 0.091 | 0.090 | -0.001 | timing |
| star | Alg.3 / Alg.2 | 3.8 | 3.8 | +0.0 | timing |
| star | every point / Alg.2 | 19 | 19 | +0.0 | timing |
| star | from scratch / Alg.2 | 342 | 345 | +3.0 | timing |
| bike | tree fit (s) | 0.024 | 0.022 | -0.002 | timing |
| bike | predict Alg.2 (s) | 0.040 | 0.037 | -0.003 | timing |
| bike | predict Alg.3 (s) | 0.070 | 0.063 | -0.007 | timing |
| bike | Alg.3 / Alg.2 | 1.5 | 1.5 | +0.0 | timing |
| bike | every point / Alg.2 | 40 | 40 | +0.0 | timing |
| bike | from scratch / Alg.2 | 779 | 755 | -24.0 | timing |
| homes | tree fit (s) | 0.029 | 0.028 | -0.001 | timing |
| homes | predict Alg.2 (s) | 0.084 | 0.080 | -0.004 | timing |
| homes | predict Alg.3 (s) | 0.104 | 0.097 | -0.007 | timing |
| homes | Alg.3 / Alg.2 | 1.2 | 1.2 | +0.0 | timing |
| homes | every point / Alg.2 | 45 | 45 | +0.0 | timing |
| homes | from scratch / Alg.2 | 1040 | 1059 | +19.0 | timing |
| bio | tree fit (s) | 0.017 | 0.016 | -0.001 | timing |
| bio | predict Alg.2 (s) | 0.122 | 0.113 | -0.009 | timing |
| bio | predict Alg.3 (s) | 0.129 | 0.120 | -0.009 | timing |
| bio | Alg.3 / Alg.2 | 1.1 | 1.1 | +0.0 | timing |
| bio | every point / Alg.2 | 24 | 24 | +0.0 | timing |
| bio | from scratch / Alg.2 | 948 | 953 | +5.0 | timing |
| community | tree fit (s) | 0.059 | 0.057 | -0.002 | timing |
| community | predict Alg.2 (s) | 0.009 | 0.009 | +0.000 | timing |
| community | predict Alg.3 (s) | 0.487 | 0.471 | -0.016 | timing |
| community | Alg.3 / Alg.2 | 8.0 | 8.1 | +0.1 | timing |
| community | every point / Alg.2 | 19 | 20 | +1.0 | timing |
| community | from scratch / Alg.2 | 348 | 347 | -1.0 | timing |

