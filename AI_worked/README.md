# AI_worked

Everything in this folder was written by an AI (Claude) during the JMLR revision. The rest of the repository
(`conformal_tree/`, `benchmarks/`, the notebooks, `data/`, `setup.py`, `README.md`) is the human-written repository and is
unchanged. The code here imports it and never modifies it.

This folder holds only what the response letter uses (letter PDF of 2026-12-18).

## The one file to open

`Rebuttal_tables_and_figures.ipynb` has one section per table or figure of the letter. Each section builds the table or
figure and shows the cell-by-cell comparison with the numbers printed in the letter.

- `RERUN = False` (default) rebuilds everything from the saved results in `results/`. A few minutes.
- `RERUN = True` computes everything again into `results_rerun/`. Several hours on two cores. A stopped run continues
  where it stopped.

`MAP.md` lists, for every table and figure of the letter, the script, the result folder and whether the result agrees
with the letter. `check/REPORT.md` is the full cell-by-cell comparison.

## Layout

```
AI_worked/
  Rebuttal_tables_and_figures.ipynb   the notebook described above
  README.md, MAP.md, requirements.txt
  code/              library code
    configure.py       every setting in one place: GLOBAL, then per-experiment overrides in LOCAL
    core/              data, trees, baselines, metrics, runner, report, ctree.c
    llm_training/      the LLM training-record experiment (run.py, summarize.py, verify.py, its data)
  run/               one executable script per experiment (see MAP.md)
  data/              the benchmark data files
  results/           the results of running run/ on 2026-12-18 (raw records, tables, figures)
  letter_values/     the numbers printed in the letter, one csv per table
  check/
    compare.py         cell-by-cell comparison: results against the letter, or two results folders against each other
    reproduce_all.py   runs everything from scratch into a new folder and compares
    stored_tree_check.py   checks the stored-tree implementation of Algorithm 3 against one fit per test point
    REPORT.md          results/ against the letter
```

## First step after cloning: unzip two folders

Two folders have too many files for the GitHub web upload, so they are stored as zip files.
Unzip each one in place before running anything.

```sh
cd AI_worked
unzip results.zip                                    # -> AI_worked/results/
cd code/llm_training/authors
unzip exp_data.zip                                   # -> AI_worked/code/llm_training/authors/exp_data/
```

- `results/` holds the saved results (about 4,000 small files). The notebook with `RERUN = False`,
  every `--report-only` call and `check/compare.py` read it.
- `exp_data/` holds the source files of the Gadre data set (211 files). Only a full rerun of
  `run/reviewer_3_8_llm.py` reads it.

After unzipping, the folders must sit at exactly these paths:
`AI_worked/results/reviewer_1_1/...` and `AI_worked/code/llm_training/authors/exp_data/models/...`.

## Setup

```sh
python -m pip install -e .                      # the authors' package, from the repository root
python -m pip install -r AI_worked/requirements.txt
```

A C compiler (`cc`) is needed once: `code/core/ctree.c` is compiled on first use.

The scikit-learn version matters. The black box of the regression benchmarks is a random forest, and its feature
subsampling differs between scikit-learn versions, so the scores and the trees differ for the data sets with d > 1.
`requirements.txt` pins the versions used for `results/` (scikit-learn 1.9.1). The `[benchmarks]` extra of the authors'
`setup.py` pins scikit-learn 1.7.2 instead.

## Running

From the repository root:

```sh
python AI_worked/run/check_engines.py            # C engine = authors' engine
python AI_worked/run/reviewer_1_6.py             # one experiment
python AI_worked/run/reviewer_1_6.py --show      # print its settings and stop
python AI_worked/run/reviewer_1_6.py --report-only      # rebuild tables from saved cells
python AI_worked/run/reviewer_1_6.py --set reps=5 --tag try    # one-off change; output in results/reviewer_1_6__try/
python AI_worked/check/reproduce_all.py          # everything from scratch into results_rerun/, then both comparisons
python AI_worked/check/compare.py                # results/ against the letter -> check/REPORT.md
```

Results go to `AI_worked/results/`, or to the folder named in the environment variable `CT_RESULTS`. Each finished cell
(one data set, one repetition, one calibration size) is saved at once, and a saved cell is never recomputed, so a stopped
run continues. Cells are stored per setting (`raw/<hash of the settings>/`), so changing `configure.py` never mixes old
and new numbers.

## What is the authors' code and what is AI-written

- The dyadic range tree of the paper is always the authors' `DyadicSummaryCache` (`conformal_tree/_utils/fast_dyadic.py`).
  The black box, the data splits and the tie jitter are the authors' `fit_model` and `perturb_ties`. The LW tree and the
  CQR tree are the authors' functions in `benchmarks/regression_benchmark_20_trials.py`.
- AI-written: all of `AI_worked/`. In particular `code/core/ctree.c`, a C implementation of the tree used for the
  variance criterion, free split points and the ablation. `run/check_engines.py` checks that it gives the same partition,
  routing, intervals and leave-one-out counts as the authors' engine on dyadic trees, and the same splits as scikit-learn
  for free splits with the variance criterion.
- `code/core/trees.py` wraps the authors' engine without editing it. For Algorithm 3 it stores every fitted tree together
  with the child cells of exactly m - 1 calibration points that its fit examined, and reuses a stored tree for a test point
  that lies in the same subset of those cells. `check/stored_tree_check.py` and `run/reviewer_1_3.py` compare its intervals
  with one new fit per test point.

## Things to know before trusting a number

See `MAP.md` for the status of each table. In short:

- Table R6, Table R9 and the two tables of the authors' scripts that can be run here (R2, R5) are reproduced exactly.
- Table R3 and Table R10 are times; the counts in them are reproduced, the seconds depend on the computer.
- Table R1 and Table R4 do not agree with the letter in every cell; `MAP.md` and `check/REPORT.md` say where and why.
- Figures X1 and X2 are redrawn by `run/reviewer_3_8.py`. The figures in the letter came from an earlier script with
  other random seeds and test subsamples, so the curves agree in shape, not point by point.
- Tables R7 and R8 need saved LLM responses that are not in the repository and were not run here.
