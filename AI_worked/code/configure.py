"""Every setting of every experiment lives in this file.

    GLOBAL   settings shared by all experiments.
    LOCAL    per-experiment overrides, keyed by the name of the entry script (reviewer_1_1.py -> "reviewer_1_1").
             A key that does not appear in LOCAL[name] takes its GLOBAL value.

    python AI_worked/run/reviewer_3_8.py --show     prints the settings that script would use, with the overridden ones marked
    python AI_worked/run/reviewer_3_8.py --set criterion=top1 --tag top1
                                                  one-off change from the command line; results go to AI_worked/results/reviewer_3_8__top1/

Nothing else in AI_worked/ holds a number: the entry scripts and AI_worked/code/core read everything from here.
"""
import ast
import os

# ---------------------------------------------------------------------------------------------------------------------
# GLOBAL
# ---------------------------------------------------------------------------------------------------------------------
GLOBAL = dict(
    # ---- data -------------------------------------------------------------------------------------------------------
    datasets=["s1-large", "s2-large", "concrete", "star", "bike", "homes", "bio", "community"],   # s1-large = Data 1, s2-large = Data 2
    data_dir="AI_worked/data",   # relative to the repository root
    seed=20260726,                 # the authors' benchmark seed
    reps=20,                       # repetitions (random train / calibration / test splits)
    n_grid=["max"],                # calibration sizes; "max" = the whole calibration set
    n_test=None,                   # test points per repetition; None = all of them
    synthetic_extra=0,             # extra calibration points generated for Data 1 / Data 2 (0 = the authors' 499)

    # ---- conformal --------------------------------------------------------------------------------------------------
    alpha=0.1,

    # ---- our tree ---------------------------------------------------------------------------------------------------
    m=20,                          # minimum number of points per leaf
    K="n//m",                      # maximum number of leaves: "n//m" = max(2, n // m), "paper" = the paper's K per data set, or an integer
    cut="dyadic",                  # "dyadic" = midpoint of the cell (the paper) | "free" = between any two observed values (CART positions)
                                   # | "grid" = any of the 2^8 dyadic grid points
    criterion="range",             # "range" (the paper) | "top1" (largest score only) | "sse" (variance)
    hallucination=True,            # True = test covariate counted, its score hidden (Algorithm 3); False = ordinary tree (Algorithm 2)
    eta={"range": 0.05, "top1": 0.05, "sse": 0.0},   # minimum improvement: split only if parent / children - 1 > eta
    max_depth={"dyadic": 8, "grid": None, "free": None},
    engine="auto",                 # "auto" = authors' DyadicSummaryCache for dyadic + range / top1, C engine (AI-written) otherwise
                                   # "c"    = C engine for everything (fast; check_engines.py compares it with the authors' code)

    # ---- ties -------------------------------------------------------------------------------------------------------
    tie_jitter=True,               # authors' perturb_ties on the scores used to FIT the tree (order of distinct scores never changes);
                                   # the per-leaf quantile always uses the original scores

    # ---- metrics ----------------------------------------------------------------------------------------------------
    pb="strict",                   # P.B. = share of test intervals "strict": strictly narrower than split | "no_wider": no wider than split

    # ---- stability (leave-one-out change rate) ----------------------------------------------------------------------
    loo_points=100,                # calibration points tried per repetition; "all" = every point
    loo_definition="leaf",         # which rate the tables print:
                                   #   "leaf"        the set of other calibration points in the point's leaf changes
                                   #   "tree"        the grouping of the other n - 1 points changes anywhere
                                   #   "tree_region" the set of leaf regions changes (the letter's Table R1; authors' engine only)

    # ---- competitors (all use half of the calibration points for an auxiliary model) --------------------------------
    baselines=[],                  # any of: "lw_tree", "cqr_tree", "cart5050", "ours5050", "cqr_nn"
    competitor_mK="same",          # "same"  = minimum leaf m and max(2, (n/2) // m) leaves for every tree
                                   # "paper" = the tuned (m, K) of the authors' regression_benchmark_20_trials.py for lw_tree and cqr_tree

    # ---- running ----------------------------------------------------------------------------------------------------
    jobs=os.cpu_count(),           # worker processes
    tag="",                        # appended to the output folder name
)

# ---------------------------------------------------------------------------------------------------------------------
# LOCAL   (only what differs from GLOBAL)
#
# "arms": the trees compared inside one experiment.  Each arm is a dict of overrides of the "our tree" keys above
#         (cut, criterion, hallucination, eta as a number, m, K, max_depth).  {} = the GLOBAL tree.
# "rows": the table rows when they are not simply the data sets.  Each row = a data set plus overrides of the tree keys.
# ---------------------------------------------------------------------------------------------------------------------
LOCAL = {
    # Reviewer 1, Comment 1  ->  Table R1: worst-case delta and the leave-one-out change rate, ordinary and hallucination trees
    "reviewer_1_1": dict(
        K="paper",                         # letter setting (the user confirmed Table R1 as it is)
        loo_points="all",
        loo_definition="tree_region",
        arms={"std, range": {"hallucination": False}, "hal, range": {"hallucination": True},
              "std, max": {"hallucination": False, "criterion": "top1"}, "hal, max": {"hallucination": True, "criterion": "top1"}},
        rows=[
            dict(label="Data 1 (Section 4.1)", dataset="s1-large", m=100, K=5),
            dict(label="Data 2 (Section 4.1)", dataset="s2-large", m=100, K=5),
            dict(label="Data 1 (Section 4.2)", dataset="s1-large"),
            dict(label="Data 2 (Section 4.2)", dataset="s2-large"),
            dict(label="concrete", dataset="concrete"),
            dict(label="bio", dataset="bio"),
            dict(label="bike", dataset="bike"),
            dict(label="homes", dataset="homes"),
            dict(label="star", dataset="star"),
            dict(label="community", dataset="community"),
            dict(label="Legislator classification", dataset="legislator", max_depth=8),    # m, K, n from the authors' design.json
            dict(label="Skin-disease classification", dataset="skin", max_depth=8),     # depth cap 8 as everywhere else (the design file has 24)
        ],
    ),

    # Reviewer 1, Comment 1, text  ->  "the range and the maximum criterion gave the same interval score loss up to standard error"
    "reviewer_1_1_criteria": dict(
        K="paper", hallucination=False,    # the regression benchmark of the paper (standard tree, the paper's K_max), as in the archived result
        arms={"range": {"criterion": "range"}, "max": {"criterion": "top1"}},
    ),

    # Reviewer 1, Comment 3 (cost of Algorithm 3) and Appendix B.3  ->  standard tree against hallucination tree
    "reviewer_1_3": dict(
        arms={"std": {"hallucination": False}, "hal": {"hallucination": True}},
        time_points=200,                   # test points used to time "refit the tree for every test point" (scaled to all test points)
        jobs=1,                            # one process, so that the timings are not disturbed
        # runtime against (m, K_max), asked by Reviewer 1: two data sets, one of m and K_max varied at a time
        sweep_datasets=["bike", "community"],
        sweep_reps=5,
        sweep_m=[10, 20, 40, 80],          # with K_max fixed at the default max(2, n // 20)
        sweep_K=[4, 16, 64, "n//m"],       # with m fixed at 20
    ),

    # Reviewer 1, Comment 4 and Reviewer 2, Comment (ii)  ->  ablation of the three design choices
    "reviewer_1_4": dict(
        n_grid=["max"],                    # the letter's table is at the full calibration size ([100, ..., 10000, "max"] adds the by-n table and figures)
        n_test=1000,
        engine="c",                        # all four trees on the C engine, as in the letter's ablation.  With the authors' Python engine the
                                           # leave-one-out refits take more than ten minutes per repetition on bio.  check_engines.py shows
                                           # that the two engines give the same trees, intervals and leave-one-out counts for dyadic trees.
        arms={
            "All": {},
            "Range -> Variance": {"criterion": "sse", "eta": 0.01},   # eta = 0.01 was chosen after seeing 0.05 barely split
            "Hallucination -> Standard": {"hallucination": False},
            "Dyadic -> Free split": {"cut": "free"},
        },
    ),

    # Reviewer 1, Comment 6  ->  sensitivity to the minimum improvement threshold eta
    "reviewer_1_6": dict(
        arms={"eta = 0": {"eta": 0.0}, "eta = 0.025": {"eta": 0.025}, "eta = 0.05": {"eta": 0.05}, "eta = 0.1": {"eta": 0.1}},
        # the letter's table used:  reps=5, K="paper", hallucination=False, pb="no_wider"
    ),

    # Reviewer 3, Comment 8  ->  Figures R3 and R4 (and the full-n table): Conformal Tree, LW tree, CQR tree and split conformal along n
    "reviewer_3_8": dict(
        n_grid=[40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000, 2000, 5000, 10000, "max"],
        n_test=2000,
        synthetic_extra=9501,              # Data 1 / Data 2: calibration pool of 10,000 (the paper's own split gives 499)
        loo_points=40,                     # for the 1 - alpha - p_LOOV line of the figure
        arms={"Conformal Tree": {}},
        baselines=["lw_tree", "cqr_tree"], # the paper's competitors; "cart5050", "ours5050", "cqr_nn" are also available
        figures=[["s1-large", "s2-large", "concrete", "bio"], ["bike", "homes", "star", "community"]],   # Figure R3, Figure R4
    ),

    # engine check: C engine against the authors' classes and scikit-learn
    "check_engines": dict(datasets=["s2-large", "concrete", "bike"], reps=2, n_grid=[60, 200, 500, "max"]),
}

# ---------------------------------------------------------------------------------------------------------------------
# --quick : small settings to see that a script runs end to end (minutes, not a result)
# ---------------------------------------------------------------------------------------------------------------------
QUICK = dict(datasets=["s2-large", "concrete"], reps=3, n_test=200, loo_points=30, synthetic_extra=0, tag="quick")
QUICK_N_GRID = [100, 300, "max"]          # used when the experiment has more than one calibration size


TREE_KEYS = ("m", "K", "cut", "criterion", "hallucination", "eta", "max_depth", "engine")


def get(name, overrides=None, quick=False):
    """GLOBAL, then LOCAL[name], then --quick, then --set overrides."""
    if name not in LOCAL:
        raise KeyError(f"no LOCAL entry for {name!r} in configure.py")
    cfg = {**GLOBAL, **LOCAL[name]}
    if quick:
        cfg.update(QUICK)
        if len(LOCAL[name].get("n_grid", GLOBAL["n_grid"])) > 1:
            cfg["n_grid"] = QUICK_N_GRID
        if "rows" in cfg:
            cfg["rows"] = [r for r in cfg["rows"] if r["dataset"] in cfg["datasets"]]
    for k, v in (overrides or {}).items():
        if k not in GLOBAL and k not in LOCAL[name] and k not in ("arms", "rows"):
            raise KeyError(f"unknown setting {k!r}")
        cfg[k] = v
    cfg["name"] = name
    return cfg


def parse_set(pairs):
    """--set key=value ...   value is read as a Python literal when possible (0.01, True, "paper", [100, "max"])."""
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def describe(cfg):
    """The settings in use, one per line; overridden ones are marked with their GLOBAL value."""
    lines = [f"settings of {cfg['name']}"]
    for k in list(GLOBAL) + [k for k in cfg if k not in GLOBAL and k != "name"]:
        v = cfg[k]
        if k in ("arms", "rows"):
            lines.append(f"  {k}:")
            items = v.items() if isinstance(v, dict) else [(r.get("label", r["dataset"]), {a: b for a, b in r.items() if a != "label"}) for r in v]
            lines += [f"      {a!s:32s} {b}" for a, b in items]
        elif k in GLOBAL and v != GLOBAL[k]:
            lines.append(f"  {k:16s} = {v!r:40}   <- changed (GLOBAL: {GLOBAL[k]!r})")
        else:
            lines.append(f"  {k:16s} = {v!r}")
    return "\n".join(lines)
