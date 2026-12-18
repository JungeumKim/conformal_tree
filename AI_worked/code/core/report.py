"""Tables and figures from the saved records.  Nothing here runs an experiment."""
import csv
from collections import defaultdict

import numpy as np


# ---------------------------------------------------------------------------------------------------------------------
# reading records
# ---------------------------------------------------------------------------------------------------------------------
def value(rec, who, metric):
    """who: "split", an arm name, or a baseline name.  metric: "isl", "cov", "pb", "width", "leaves", "K", "loo.leaf", ...  None if absent."""
    src = rec.get("split") if who == "split" else rec["arms"].get(who, rec["baselines"].get(who))
    for part in metric.split("."):
        if not isinstance(src, dict) or src.get(part) is None:
            return None
        src = src[part]
    return src


def groups(records, full_n_only=False):
    """{(row, n): [records over repetitions]} in the order of first appearance; n sorted within a row."""
    g = defaultdict(list)
    for r in records:
        if not full_n_only or r["is_max"]:
            g[(r["row"], r["n"])].append(r)
    order = list(dict.fromkeys(r["row"] for r in records))
    return dict(sorted(g.items(), key=lambda kv: (order.index(kv[0][0]), kv[0][1])))


def mean_se(xs):
    xs = np.array([x for x in xs if x is not None], float)
    if len(xs) == 0:
        return None, None
    return float(xs.mean()), (float(xs.std(ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else 0.0)


def stat(recs, who, metric):
    return mean_se([value(r, who, metric) for r in recs])


def paired(recs, a, b, metric):
    """mean and standard error of (a - b) over the repetitions where both exist; (None, None) otherwise."""
    d = [value(r, a, metric) - value(r, b, metric) for r in recs if value(r, a, metric) is not None and value(r, b, metric) is not None]
    return mean_se(d)


def verdict(mean, se, lower_is_better=True, z=2.0):
    """'win' / 'tie' / 'loss' of a against b from a paired difference a - b."""
    if mean is None:
        return None
    if abs(mean) <= z * se:
        return "tie"
    return "win" if (mean < 0) == lower_is_better else "loss"


# ---------------------------------------------------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------------------------------------------------
def num(x, digits=3, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.{digits}f}" if pct else f"{x:.{digits}f}"


def pm(mean, se, digits=3, pct=False, signed=False):
    if mean is None:
        return "-"
    k = 100 if pct else 1
    return f"{k * mean:{'+' if signed else ''}.{digits}f} ({k * se:.{digits}f})"


def write_table(stem, header, rows, title="", notes=""):
    """Writes <stem>.txt (aligned), <stem>.csv and <stem>.tex (booktabs tabular); returns the text."""
    rows = [[str(c) for c in r] for r in rows]
    width = [max(len(str(h)), *(len(r[i]) for r in rows)) if rows else len(str(h)) for i, h in enumerate(header)]
    line = lambda r: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, width)))
    text = "\n".join(([title] if title else []) + [line(header), "  ".join("-" * w for w in width)] + [line(r) for r in rows] + ([notes] if notes else [])) + "\n"
    stem.with_suffix(".txt").write_text(text)
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_").replace("->", r"$\to$")
    tex = ["% " + title, r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule", " & ".join(map(esc, header)) + r" \\", r"\midrule"]
    tex += [" & ".join(map(esc, r)) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
    stem.with_suffix(".tex").write_text("\n".join(tex) + "\n")
    return text


# ---------------------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------------------
STYLE = [("#1f77b4", "-", "o"), ("#d95f02", ":", "s"), ("#1b9e77", "-.", "^"), ("#e6ab02", "--", "D"), ("#7570b3", "-", "v"), ("#666666", "--", "x"), ("#e7298a", ":", "P")]


def curves(path, records, series, ylabel, title="", pct=False, hline=None, logy=False):
    """One panel per row, x = calibration size n (log scale), one line per series with a band of +/- 1 standard error.
    series: {label: function(list of records of one (row, n)) -> (mean, se)}"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = groups(records)
    rows = list(dict.fromkeys(k[0] for k in g))
    ncol = min(4, len(rows))
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.0 * nrow), squeeze=False)
    k = 100 if pct else 1
    for ax, row in zip(axes.ravel(), rows):
        ns = [n for (r, n) in g if r == row]
        for (label, fn), (color, ls, mk) in zip(series.items(), STYLE):
            pts = [(n, *fn(g[(row, n)])) for n in ns]
            pts = [(n, m, s) for n, m, s in pts if m is not None]
            if not pts:
                continue
            x, m, s = (np.array(v, float) for v in zip(*pts))
            ax.plot(x, k * m, color=color, ls=ls, marker=mk, ms=3.5, lw=1.4, label=label)
            ax.fill_between(x, k * (m - s), k * (m + s), color=color, alpha=0.15, lw=0)
        if hline is not None:
            ax.axhline(hline, color="k", lw=0.6, ls="--")
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_title(row, fontsize=10, loc="left")
        ax.grid(alpha=0.25)
    for ax in axes.ravel()[len(rows):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("calibration size n (log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 4), frameon=False, fontsize=9)
    if title:
        fig.suptitle(title, y=1.04, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# the letter's figure (Figures R3 and R4): one column per data set, rows ISL / P.B. / empirical coverage
# ---------------------------------------------------------------------------------------------------------------------
LETTER_COLORS = {"split": "#8a8a8a", "ct": "#ec4647", "lw_tree": "#257de0", "cqr_tree": "#00b894", "cart5050": "#7570b3",
                 "ours5050": "#e6ab02", "cqr_nn": "#a6761d"}
LETTER_NAMES = {"lw_tree": "LW tree", "cqr_tree": "CQR tree", "cart5050": "CART 50:50", "ours5050": "Conformal Tree 50:50", "cqr_nn": "CQR neural net"}


def letter_figure(path, records, datasets, ct_arm, competitors, alpha, n_min=40, rate="loo.leaf"):
    """Rows: ISL of each method minus split (% of split's ISL), P.B., empirical coverage with 1 - alpha and 1 - alpha - p_LOOV.
    The same colour means the same method in every row.  Writes <path>.pdf and <path>.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    INK, MUTED, GRID = "#191919", "#555555", "#e3e3e3"
    meth = [("ct", ct_arm, "Conformal Tree", "o", 3.0)] + [(c, c, LETTER_NAMES.get(c, c), mk, 2.0) for c, mk in zip(competitors, "^Dsvx")]
    plt.rcParams.update({"font.size": 13, "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.7, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5})
    sel = [r for r in records if r["dataset"] in datasets and r["n"] >= n_min]
    fig, axes = plt.subplots(3, len(datasets), figsize=(4.9 * len(datasets), 13.6), squeeze=False)
    for j, ds in enumerate(datasets):
        rs = [r for r in sel if r["dataset"] == ds]
        if not rs:
            continue
        g = groups(rs)
        ns = sorted(n for (_, n) in g)
        cells = [g[k] for k in sorted(g, key=lambda k: k[1])]
        a0, a1, a2 = axes[:, j]
        # row 1: ISL minus split, % of split
        curves_ = {}
        for key, who, lab, mk, lw in meth:
            P = []
            for n, recs in zip(ns, cells):
                m, s = paired(recs, who, "split", "isl")
                base = mean_se([value(r, "split", "isl") for r in recs])[0]
                if m is not None:
                    P.append((n, 100 * m / base, 100 * s / base))
            curves_[key] = np.array(P).T if P else None
        cap = max([np.max(np.abs(v[1]) + 2 * v[2]) for k, v in curves_.items() if v is not None and k in ("ct", "lw_tree")] + [5])
        cap = float(np.clip(np.ceil(1.2 * cap / 5) * 5, 10, 60))
        a0.axhspan(-cap, 0, color="#000000", alpha=0.03, lw=0)
        a0.axhline(0, color=LETTER_COLORS["split"], lw=2.4, label="split conformal", zorder=1)
        for key, who, lab, mk, lw in meth:
            if curves_[key] is None:
                continue
            n_, m, s = curves_[key]
            col = LETTER_COLORS.get(key, "#666666")
            a0.fill_between(n_, np.clip(m - 2 * s, -cap, cap), np.clip(m + 2 * s, -cap, cap), color=col, alpha=0.15, lw=0)
            a0.plot(n_, np.clip(m, -cap, cap), color=col, lw=lw, marker=mk, ms=4.5, mec="white", mew=0.6, label=lab, zorder=4 if key == "ct" else 3)
        a0.set_ylim(-cap, cap)
        a0.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
        # row 2: P.B.
        for key, who, lab, mk, lw in meth:
            P = [(n, *stat(recs, who, "pb")) for n, recs in zip(ns, cells)]
            P = np.array([(n, 100 * m, 100 * s) for n, m, s in P if m is not None])
            if len(P):
                col = LETTER_COLORS.get(key, "#666666")
                a1.fill_between(P[:, 0], P[:, 1] - 2 * P[:, 2], P[:, 1] + 2 * P[:, 2], color=col, alpha=0.14, lw=0)
                a1.plot(P[:, 0], P[:, 1], color=col, lw=lw, marker=mk, ms=4.5, mec="white", mew=0.6, zorder=4 if key == "ct" else 3)
        a1.axhline(0, color=LETTER_COLORS["split"], lw=2.4, zorder=1)
        a1.set_ylim(-3, 100)
        a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        # row 3: empirical coverage, the nominal level and 1 - alpha - p_LOOV of Conformal Tree
        for key, who, mk, lw in [("split", "split", "s", 2.0)] + [(k, w, mk, lw) for k, w, _, mk, lw in meth]:
            P = np.array([(n, 100 * m, 100 * s) for n, (m, s) in ((n, stat(recs, who, "cov")) for n, recs in zip(ns, cells)) if m is not None])
            if len(P):
                col = LETTER_COLORS.get(key, "#666666")
                a2.fill_between(P[:, 0], P[:, 1] - 2 * P[:, 2], P[:, 1] + 2 * P[:, 2], color=col, alpha=0.13, lw=0)
                a2.plot(P[:, 0], P[:, 1], color=col, lw=lw, marker=mk, ms=4.5, mec="white", mew=0.6, zorder=4 if key == "ct" else 3)
        a2.axhline(100 * (1 - alpha), color=INK, lw=1.3, ls=(0, (6, 3)), label=r"nominal level $1-\alpha$", zorder=2)
        P = np.array([(n, 100 * (1 - alpha - m), 100 * s) for n, (m, s) in ((n, stat(recs, ct_arm, rate)) for n, recs in zip(ns, cells)) if m is not None])
        if len(P):
            a2.fill_between(P[:, 0], P[:, 1] - 2 * P[:, 2], P[:, 1] + 2 * P[:, 2], color=INK, alpha=0.10, lw=0)
            a2.plot(P[:, 0], P[:, 1], color=INK, lw=2.0, ls=(0, (1, 1.6)), label=r"$1-\alpha-\hat p_{\rm LOOV}$ (Conformal Tree)", zorder=5)
        a2.set_ylim(78, 100)
        a2.set_yticks([80, 85, 90, 95, 100])
        a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        top = max(ns)
        tk = [t for t in ([50, 100, 1000, 10000] if top > 1500 else [50, 100, 500, 1000]) if t <= top * 1.1]
        for ax in (a0, a1, a2):
            ax.set_xscale("log")
            ax.set_xlim(n_min * 0.88, top * 1.15)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_xticks(tk)
            ax.set_xticklabels([f"{t:,}" for t in tk])
            ax.xaxis.set_minor_locator(NullLocator())
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        a0.set_title(f"{rs[0]['row']} (d = {rs[0]['d']})", loc="left", fontsize=18, fontweight="bold", pad=12)
        a2.set_xlabel("calibration size $n$", fontsize=15)
    for ax, lab in zip(axes[:, 0], ("ISL (small is better)", "P.B. (large is better)", "Empirical coverage")):
        ax.set_ylabel(lab, fontsize=20, fontweight="bold", labelpad=10)
    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=2.6, w_pad=1.4)
    h, l = axes[0, 0].get_legend_handles_labels()
    h, l = h[1:] + h[:1], l[1:] + l[:1]                       # methods first, split conformal last
    h2, l2 = axes[2, 0].get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="upper left", bbox_to_anchor=(0.012, 1.0), ncol=6, frameon=False, fontsize=16, handlelength=2.4, columnspacing=1.9)
    fig.savefig(str(path) + ".pdf", facecolor="white")
    fig.savefig(str(path) + ".png", dpi=110, facecolor="white")
    plt.close(fig)
