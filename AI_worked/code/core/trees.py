"""All tree variants behind one interface.

    spec(cfg, cell, arm, row)   -> Spec: the settings of one tree, resolved from configure.py
    build(X, ts, dom, spec)     -> a fitted tree with
        .leaf                   leaf label of every calibration point
        .n_leaves
        .apply(Xq)              leaf labels of new points (ordinary routing)
        .radii(Xq, s, alpha)    per-leaf conformal radius for every test point; with hallucination the tree is refitted with the test
                                covariate counted and its score hidden
        .loo(points)            leave-one-out change counts (see below)

Two engines:
    "authors"  conformal_tree._utils.fast_dyadic.DyadicSummaryCache, unchanged.  Dyadic cuts.  range = the paper's tree.
               top1 and sse use a subclass that replaces only the split statistic; partition bookkeeping, eligibility, tie order, leaf cap and
               the hidden-point logic stay the authors' code.
    "c"        ctree.c, AI-written.  Dyadic, grid and free cuts; range, top1 and sse.  check_engines.py compares it with the authors' engine.

Leave-one-out, for calibration point i (the reference is the tree on all n points with all scores; K is not changed):
    hallucination tree:  x_i stays counted, its score is hidden          ordinary tree:  point i is removed and routed through the new tree
    leaf         the set of other calibration points in i's leaf differs from the reference
    tree         leaf, or the grouping of the other n - 1 points differs anywhere
    leaf_region, tree_region   the same two questions asked of the leaf regions (authors' engine only; the letter's Table R1 definition)
"""
import ctypes
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from conformal_tree._utils.fast_dyadic import DyadicSummaryCache, SplitSummary, _child_path, conformal_threshold   # authors
from . import data

HERE = Path(__file__).resolve().parent
CUTS = {"dyadic": 0, "grid": 1, "free": 2}
CRITERIA = {"range": 0, "sse": 1, "top1": 2}


# ---------------------------------------------------------------------------------------------------------------------
# settings of one tree
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Spec:
    cut: str
    criterion: str
    eta: float
    m: int
    K: int
    depth: int              # 0 = no depth cap
    hallucination: bool
    engine: str             # "authors" | "c"


def spec(cfg, cell, arm=None, row=None, n=None):
    """GLOBAL / LOCAL tree keys, then the data's own defaults (classification rows), then the row, then the arm."""
    s = {k: cfg[k] for k in ("m", "K", "cut", "criterion", "hallucination", "eta", "max_depth", "engine")}
    for extra in (cell.defaults, {k: v for k, v in (row or {}).items() if k not in ("label", "dataset")}, arm):
        s.update(extra or {})
    if s["cut"] not in CUTS or s["criterion"] not in CRITERIA:
        raise ValueError(f"unknown cut / criterion: {s['cut']} / {s['criterion']}")
    n = cell.n if n is None else n
    K = max(2, n // s["m"]) if s["K"] == "n//m" else data.PAPER_K[cell.dataset] if s["K"] == "paper" else int(s["K"])
    eta = s["eta"][s["criterion"]] if isinstance(s["eta"], dict) else float(s["eta"])
    depth = s["max_depth"][s["cut"]] if isinstance(s["max_depth"], dict) else s["max_depth"]
    engine = s["engine"]
    if engine == "auto":
        engine = "authors" if s["cut"] == "dyadic" and s["criterion"] in ("range", "top1") else "c"
    if engine == "authors" and s["cut"] != "dyadic":
        raise ValueError("the authors' engine has dyadic cuts only")
    return Spec(s["cut"], s["criterion"], eta, int(s["m"]), K, int(depth or 0), bool(s["hallucination"]), engine)


def build(X, ts, dom, sp):
    return (AuthorsTree if sp.engine == "authors" else CTree)(X, ts, dom, sp)


def same_grouping(a, b):
    """True when two label vectors define the same partition of the points."""
    return len(set(zip(a.tolist(), b.tolist()))) == len(set(a.tolist())) == len(set(b.tolist()))


def _leaf_radii(leaf_cal, leaf_test, s, alpha):
    off = {l: conformal_threshold(s[leaf_cal == l], alpha) for l in np.unique(leaf_test)}
    return np.array([off[l] for l in leaf_test])


# ---------------------------------------------------------------------------------------------------------------------
# authors' engine
# ---------------------------------------------------------------------------------------------------------------------
class _StatisticCache(DyadicSummaryCache):
    """Authors' tree with another split statistic.  super().summary() does the authors' bookkeeping (children, bounds); only the
    improvement `value` and the multiplier `rate` are recomputed, with the authors' formulas applied to the new statistic."""
    statistic = "top1"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._replaced = set()

    def summary(self, path, direction):
        key = (path, int(direction))
        if key in self._replaced:
            return self._summaries[key]
        base = super().summary(path, direction)
        value = rate = -math.inf
        if len(base.left) and len(base.right):
            s = self.tree_scores
            p, l, r = s[self._indices[path]], s[base.left], s[base.right]
            if self.statistic == "top1":
                parent, child = float(p.max()), 0.5 * (float(l.max()) + float(r.max()))
            else:                                   # sse
                parent, child = float(((p - p.mean()) ** 2).sum()), float(((l - l.mean()) ** 2).sum() + ((r - r.mean()) ** 2).sum())
            value = parent - child
            rate = parent / child - 1.0 if child > 0 else (math.inf if parent > 0 else -math.inf)
        ans = SplitSummary(left=base.left, right=base.right, value=value, rate=rate)
        self._summaries[key] = ans
        self._replaced.add(key)
        return ans


class _Top1Cache(_StatisticCache):
    statistic = "top1"


class _SSECache(_StatisticCache):
    statistic = "sse"


def _cache(X, ts, dom, sp):
    cls = {"range": DyadicSummaryCache, "top1": _Top1Cache, "sse": _SSECache}[sp.criterion]
    return cls(X, ts, dom, sp.m, sp.K, sp.depth or 10 ** 6, sp.eta)


def _labels(tree, n):
    """Integer leaf label per calibration point of a fitted authors' tree (-1 for a point not in the fit)."""
    lab = np.full(n, -1)
    for k, p in enumerate(sorted(tree.leaves)):
        lab[tree.calibration_indices(p)] = k
    return lab


def _regions(cache, tree):
    return frozenset(cache.bounds(p).tobytes() for p in tree.leaves)


class AuthorsTree:
    engine = "authors"

    def __init__(self, X, ts, dom, sp):
        self.X, self.ts, self.dom, self.sp = X, ts, dom, sp
        self.cache = _cache(X, ts, dom, sp)
        self._tight_memo = {}
        self.T, self._seen0 = self._fit_recorded(None)
        self._examined = list(self.cache._summaries.items())        # the cells the ordinary fit looked at (read only)
        self.last = {}                                              # counts of the last radii() call
        self._tight_memo = {}
        self._index = {p: k for k, p in enumerate(sorted(self.T.leaves))}
        self.leaf = _labels(self.T, len(X))
        self.n_leaves, self.depth = self.T.n_leaves, self.T.depth

    def apply(self, Xq):
        return np.array([self._index[p] for p in self.T.apply(Xq)])

    def _fit_recorded(self, x):
        """One fit of the authors' cache (x = counted-but-hidden test point, or None).  Also returns the set of cells whose candidate
        splits the fit examined."""
        seen, original = set(), self.cache.summary

        def recording(path, direction):
            seen.add(path)
            return original(path, direction)

        self.cache.summary = recording                  # instance attribute over the authors' method; removed again below
        try:
            T = self.cache.fit() if x is None else self.cache.fit(hidden_x=x)
        finally:
            del self.cache.summary
        return T, seen

    def _tight_cells(self, seen):
        """The child cells with exactly m - 1 calibration points among the candidate splits of the examined cells (as paths).
        A counted-but-hidden test point changes a decision of a fit only by lying in one of them (it lifts the count to m)."""
        memo, out = self._tight_memo, []
        for path in seen:
            cells = memo.get(path)
            if cells is None:
                cells = memo[path] = [_child_path(path, int(j), side) for j in self.cache.directions(path)
                                      for side, idx in enumerate((self.cache._summaries[(path, int(j))].left, self.cache._summaries[(path, int(j))].right))
                                      if len(idx) == self.sp.m - 1]
            out.extend(cells)
        return out

    def _inside(self, cell, Xq, memo):
        """Membership of every test point in a cell under the tree's routing rule (<= midpoint goes left; outermost cells are unbounded)."""
        ans = memo.get(cell)
        if ans is None:
            b = self.cache._bounds[cell]
            ans = np.ones(len(Xq), bool)
            for j in np.flatnonzero(b[:, 0] > self.dom[:, 0]):
                ans &= Xq[:, j] > b[j, 0]
            for j in np.flatnonzero(b[:, 1] < self.dom[:, 1]):
                ans &= Xq[:, j] <= b[j, 1]
            memo[cell] = ans
        return ans

    def radii(self, Xq, s, alpha, reuse=True):
        """Returns (radius per test point, share of test points for which a new tree was fitted).  self.last holds the counts.

        Hallucination (Algorithm 3): the test point is counted in the cells and its score is hidden, so it enters a fit only through
        the minimum-leaf-size checks, and only in child cells with exactly m - 1 calibration points ("tight" cells).
          reuse=True    every fitted tree is stored with the tight cells its own fit examined and with the in/out pattern of the point
                        it was fitted for.  A test point with the same pattern on those cells has exactly that tree: all decisions of
                        the fit are the same.  The calibration-only tree is the first stored tree (pattern: in none of its tight cells).
                        A new tree is fitted only when no stored tree matches.  (Here all test points are known, so each new tree is
                        matched against the remaining points at once; one point at a time gives the same trees.)
          reuse=False   the earlier rule: one new fit for every test point that lies in a tight cell of the calibration-only fit."""
        r = _leaf_radii(self.leaf, self.apply(Xq), s, alpha)
        self.last = dict(points=len(Xq), flagged=0, fits=0)
        if not self.sp.hallucination:
            return r, 0.0
        memo = {}
        flag = np.zeros(len(Xq), bool)
        for cell in self._tight_cells(self._seen0):
            flag |= self._inside(cell, Xq, memo)
        pending = np.flatnonzero(flag)
        self.last["flagged"] = len(pending)
        if not reuse:
            for j in pending:
                Th = self.cache.fit(hidden_x=Xq[j])
                r[j] = conformal_threshold(s[Th.calibration_indices(Th.hidden_leaf)], alpha)
            self.last["fits"] = len(pending)
            return r, len(pending) / max(1, len(Xq))
        while len(pending):
            j = pending[0]
            Th, seen = self._fit_recorded(Xq[j])
            self.last["fits"] += 1
            same = np.ones(len(pending), bool)                         # same in/out pattern as point j on the tight cells of this fit
            for cell in self._tight_cells(seen):
                inside = self._inside(cell, Xq, memo)
                same &= inside[pending] == inside[j]
            radius = {}
            for i, leaf in zip(pending[same], Th.apply(Xq[pending[same]])):
                if leaf not in radius:
                    radius[leaf] = conformal_threshold(s[Th.calibration_indices(leaf)], alpha)
                r[i] = radius[leaf]
            pending = pending[~same]
        return r, self.last["fits"] / max(1, len(Xq))

    def _candidates(self, hidden):
        """Points whose removal (or hidden score) can change the fit; every other point gives the identical tree.
        Valid for range and top1 (the statistic depends on extremes only).  For sse every point is a candidate."""
        if self.sp.criterion == "sse":
            return None
        ts, m = self.ts, self.sp.m
        ext, tight = {int(np.argmax(ts)), int(np.argmin(ts))}, set()
        for _, sm in self._examined:
            if len(sm.left) and len(sm.right):
                for ix in (sm.left, sm.right):
                    ext.add(int(ix[np.argmax(ts[ix])]))
                    ext.add(int(ix[np.argmin(ts[ix])]))
                    if len(ix) == m and len(sm.left) >= m and len(sm.right) >= m:
                        tight.update(map(int, ix))          # removing a point drops this child below m
        return ext if hidden else ext | tight

    def loo(self, points):
        hidden = self.sp.hallucination
        cand = self._candidates(hidden)
        n = len(self.X)
        full_regions = _regions(self.cache, self.T)
        paths = sorted(self.T.leaves)
        out = dict(leaf=0, tree=0, leaf_region=0, tree_region=0, tried=len(points), refits=0)
        for i in map(int, points):
            if cand is not None and i not in cand:
                continue
            out["refits"] += 1
            keep = np.ones(n, bool)
            keep[i] = False
            imap = np.flatnonzero(keep)
            c2 = _cache(self.X[keep], self.ts[keep], self.dom, self.sp)
            T2 = c2.fit(hidden_x=self.X[i]) if hidden else c2.fit()
            leaf2 = T2.hidden_leaf if hidden else T2.route_one(self.X[i])
            ref_path = paths[self.leaf[i]]
            out["tree_region"] += _regions(c2, T2) != full_regions
            out["leaf_region"] += c2.bounds(leaf2).tobytes() != self.cache.bounds(ref_path).tobytes()
            mates = set(imap[T2.calibration_indices(leaf2)].tolist())
            ref = set(self.T.calibration_indices(ref_path).tolist()) - {i}
            dl = mates != ref
            out["leaf"] += dl
            out["tree"] += dl or not same_grouping(_labels(T2, n - 1), self.leaf[keep])
        return out


# ---------------------------------------------------------------------------------------------------------------------
# C engine (AI-written)
# ---------------------------------------------------------------------------------------------------------------------
_LIB = None


def compile_c():
    """Builds ctree.so next to ctree.c when missing or older than the source.  Needs a C compiler (`cc`)."""
    src, so = HERE / "ctree.c", HERE / "ctree.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        try:
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(so), str(src), "-lm"], check=True)
        except (OSError, subprocess.CalledProcessError) as e:
            raise RuntimeError("could not compile experiments/core/ctree.c; a C compiler is needed (on a Mac: xcode-select --install)") from e
    return so


def _lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(str(compile_c()))
        dp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        ip = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        i, f = ctypes.c_int, ctypes.c_double
        L.fit_tree.argtypes = [dp, dp, ip, ip, i, i, dp, dp, i, i, i, f, i, i, i, ip, ip, dp, ip, ip]
        L.fit_tree.restype = i
        L.apply_tree.argtypes = [dp, i, i, ip, dp, ip, ip, ip]
        L.insert_order.argtypes = [dp, ip, i, i, ip]
        _LIB = L
    return _LIB


class _CFit:
    """One call of fit_tree.  status: 0 = ordinary point, 1 = counted but score hidden, 2 = absent."""

    def __init__(self, X, s, status, order, dom, sp):
        N, d = X.shape
        mx = 2 * sp.K + 1
        self.d = d
        self.leaf, self.feat, self.thr = np.empty(N, np.int32), np.empty(mx, np.int32), np.empty(mx)
        self.l, self.r = np.empty(mx, np.int32), np.empty(mx, np.int32)
        nn = _lib().fit_tree(X, s, status, order, N, d, np.ascontiguousarray(dom[:, 0]), np.ascontiguousarray(dom[:, 1]), sp.m, sp.K, sp.depth,
                             sp.eta, CUTS[sp.cut], CRITERIA[sp.criterion], 256, self.leaf, self.feat, self.thr, self.l, self.r)
        self.n_leaves = (nn + 1) // 2

    def apply(self, Xq):
        Xq = np.ascontiguousarray(Xq, dtype=np.float64)
        out = np.empty(len(Xq), np.int32)
        _lib().apply_tree(Xq, len(Xq), self.d, self.feat, self.thr, self.l, self.r, out)
        return out


class CTree:
    engine = "c"
    depth = None

    def __init__(self, X, ts, dom, sp):
        self.X, self.ts, self.dom, self.sp = np.ascontiguousarray(X, dtype=float), np.ascontiguousarray(ts, dtype=float), np.ascontiguousarray(dom, dtype=float), sp
        n = len(self.X)
        self.order = np.ascontiguousarray(np.stack([np.argsort(self.X[:, j], kind="stable") for j in range(self.X.shape[1])]).astype(np.int32))
        self.st0 = np.zeros(n, np.int32)
        self.f = _CFit(self.X, self.ts, self.st0, self.order, self.dom, sp)
        self.leaf, self.n_leaves = self.f.leaf, self.f.n_leaves

    def apply(self, Xq):
        return self.f.apply(Xq)

    def radii(self, Xq, s, alpha):
        if not self.sp.hallucination:
            return _leaf_radii(self.leaf, self.apply(Xq), s, alpha), 0.0
        n, d = self.X.shape
        Xa = np.ascontiguousarray(np.vstack([self.X, self.X[:1]]))
        sa, sta = np.append(self.ts, 0.0), np.append(self.st0, 1).astype(np.int32)
        oj = np.empty((d, n + 1), np.int32)
        r = np.empty(len(Xq))
        for j in range(len(Xq)):                       # one refit per test point, with the test covariate as a hidden row
            Xa[n] = Xq[j]
            _lib().insert_order(Xa, self.order, n, d, oj)
            H = _CFit(Xa, sa, sta, oj, self.dom, self.sp)
            r[j] = conformal_threshold(s[H.leaf[:n] == H.leaf[n]], alpha)
        return r, 1.0

    def loo(self, points):
        hidden = self.sp.hallucination
        n = len(self.X)
        out = dict(leaf=0, tree=0, tried=len(points), refits=len(points))
        for i in map(int, points):
            others = np.ones(n, bool)
            others[i] = False
            st = self.st0.copy()
            st[i] = 1 if hidden else 2
            G = _CFit(self.X, self.ts, st, self.order, self.dom, self.sp)
            li = G.leaf[i] if hidden else G.apply(self.X[i:i + 1])[0]
            dl = not np.array_equal((G.leaf == li)[others], (self.leaf == self.leaf[i])[others])
            out["leaf"] += dl
            out["tree"] += dl or not same_grouping(G.leaf[others], self.leaf[others])
        return out
