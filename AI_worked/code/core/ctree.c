// AI-written tree engine (not the authors' code).  Source: tree.c of the 2026-12 ablation; the top1 criterion (crit 2) was added on 2026-12-14.
// Greedy best-first partition tree on conformity scores.
// knot: 0 = dyadic midpoint of the current cell, 1 = any dyadic grid point (k/G of the domain) inside the cell, 2 = between observed values (CART)
// crit: 0 = range (parent range - mean child range; rate = parent/meanchild - 1 > eta), 1 = SSE (parent - children; rate = parent/children - 1 > eta)
//       2 = top1 (parent max - mean child max; rate = parent max / mean child max - 1 > eta)
// status: 0 = ordinary point, 1 = hidden (counted for the minimum leaf size, score not used), 2 = absent
// routing: x <= thr goes left.
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { int n; int *idx; double *blo, *bhi; int *klo, *khi; int depth; double val; int bd; double bthr; int bk; int leaf; int l, r; } Node;

static int D, M, KNOT, CRIT, G; static double ETA; static const double *X, *S, *LO, *HI; static const int *ST;
static double *pmx, *pmn, *smx, *smn, *psum, *psq; static int *pcnt;

static double knot_thr(int j, int k) { return LO[j] + (HI[j] - LO[j]) * ((double)k / (double)G); }

static void eval_node(Node *nd, int maxdepth) {
    nd->val = -INFINITY; nd->bd = -1;
    if (maxdepth > 0 && nd->depth >= maxdepth) return;
    int c = nd->n; if (c < 2 * M) return;
    for (int j = 0; j < D; j++) {
        const int *ix = nd->idx + (size_t)j * c;
        // prefix / suffix statistics over scored points
        double mx = -INFINITY, mn = INFINITY, sm = 0, sq = 0; int cn = 0;
        for (int p = 0; p < c; p++) { int i = ix[p]; if (ST[i] == 0) { double v = S[i]; if (v > mx) mx = v; if (v < mn) mn = v; sm += v; sq += v * v; cn++; } pmx[p] = mx; pmn[p] = mn; psum[p] = sm; psq[p] = sq; pcnt[p] = cn; }
        int tot = cn; double tsum = sm, tsq = sq, tmx = mx, tmn = mn;
        mx = -INFINITY; mn = INFINITY;
        for (int p = c - 1; p >= 0; p--) { smx[p] = mx; smn[p] = mn; int i = ix[p]; if (ST[i] == 0) { double v = S[i]; if (v > mx) mx = v; if (v < mn) mn = v; } }   // smx[p] = stats of positions > p
        if (tot < 2) continue;
        double par = CRIT == 0 ? tmx - tmn : (CRIT == 2 ? tmx : tsq - tsum * tsum / tot);
        int p0 = M - 1, p1 = c - M - 1;   // left = positions 0..p, needs p+1 >= M and c-p-1 >= M
        double mid = 0; int pm = -2;
        if (KNOT == 0) {
            mid = 0.5 * (nd->blo[j] + nd->bhi[j]); pm = -1;
            int a = 0, b = c;   // number of points with x <= mid
            while (a < b) { int h = (a + b) / 2; if (X[(size_t)ix[h] * D + j] <= mid) a = h + 1; else b = h; }
            pm = a - 1; if (pm < p0 || pm > p1) continue; p0 = p1 = pm;
        }
        for (int p = p0; p <= p1; p++) {
            double xa = X[(size_t)ix[p] * D + j], xb = X[(size_t)ix[p + 1] * D + j]; double thr; int kk = -1;
            if (KNOT == 0) thr = mid;
            else {
                if (!(xa < xb)) continue;
                if (KNOT == 2) { thr = 0.5 * (xa + xb); if (!(thr < xb)) thr = xa; }
                else {
                    double w = HI[j] - LO[j]; if (!(w > 0)) continue;
                    kk = (int)ceil((xa - LO[j]) / w * G);
                    while (knot_thr(j, kk) < xa) kk++;
                    while (knot_thr(j, kk - 1) >= xa) kk--;
                    thr = knot_thr(j, kk);
                    if (!(thr < xb)) continue;
                    if (kk <= nd->klo[j] || kk >= nd->khi[j]) continue;
                }
            }
            int nl = pcnt[p], nr = tot - nl; if (nl < 1 || nr < 1) continue;
            double val, rate;
            if (CRIT == 0) {
                double ch = 0.5 * ((pmx[p] - pmn[p]) + (smx[p] - smn[p])); val = par - ch;
                rate = ch > 0 ? par / ch - 1.0 : (par > 0 ? INFINITY : -INFINITY);
            } else if (CRIT == 2) {
                double ch = 0.5 * (pmx[p] + smx[p]); val = par - ch;
                rate = ch > 0 ? par / ch - 1.0 : (par > 0 ? INFINITY : -INFINITY);
            } else {
                double sl = psum[p], ql = psq[p], sr = tsum - sl, qr = tsq - ql; double ch = (ql - sl * sl / nl) + (qr - sr * sr / nr); if (ch < 0) ch = 0; val = par - ch;
                rate = ch > 0 ? par / ch - 1.0 : (par > 0 ? INFINITY : -INFINITY);
            }
            if (!(rate > ETA)) continue;
            // SSE is accumulated in a different order for each direction, so two directions that give the same split can differ by rounding;
            // such near-ties go to the lower direction, as exact ties do for range and top1.
            double tol = CRIT == 1 ? 1e-12 * fabs(par) : 0.0;
            if (val > nd->val + tol) { nd->val = val; nd->bd = j; nd->bthr = thr; nd->bk = kk; }
        }
    }
}

int fit_tree(const double *Xa, const double *Sa, const int *status, const int *order, int N, int d, const double *lo, const double *hi,
             int m, int K, int maxdepth, double eta, int knot, int crit, int g,
             int *leaf_out, int *feat, double *thr, int *lch, int *rch) {
    X = Xa; S = Sa; ST = status; LO = lo; HI = hi; D = d; M = m; KNOT = knot; CRIT = crit; G = g; ETA = eta;
    int maxn = 2 * K + 1; Node *nodes = (Node *)calloc(maxn, sizeof(Node));
    pmx = malloc(sizeof(double) * N); pmn = malloc(sizeof(double) * N); smx = malloc(sizeof(double) * N); smn = malloc(sizeof(double) * N); psum = malloc(sizeof(double) * N); psq = malloc(sizeof(double) * N); pcnt = malloc(sizeof(int) * N);
    char *side = malloc(N);
    int c = 0; for (int i = 0; i < N; i++) if (status[i] != 2) c++;
    Node *root = &nodes[0]; root->n = c; root->idx = malloc(sizeof(int) * (size_t)d * (c > 0 ? c : 1)); root->depth = 0; root->leaf = 1; root->l = root->r = -1;
    for (int j = 0; j < d; j++) { int q = 0; for (int p = 0; p < N; p++) { int i = order[(size_t)j * N + p]; if (status[i] != 2) root->idx[(size_t)j * c + q++] = i; } }
    root->blo = malloc(sizeof(double) * d); root->bhi = malloc(sizeof(double) * d); root->klo = malloc(sizeof(int) * d); root->khi = malloc(sizeof(int) * d);
    for (int j = 0; j < d; j++) { root->blo[j] = lo[j]; root->bhi[j] = hi[j]; root->klo[j] = 0; root->khi[j] = g; }
    int nn = 1, leaves = 1; eval_node(root, maxdepth);
    while (leaves < K) {
        int b = -1; double bv = -INFINITY;
        for (int t = 0; t < nn; t++) if (nodes[t].leaf && nodes[t].bd >= 0 && nodes[t].val > bv) { bv = nodes[t].val; b = t; }
        if (b < 0) break;
        Node *P = &nodes[b]; int j = P->bd; double th = P->bthr; int cn = P->n, nl = 0;
        const int *ix = P->idx + (size_t)j * cn;
        for (int p = 0; p < cn; p++) { int i = ix[p]; side[i] = X[(size_t)i * d + j] <= th; nl += side[i]; }
        Node *L = &nodes[nn], *R = &nodes[nn + 1]; P->l = nn; P->r = nn + 1; P->leaf = 0;
        L->n = nl; R->n = cn - nl; L->idx = malloc(sizeof(int) * (size_t)d * (nl > 0 ? nl : 1)); R->idx = malloc(sizeof(int) * (size_t)d * (cn - nl > 0 ? cn - nl : 1));
        for (int jj = 0; jj < d; jj++) { const int *src = P->idx + (size_t)jj * cn; int *dl = L->idx + (size_t)jj * nl, *dr = R->idx + (size_t)jj * (cn - nl); int a = 0, e = 0; for (int p = 0; p < cn; p++) { int i = src[p]; if (side[i]) dl[a++] = i; else dr[e++] = i; } }
        for (int s2 = 0; s2 < 2; s2++) { Node *C = s2 ? R : L; C->depth = P->depth + 1; C->leaf = 1; C->l = C->r = -1; C->blo = malloc(sizeof(double) * d); C->bhi = malloc(sizeof(double) * d); C->klo = malloc(sizeof(int) * d); C->khi = malloc(sizeof(int) * d);
            memcpy(C->blo, P->blo, sizeof(double) * d); memcpy(C->bhi, P->bhi, sizeof(double) * d); memcpy(C->klo, P->klo, sizeof(int) * d); memcpy(C->khi, P->khi, sizeof(int) * d); }
        L->bhi[j] = th; R->blo[j] = th; if (knot == 1) { L->khi[j] = P->bk; R->klo[j] = P->bk; }
        free(P->idx); P->idx = NULL; nn += 2; leaves++;
        if (leaves >= K) break;
        eval_node(L, maxdepth); eval_node(R, maxdepth);
    }
    for (int i = 0; i < N; i++) leaf_out[i] = -1;
    for (int t = 0; t < nn; t++) { Node *q = &nodes[t]; feat[t] = q->leaf ? -1 : q->bd; thr[t] = q->leaf ? 0 : q->bthr; lch[t] = q->l; rch[t] = q->r;
        if (q->leaf) for (int p = 0; p < q->n; p++) leaf_out[q->idx[p]] = t;
        free(q->idx); free(q->blo); free(q->bhi); free(q->klo); free(q->khi); }
    free(nodes); free(pmx); free(pmn); free(smx); free(smn); free(psum); free(psq); free(pcnt); free(side);
    return nn;
}

void apply_tree(const double *Xq, int nq, int d, const int *feat, const double *thr, const int *lch, const int *rch, int *out) {
    for (int i = 0; i < nq; i++) { int t = 0; while (feat[t] >= 0) t = Xq[(size_t)i * d + feat[t]] <= thr[t] ? lch[t] : rch[t]; out[i] = t; }
}

// order_base: d x N sorted orders of rows 0..N-1; the new point is row N of Xa; writes d x (N+1)
void insert_order(const double *Xa, const int *order_base, int N, int d, int *order_new) {
    for (int j = 0; j < d; j++) { const int *ob = order_base + (size_t)j * N; int *on = order_new + (size_t)j * (N + 1); double v = Xa[(size_t)N * d + j];
        int a = 0, b = N; while (a < b) { int h = (a + b) / 2; if (Xa[(size_t)ob[h] * d + j] <= v) a = h + 1; else b = h; }
        memcpy(on, ob, sizeof(int) * a); on[a] = N; memcpy(on + a + 1, ob + a, sizeof(int) * (N - a)); }
}
