/* Sparse bitnet agents: each bit of an n-bit chunk has its own short, ordered list of parents,
 * chosen among earlier bits of the stream (same chunk or before).
 *
 * grow_parents(): greedy choice of the list by exact evidence, one coin of volume pi per parent
 *   configuration. A configuration is split only where splitting pays, so parents can matter in
 *   some contexts and not in others.
 * sparse_bits(): all prunings of the ordered lists, summed exactly (context-tree weighting).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { uint64_t key; float lbeta; uint32_t c0, c1; } node_t;
static inline uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h *= 0xff51afd7ed558ccdULL; h ^= h >> 32; return h;
}
typedef struct { node_t *t; uint64_t mask, used; } table_t;
static int grow(table_t *T) {
    uint64_t cap = T->mask + 1, ncap = cap * 2, m = ncap - 1;
    node_t *nt = (node_t *)calloc(ncap, sizeof(node_t));
    if (!nt) return -1;
    for (uint64_t i = 0; i < cap; i++) if (T->t[i].key) {
        uint64_t j = T->t[i].key & m;
        while (nt[j].key) j = (j + 1) & m;
        nt[j] = T->t[i];
    }
    free(T->t); T->t = nt; T->mask = m; return 0;
}

/* Returns the list length; lags[] in order, gain[] = bits saved by each. first = first target bit. */
int grow_parents(const uint8_t *b, int64_t len, int n, int64_t first, const int32_t *cand, int nc,
                 int maxd, double price, int pairs, int32_t *lags, double *gain) {
    int64_t N = first < len ? (len - 1 - first) / n + 1 : 0;
    if (N < 2) return 0;
    double *lh = malloc((N + 2) * sizeof(double)), *l1 = malloc((N + 2) * sizeof(double));
    int32_t *part = calloc(N, 4), *map = malloc(2 * (N + 1) * 4), *c = malloc(4 * (N + 1) * 4);
    char *used = calloc(nc, 1);
    lh[0] = 0; l1[0] = 0;                        /* log2 of rising products: 1/2 (3/2) ... and 1 2 3 ... */
    for (int64_t k = 0; k <= N; k++) { lh[k + 1] = lh[k] + log2(k + 0.5); l1[k + 1] = l1[k] + log2(k + 1.0); }
#define KT(a, z) (l1[(a) + (z)] - lh[a] - lh[z])
    int np = 1, d = 0;
    while (d < maxd) {
        int best = -1, best2 = -1; double bg = 0;
        for (int q = 0; q < nc; q++) if (!used[q]) {
            memset(c, 0, 16 * (size_t)np);
            const uint8_t *x = b + first, *y = x - cand[q];
            for (int64_t t = 0; t < N; t++) c[4 * part[t] + 2 * y[t * n] + x[t * n]]++;
            double g = 0;
            for (int p = 0; p < np; p++) {
                int32_t *u = c + 4 * p;
                double s = KT(u[0] + u[2], u[1] + u[3]) - KT(u[0], u[1]) - KT(u[2], u[3]);
                if (s > 0) g += s;
            }
            if (g > bg) { bg = g; best = q; }
        }
        if (bg <= price && d == 0 && pairs) {     /* nothing helps alone: try every pair (xor-like laws) */
            int64_t S = N < 4096 ? N : 4096; bg = 0; best = -1;
            for (int q = 0; q < nc; q++) for (int r = q + 1; r < nc; r++) {
                int32_t u[8] = {0}; const uint8_t *x = b + first, *y = x - cand[q], *z = x - cand[r];
                for (int64_t t = 0; t < S; t++) u[4 * y[t * n] + 2 * z[t * n] + x[t * n]]++;
                double g = KT(u[0] + u[2] + u[4] + u[6], u[1] + u[3] + u[5] + u[7]) - KT(u[0], u[1]) - KT(u[2], u[3]) - KT(u[4], u[5]) - KT(u[6], u[7]);
                if (g > bg) { bg = g; best = q; best2 = r; }
            }
            if (bg <= 2 * price) break;
        } else if (bg <= price) break;
        for (int rep = 0; rep < 2; rep++) {
            int q = rep ? best2 : best;
            if (q < 0) break;
            used[q] = 1; lags[d] = cand[q]; gain[d++] = rep ? 0 : bg;
            memset(map, 255, 8 * (size_t)np); int m = 0; const uint8_t *y = b + first - cand[q];
            for (int64_t t = 0; t < N; t++) { int32_t *e = &map[2 * part[t] + y[t * n]]; if (*e < 0) *e = m++; part[t] = *e; }
            np = m; if (d >= maxd) break;
        }
    }
    free(lh); free(l1); free(part); free(map); free(c); free(used); return d;
}

/* lags: n rows of stride D; dlen[i] of them used for bit i. Other arguments as in society_bits(). */
int64_t sparse_bits(const uint8_t *b, int64_t len, int n, int phase, int D, const int32_t *lags, const int32_t *dlen,
                    int silent, int64_t learn_until, double *out) {
    if (D > 62) return -1;
    table_t T; T.mask = (1u << 16) - 1; T.used = 0; T.t = calloc(T.mask + 1, sizeof(node_t));
    if (!T.t) return -1;
    for (int64_t t = 0; t < len; t++) {
        if (t < phase) { out[t] = 1; continue; }
        int i = (int)((t - phase) % n), learn = t < learn_until, top = -1;
        const int32_t *L = lags + (size_t)i * D;
        node_t *path[64]; int64_t at[64];
        while (T.used + 66 > (T.mask + 1) / 2) if (grow(&T)) { free(T.t); return -1; }
        uint64_t h = mix(0x51ab3ULL, i + 1);
        for (int k = 0; k <= dlen[i]; k++) {
            if (k) h = mix(h, (t >= L[k - 1] ? b[t - L[k - 1]] : 2) + 1);
            uint64_t key = h ? h : 1, j = key & T.mask;
            while (T.t[j].key && T.t[j].key != key) j = (j + 1) & T.mask;
            int found = T.t[j].key != 0;
            if (!found) { if (!learn) break; T.t[j].key = key; T.used++; }
            path[k] = &T.t[j]; at[k] = j;
            if (found || !silent || k == 0) top = k;
        }
        (void)at;
        double pk[64], pm = 0.5; int x = b[t];
        for (int k = 0; k <= top; k++) pk[k] = (path[k]->c1 + .5) / (path[k]->c0 + path[k]->c1 + 1.);
        double mixp[64];                        /* mixp[k]: answer of the summed agents at depth >= k */
        if (top >= 0) {
            pm = mixp[top] = pk[top];
            for (int k = top - 1; k >= 0; k--) {
                double r = 1. / (1. + exp(path[k]->lbeta));    /* lbeta = log( stop here / go deeper ) */
                pm = mixp[k] = (1 - r) * pk[k] + r * mixp[k + 1];
            }
        }
        out[t] = -log2(x ? pm : 1 - pm);
        if (learn) {
            for (int k = 0; k <= top; k++) {
                if (k < top) {
                    double a = x ? pk[k] : 1 - pk[k], z = x ? mixp[k + 1] : 1 - mixp[k + 1];
                    path[k]->lbeta += (float)(log(a) - log(z));
                }
            }
            for (int k = 0; k <= dlen[i]; k++) { if (x) path[k]->c1++; else path[k]->c0++; }
        }
    }
    int64_t u = T.used; free(T.t); return u;
}
