/* Kernels for volume-scored chunk agents.
 *
 * society_bits(): the whole society of clocked look-back agents, summed exactly.
 *   A clock (n, phase) splits the stream into n-bit chunks. A context is the part of the current
 *   chunk already read plus the last k chunks, k = 0..D. Every pruning of that tree of contexts is
 *   one agent. Each agent leaf holds a coin, integrated uniformly in information volume over its
 *   quarter circle (KT rule), and each keep/split choice costs one bit. The sum over all agents
 *   weighted by 2^-length is computed by context-tree weighting (Willems, Shtarkov, Tjalkens 1995).
 *
 * segment_costs(): exact volume code of every run of blocks, for cutting a stream into regimes.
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
static inline double sigm(double x) { return x > 40 ? 1.0 : x < -40 ? 0.0 : 1.0 / (1.0 + exp(-x)); }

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

/* Returns the number of contexts stored, or -1. out[t] = bits paid for bit t.
 * learn_until: positions >= this are predicted without learning from them.
 * silent = 0: exact sum over agents. silent = 1: an agent that has never met the present context
 * passes to the next shorter one instead of answering 50/50 (still a valid code). */
int64_t society_bits(const uint8_t *b, int64_t len, int n, int phase, int D, double coin_mass,
                     int silent, int64_t learn_until, double *out) {
    if (D > 62 || n < 1) return -1;
    table_t T; T.mask = (1u << 16) - 1; T.used = 0;
    T.t = (node_t *)calloc(T.mask + 1, sizeof(node_t));
    if (!T.t) return -1;
    uint64_t hist[64]; memset(hist, 0, sizeof hist);
    uint64_t cur = 1; int pos = 0;
    for (int64_t t = 0; t < len; t++) {
        if (t < phase) { out[t] = 1.0; continue; }
        node_t *path[64]; uint64_t keys[64]; int found[64];
        while (T.used + (uint64_t)D + 2 > (T.mask + 1) / 2) if (grow(&T)) { free(T.t); return -1; }
        uint64_t h = mix(0x1234567ULL, cur);
        int learn = t < learn_until, top = -1;
        for (int k = 0; k <= D; k++) {
            if (k) h = mix(h, hist[k - 1] + 1);
            keys[k] = h ? h : 1;
            uint64_t j = keys[k] & T.mask;
            while (T.t[j].key && T.t[j].key != keys[k]) j = (j + 1) & T.mask;
            found[k] = T.t[j].key != 0;
            if (!found[k]) {
                if (!learn) break;               /* unseen context: the shorter ones decide */
                T.t[j].key = keys[k]; T.used++;
            }
            path[k] = &T.t[j];
            if (found[k] || !silent || k == 0) top = k;
        }
        /* own coin of each context, then mix from the longest context back to the shortest */
        double pk[64], pw[64];
        double w = 0.5, a = coin_mass;
        for (int k = 0; k <= top; k++) pk[k] = (path[k]->c1 + a) / (path[k]->c0 + path[k]->c1 + 2 * a);
        if (top < 0) pw[0] = 0.5;
        else {
            pw[top] = pk[top];
            for (int k = top - 1; k >= 0; k--) { w = sigm(path[k]->lbeta); pw[k] = w * pk[k] + (1 - w) * pw[k + 1]; }
        }
        double p = pw[0]; int y = b[t];
        double q = y ? p : 1 - p; if (q < 1e-12) q = 1e-12;
        out[t] = -log2(q);
        if (learn) for (int k = 0; k <= D; k++) {
            if (k < top) {
                double qk = y ? pk[k] : 1 - pk[k];
                double qc = y ? pw[k + 1] : 1 - pw[k + 1];
                double l = path[k]->lbeta + log(qk > 1e-300 ? qk : 1e-300) - log(qc > 1e-300 ? qc : 1e-300);
                path[k]->lbeta = l > 60 ? 60 : l < -60 ? -60 : l;
            }
            if (y) path[k]->c1++; else path[k]->c0++;
        }
        cur = (cur << 1) | y; pos++;
        if (pos == n) {
            memmove(hist + 1, hist, sizeof(uint64_t) * 62);
            hist[0] = cur; cur = 1; pos = 0;
        }
    }
    int64_t used = (int64_t)T.used; free(T.t); return used;
}

/* cost[s*nb + e] = exact volume code (bits) of blocks s..e read as n-bit chunks, restarting at s.
 * Bits that do not fill a chunk cost 1 bit each. */
int segment_costs(const uint8_t *b, int64_t len, int n, int block, int max_blocks, double *cost) {
    int64_t nb = len / block; uint64_t K = 1ULL << n; double k = 0.5 * (double)K;
    uint32_t *c = (uint32_t *)malloc(K * sizeof(uint32_t)); if (!c) return -1;
    for (int64_t s = 0; s < nb; s++) {
        memset(c, 0, K * sizeof(uint32_t));
        double tot = 0; uint64_t cur = 0; int pos = 0; int64_t N = 0;
        for (int64_t e = s; e < nb && e < s + max_blocks; e++) {
            for (int64_t t = e * block; t < (e + 1) * block; t++) {
                cur = (cur << 1) | b[t];
                if (++pos == n) { tot -= log2((c[cur] + 0.5) / (N + k)); c[cur]++; N++; cur = 0; pos = 0; }
            }
            cost[s * nb + e] = tot + pos;
        }
    }
    free(c); return 0;
}

/* Several societies reading the same chunks through different look-backs, pooled.
 *
 * ctx[c*T*D + m*D + (k-1)]: key of look-back level k (1..D) of society m before chunk c.
 *   Key 0 means "this level does not exist here". Level 0 is always the chunk read so far.
 * Each society is summed exactly as in society_bits. Their next-bit probabilities are pooled as
 *   log-odds = sum_m w_m * log-odds_m,  with w learned online from the coding cost (rate lr).
 *   lr = 0 pools by plausibility instead: arithmetic mean weighted by past evidence.
 */
int64_t pooled_society_bits(const uint8_t *b, int64_t nchunks, int n, int T, int D, const uint64_t *ctx,
                            int silent, double lr, int64_t learn_chunks, double *out, double *w_out) {
    if (T > 8 || D > 31) return -1;
    table_t H; H.mask = (1u << 18) - 1; H.used = 0;
    H.t = (node_t *)calloc(H.mask + 1, sizeof(node_t)); if (!H.t) return -1;
    double lw[8], W[8]; for (int m = 0; m < T; m++) { lw[m] = 0; W[m] = 1.0 / T; }
    /* one weight set per position in the chunk */
    double *WP = (double *)malloc(sizeof(double) * T * n);
    for (int i = 0; i < T * n; i++) WP[i] = 1.0 / T;
    for (int64_t c = 0; c < nchunks; c++) {
        uint64_t cur = 1; int learn = c < learn_chunks;
        for (int i = 0; i < n; i++) {
            node_t *path[8][32]; int top[8]; double pk[8][32], pw[8][32], st[8];
            while (H.used + (uint64_t)T * (D + 1) + 2 > (H.mask + 1) / 2) if (grow(&H)) { free(H.t); free(WP); return -1; }
            for (int m = 0; m < T; m++) {
                top[m] = -1;
                for (int k = 0; k <= D; k++) {
                    uint64_t lv = k ? ctx[(c * T + m) * D + k - 1] : 1;
                    path[m][k] = 0;
                    if (!lv) break;
                    uint64_t key = mix(mix(mix(0xabcdefULL, lv), (uint64_t)(m * 64 + k)), cur); if (!key) key = 1;
                    uint64_t j = key & H.mask;
                    while (H.t[j].key && H.t[j].key != key) j = (j + 1) & H.mask;
                    int found = H.t[j].key != 0;
                    if (!found) { if (!learn) break; H.t[j].key = key; H.used++; }
                    path[m][k] = &H.t[j];
                    if (found || !silent || k == 0) top[m] = k;
                }
                if (top[m] < 0) { pw[m][0] = 0.5; st[m] = 0; continue; }
                for (int k = 0; k <= top[m]; k++) pk[m][k] = (path[m][k]->c1 + 0.5) / (path[m][k]->c0 + path[m][k]->c1 + 1.0);
                pw[m][top[m]] = pk[m][top[m]];
                for (int k = top[m] - 1; k >= 0; k--) { double w = sigm(path[m][k]->lbeta); pw[m][k] = w * pk[m][k] + (1 - w) * pw[m][k + 1]; }
                double p = pw[m][0]; if (p < 1e-9) p = 1e-9; if (p > 1 - 1e-9) p = 1 - 1e-9;
                st[m] = log(p / (1 - p));
            }
            double p, *w = WP + i * T;
            if (lr > 0) { double s = 0; for (int m = 0; m < T; m++) s += w[m] * st[m]; p = sigm(s); }
            else {
                double mx = lw[0], z = 0; for (int m = 1; m < T; m++) if (lw[m] > mx) mx = lw[m];
                p = 0; for (int m = 0; m < T; m++) { W[m] = exp(lw[m] - mx); z += W[m]; } 
                for (int m = 0; m < T; m++) { W[m] /= z; p += W[m] * pw[m][0]; }
            }
            if (p < 1e-9) p = 1e-9; if (p > 1 - 1e-9) p = 1 - 1e-9;
            int y = b[c * n + i];
            out[c * n + i] = -log2(y ? p : 1 - p);
            if (learn) {
                for (int m = 0; m < T; m++) {
                    if (lr > 0) w[m] += lr * (y - p) * st[m];
                    else { double q = y ? pw[m][0] : 1 - pw[m][0]; lw[m] = 0.998 * lw[m] + log(q > 1e-12 ? q : 1e-12); }
                    for (int k = 0; k <= D && path[m][k]; k++) {
                        if (k < top[m]) {
                            double qk = y ? pk[m][k] : 1 - pk[m][k], qc = y ? pw[m][k + 1] : 1 - pw[m][k + 1];
                            double l = path[m][k]->lbeta + log(qk > 1e-300 ? qk : 1e-300) - log(qc > 1e-300 ? qc : 1e-300);
                            path[m][k]->lbeta = l > 60 ? 60 : l < -60 ? -60 : l;
                        }
                        if (y) path[m][k]->c1++; else path[m][k]->c0++;
                    }
                }
            }
            cur = (cur << 1) | y;
        }
    }
    for (int m = 0; m < T; m++) { w_out[m] = 0; for (int i = 0; i < n; i++) w_out[m] += lr > 0 ? WP[i * T + m] / n : W[m] / n; }
    int64_t u = (int64_t)H.used; free(H.t); free(WP); return u;
}
