/* Kraft-exact lookup observer C kernel supporting both single-proposal and
 * OpenMP-parallel Multi-Match Self-Dual TOI Droplet (nu=1/2) distributional observers.
 *
 * Exact mixture probability at every token t in [0, n) (INCLUDING EMPTY_ID=0 consecutive marks):
 *   q_t(w, m) = (1 - l) * p_t(w, m) + l * r_t(w) * pm(m)
 * Summed over ALL (w in Sigma_{\M}^*, m in M) including w = EMPTY_ID:
 *   (1 - l) * 1 + l * 1 * 1 = 1.0 exactly (Kraft equality!).
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define PRIOR_S 1.0
#define MAX_L 0.9995
#define EMPTY_ID 0
#define MAX_MATCHES 16

double hybrid_lookup_run(
    long n,
    const double *p,
    const double *hit_prob,
    const double *pm,
    const int *c1,
    const int *c2,
    int n1,
    int n2,
    long learn,
    long eval_start,
    double *out,
    double *tab
) {
    long tab_len = 2 * (1L + (long)n1 + (long)n2);
    double *h = tab ? tab : (double *)calloc((size_t)tab_len, sizeof(double));
    double *h1 = h + 2;
    double *h2 = h + 2 + 2 * (long)n1;
    double bits = 0.0;
    double prod = 1.0;

    for (long t = 0; t < n; t++) {
        double hp = hit_prob[t];
        if (hp < 0.0) {
            if (out) out[t] = p[t];
            continue;
        }
        double *a = h1 + 2 * (long)c1[t];
        double *b = h2 + 2 * (long)c2[t];
        double l0 = (h[0] + 0.1) / (h[1] + 1.0);
        double l1 = (a[0] + PRIOR_S * l0) / (a[1] + PRIOR_S);
        double l  = (b[0] + PRIOR_S * l1) / (b[1] + PRIOR_S);
        if (l > MAX_L) l = MAX_L;
        if (l < 0.0) l = 0.0;

        double g = l * hp * pm[t];
        double q = (1.0 - l) * p[t] + g;
        if (q < 1e-300) q = 1e-300;

        if (t < learn) {
            double r = g / q;
            h[0] += r; h[1] += 1.0;
            a[0] += r; a[1] += 1.0;
            b[0] += r; b[1] += 1.0;
        }
        if (out) out[t] = q;
        if (t >= eval_start) {
            double ratio = q / (p[t] > 1e-300 ? p[t] : 1e-300);
            prod *= ratio;
            if (prod > 1e100 || prod < 1e-100) {
                bits += log2(prod);
                prod = 1.0;
            }
        }
    }
    if (!tab) free(h);
    return bits + log2(prod);
}

void hybrid_lookup_many(
    long n,
    long m,
    const double *p,
    const double *hit_probs,
    const double *pm,
    const int *c1,
    const int *c2,
    int n1,
    int n2,
    long learn,
    long eval_start,
    double *gain,
    int threads
) {
    #pragma omp parallel for schedule(dynamic, 4) if(threads > 1) num_threads(threads)
    for (long k = 0; k < m; k++) {
        gain[k] = hybrid_lookup_run(
            n, p, hit_probs + k * n, pm, c1, c2, n1, n2,
            learn, eval_start, NULL, NULL
        );
    }
}

/* OpenMP-parallel batch evaluation of Multi-Match Self-Dual TOI (nu=1/2) Droplet
 * Lookup Observers!
 *
 * For each observer idx in [0, m_obs):
 *   q_arr       : pointer into q_mat (row q_row_id[idx], length n)
 *   v_mode[idx] : 0 = "at" (offset v_arg1[idx]),
 *                 1 = "next" (kind k = v_arg1[idx], rank r = v_arg2[idx]),
 *                 2 = "prev" (kind k = v_arg1[idx])
 *   tau_arr[idx]: TOI Droplet horizon scale tau > 0
 *   nextk_mat   : flattened (K, ne_n + 1) table of next-kind indices (or NULL if K == 0)
 *   lastk_mat   : flattened (K, ne_n)     table of last-kind indices (or NULL if K == 0)
 */
void eval_multi_toi_many(
    long n,
    long ne_n,
    int K,
    long m_obs,
    const long *q_mat,
    const int *q_row_id,
    const int *v_mode,
    const int *v_arg1,
    const int *v_arg2,
    const double *tau_arr,
    const long *ne_w,
    const long *ne_prev,
    const long *ne_lo,
    const long *kb,
    const long *kl,
    const long *nextk_mat,
    const long *lastk_mat,
    const long *last_ne_before,
    const long *w_target,
    double *out_mat,
    int threads
) {
    int has_kb = (kb != NULL && K > 0);
    long nextk_stride = ne_n + 1;

    #pragma omp parallel for schedule(dynamic, 4) if(threads > 1) num_threads(threads)
    for (long idx = 0; idx < m_obs; idx++) {
        const long *q_idx = q_mat + (long)q_row_id[idx] * n;
        int mode = v_mode[idx];
        int a1 = v_arg1[idx];
        int a2 = v_arg2[idx];
        double inv_2tau = 1.0 / (2.0 * tau_arr[idx]);
        const long *N_arr = (mode == 1 && nextk_mat) ? (nextk_mat + (long)a1 * nextk_stride) : NULL;
        const long *L_arr = (mode == 2 && lastk_mat) ? (lastk_mat + (long)a1 * ne_n) : NULL;
        double *out = out_mat + idx * n;

        long cand_w[MAX_MATCHES];
        double cand_e[MAX_MATCHES];

        for (long t = 0; t < n; t++) {
            out[t] = -1.0;
            long q = q_idx[t];
            if (q < 0) continue;
            long p = last_ne_before[t];
            if (p < 0) continue;
            long j = ne_prev[q];
            if (j < 0) continue;
            long lo = ne_lo[q];

            long ql1 = (q - 1 >= lo) ? ne_w[q - 1] : -2;
            long ql2 = (q - 2 >= lo) ? ne_w[q - 2] : -2;
            long qk1 = (has_kb && q - 1 >= lo) ? kb[q - 1] : -2;
            long qk2 = (has_kb && q - 2 >= lo) ? kb[q - 2] : -2;

            int nc = 0;
            double e_min = 1e9;
            int rank = 0;

            while (j >= lo && rank < MAX_MATCHES) {
                long x = -1;
                if (mode == 0) {
                    x = j + a1;
                    if (x < lo || x > p) x = -1;
                } else if (mode == 1) {
                    long i1 = N_arr[j + 1];
                    int tl = (kl[p] == a1) && (p > j);
                    if (a2 == 0) {
                        x = (i1 <= p - 1) ? i1 : (tl ? p : -1);
                    } else {
                        if (i1 <= p - 1) {
                            long idx2 = (i1 + 1 < ne_n) ? (i1 + 1) : ne_n;
                            long i2 = N_arr[idx2];
                            x = (i2 <= p - 1) ? i2 : (tl ? p : -1);
                        }
                    }
                } else {
                    if (j >= 1) {
                        x = L_arr[j - 1];
                        if (x < lo) x = -1;
                    }
                }

                if (x >= 0) {
                    long jl1 = (j - 1 >= lo) ? ne_w[j - 1] : -3;
                    long jl2 = (j - 2 >= lo) ? ne_w[j - 2] : -3;
                    double e1 = (jl1 == ql1) ? 0.0 : ((has_kb && j - 1 >= lo && kb[j - 1] == qk1 && qk1 >= 0) ? 0.45 : 1.0);
                    double e2 = (jl2 == ql2) ? 0.0 : ((has_kb && j - 2 >= lo && kb[j - 2] == qk2 && qk2 >= 0) ? 0.25 : 0.50);
                    double ej = e1 + e2 + 0.18 * log1p((double)rank);
                    cand_w[nc] = ne_w[x];
                    cand_e[nc] = ej;
                    if (ej < e_min) e_min = ej;
                    nc++;
                }
                j = ne_prev[j];
                rank++;
            }

            if (nc == 0) continue;
            long wt = w_target[t];
            double z_sum = 0.0;
            double hit_sum = 0.0;
            for (int c = 0; c < nc; c++) {
                double margin = 1.0 - (cand_e[c] - e_min) * inv_2tau;
                if (margin > 0.0) {
                    double u = margin * margin;
                    z_sum += u;
                    if (wt != EMPTY_ID && cand_w[c] == wt) hit_sum += u;
                }
            }
            if (z_sum > 0.0) {
                out[t] = hit_sum / z_sum;
            }
        }
    }
}
