/* A lookup observer proposes one word. Its trust depends on the two words before, learned as it goes (running share of the credit), with back-off.
   p[t]: chance the present mixture gives the word that came; code[t]: bit 0 = the observer proposes a word, bit 1 = it is the word that came; pm[t]: chance of the mark after a word. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define S 1.0
double lookup_run(long n, const double *p, const unsigned char *code, const double *pm, const int *c1, const int *c2, int n1, int n2,
                  long learn, double *out, double *tab) {
  double *h = tab ? tab : calloc(2 * (long)(1 + n1 + n2), sizeof(double)), *h1 = h + 2, *h2 = h + 2 + 2 * (long)n1, bits = 0, prod = 1;
  for (long t = 0; t < n; t++) {
    if (!(code[t] & 1)) { if (out) out[t] = p[t]; continue; }
    double q; {
      double *a = h1 + 2 * (long)c1[t], *b = h2 + 2 * (long)c2[t], l0 = (h[0] + .1) / (h[1] + 1), l1 = (a[0] + S * l0) / (a[1] + S), l = (b[0] + S * l1) / (b[1] + S);
      if (l > .9995) l = .9995;
      double g = (code[t] >> 1) ? l * pm[t] : 0; q = (1 - l) * p[t] + g;
      if (t < learn) { double r = g / q; h[0] += r; h[1] += 1; a[0] += r; a[1] += 1; b[0] += r; b[1] += 1; }
    }
    if (out) out[t] = q;
    prod *= q / p[t]; if (prod > 1e100 || prod < 1e-100) { bits += log2(prod); prod = 1; }
  }
  if (!tab) free(h);
  return bits + log2(prod);                     /* bits saved */
}
void lookup_many(long n, long m, const double *p, const unsigned char *code, const double *pm, const int *c1, const int *c2, int n1, int n2, double *gain, int threads) {
  #pragma omp parallel for schedule(dynamic, 4) if (threads > 1) num_threads(threads)
  for (long k = 0; k < m; k++) gain[k] = lookup_run(n, p, code + k * n, pm, c1, c2, n1, n2, n, 0, 0);
}
