"""Exact checks of the volume code and its kernels. Runs in a few seconds."""
import itertools, math
import numpy as np
from scipy import integrate
from observer_genesis.infovol import *
from observer_genesis.infovol import _lib
from observer_genesis.toi_geometry import simplex_volume_hellinger, simplex_kt_code_length_bits

def ok(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info); assert cond, name

r = np.random.default_rng(0)
# 1. volume formula: paper, repo formula, and direct integration of dV for n = 1, 2
for n in (1, 2, 3, 6):
    assert abs(log2_volume(n) - math.log2(simplex_volume_hellinger(2**n - 1))) < 1e-9
v1 = integrate.quad(lambda t: 1 / math.sqrt(t * (1 - t)), 0, 1)[0]
ok("V(1 bit) = pi by quadrature", abs(v1 - 2 ** log2_volume(1)) < 1e-6)
f = lambda c, b, a: math.sin(b) * math.sin(a) ** 2          # area element of the unit 3-sphere
v2 = 8 * integrate.tplquad(f, 0, math.pi / 2, 0, math.pi / 2, 0, math.pi / 2)[0]  # radius 2
ok("V(2 bits) by integrating the sphere", abs(v2 - 2 ** log2_volume(2)) < 1e-6, f"{v2:.6f}")
# 2. exact code = the integral over the simplex, by Monte Carlo over the volume-uniform law
c = np.array([3, 1, 0, 2.0]); g = r.dirichlet(np.full(4, .5), size=2_000_000)
mc = -math.log2(np.mean(np.prod(np.where(c > 0, g ** c, 1.0), axis=1)))
ok("closed form = Monte Carlo integral", abs(mc - exact_bits_from_counts(c, 4)) < .01, f"{mc:.4f} vs {exact_bits_from_counts(c,4):.4f}")
# 3. it is a probability: sums to one over all strings
s = sum(2 ** -exact_bits_from_counts(np.unique(chunk_values(np.array(x, dtype=np.uint8), 2), return_counts=True)[1], 4) for x in itertools.product((0, 1), repeat=10))
ok("sums to one over all 10-bit strings", abs(s - 1) < 1e-9)
# 4. CIC converges to the exact code; without R it does not lose anything at large N
b = r.integers(0, 2, 3 * 200000).astype(np.uint8); q = score_chunking(b, 3)
ok("CIC -> exact at large N", abs(q.cic - q.exact) < .01, f"{q.cic - q.exact:.5f}")
# 5. society kernel: exact sum over agents, against brute force over all prunings
def kt(bs):
    a, t = [0, 0], 0.0
    for y in bs: t -= math.log2((a[y] + .5) / (sum(a) + 1)); a[y] += 1
    return t
def brute(b, n, D):
    """product over in-chunk contexts of  P(ctx) = 1/2 own coin + 1/2 split by one more past chunk"""
    items, hist, cur = {}, [0] * D, 1
    for t, y in enumerate(b):
        items.setdefault(cur, []).append((tuple(hist), y)); cur = cur * 2 + y
        if (t + 1) % n == 0: hist = ([cur] + hist)[:D]; cur = 1
    def P(sel, k):
        own = 2 ** -kt([y for _, y in sel])
        if k == D: return own
        kids = {}
        for h, y in sel: kids.setdefault(h[k], []).append((h, y))
        return .5 * own + .5 * math.prod(P(s, k + 1) for s in kids.values())
    return -math.log2(math.prod(P(s, 0) for s in items.values()))
x = (r.random(60) < .7).astype(np.uint8)
for n, D in ((1, 3), (2, 2), (3, 1), (4, 2)):
    got = society_code(x, n, 0, D, silent=False)[0].sum(); want = brute(x, n, D)
    ok(f"society sum = brute force, n={n} D={D}", abs(got - want) < 2e-4, f"{got:.5f} {want:.5f}")
# 6. both society modes are valid codes: predictions for bit 0 and 1 sum to one
for sil in (False, True):
    h = r.integers(0, 2, 300).astype(np.uint8); e = 0
    for t in range(1, 60):
        p = [2 ** -society_code(np.r_[h[:t], y].astype(np.uint8), 3, 1, 4, silent=sil)[0][-1] for y in (0, 1)]; e = max(e, abs(sum(p) - 1))
    ok(f"next-bit probabilities sum to one (silent={sil})", e < 1e-9)
# 7. frozen test predictions ignore the test answers
h = r.integers(0, 2, 4000).astype(np.uint8); g2 = h.copy(); g2[3500:] ^= 1
a1 = society_code(h, 4, 0, 3, learn_until=2000)[0]; a2 = society_code(g2, 4, 0, 3, learn_until=2000)[0]
ok("no look-ahead", np.array_equal(a1[:3500], a2[:3500]))
# 8. segment kernel agrees with the closed form
import ctypes as ct
n, bl = 3, 100; nb = 10; cost = np.full((nb, nb), np.inf); hb = h[:1000].copy()
_lib().segment_costs(hb.ctypes.data_as(ct.POINTER(ct.c_uint8)), 1000, n, bl, nb, cost.ctypes.data_as(ct.POINTER(ct.c_double)))
e = max(abs(cost[s, e] - score_chunking(hb[s * bl:(e + 1) * bl], n).exact) for s in range(nb) for e in range(s, nb))
ok("segment kernel = closed form", e < 1e-6)
print("all passed")
