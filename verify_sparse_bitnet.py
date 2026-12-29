"""Exact checks for sparse bitnets and their volumes. Run: python3 verify_sparse_bitnet.py"""
import itertools, math
import numpy as np
from observer_genesis.sparse_bitnet import SparseNet, grow_net, log2_volume_lower_bound

ok = True
def check(name, good, note=""):
    global ok; ok &= bool(good); print("PASS" if good else "FAIL", name, note)

def volume_mc(pa, S=400000, seed=0):
    """Volume = pi^d E[ prod_j sqrt P(parents of j are in state j) ], coins drawn uniformly on their quarter circles."""
    r = np.random.default_rng(seed); n = len(pa); X = np.array(list(itertools.product((0, 1), repeat=n)))
    P = np.ones((S, len(X))); idx = [sum((X[:, q] << k for k, q in enumerate(p)), np.zeros(len(X), int)) for p in pa]
    for i, p in enumerate(pa):
        t = np.sin(r.random((S, 2 ** len(p))) * math.pi / 2) ** 2; P *= np.where(X[:, i] == 1, t[:, idx[i]], 1 - t[:, idx[i]])
    w = np.ones(S)
    for i, p in enumerate(pa):
        for c in range(2 ** len(p)) if p else (): w *= np.sqrt(P[:, idx[i] == c].sum(1))
    d = sum(2 ** len(p) for p in pa); return math.pi ** d * w.mean(), math.pi ** d * w.std() / math.sqrt(S)

for name, pa in {"star, 3 leaves": [(), (0,), (0,), (0,)], "2 parents 1 child": [(), (), (0, 1)], "2 parents 2 children": [(), (), (0, 1), (0, 1)], "complete 3": [(), (0,), (0, 1)]}.items():
    v, e = volume_mc(pa); L = 2 ** log2_volume_lower_bound(pa); check(f"closed-form volume, {name}", abs(v - L) < 4 * e, f"formula {L:.4f} simulation {v:.4f} +- {e:.4f}")
for name, pa in {"line of 4": [(), (0,), (1,), (2,)], "diamond": [(), (0,), (0,), (1, 2)]}.items():
    v, e = volume_mc(pa); L = 2 ** log2_volume_lower_bound(pa); check(f"lower bound, {name}", L < v + 3 * e, f"bound {L:.2f} simulation {v:.2f} +- {e:.2f}")

# the kernel's sum over prunings against brute force
def brute(b, lags):
    """sum over every pruned tree of ordered parents of 2^-(description) * exact coin evidence"""
    def kt(z, o): return math.exp(math.lgamma(z + .5) + math.lgamma(o + .5) - math.lgamma(z + o + 1) - math.log(math.pi))
    def P(rows, k):
        o = sum(b[t] for t in rows); own = kt(len(rows) - o, o)
        if k == len(lags): return own
        s = {}
        for t in rows: s.setdefault(b[t - lags[k]] if t >= lags[k] else 2, []).append(t)
        return .5 * own + .5 * math.prod(P(q, k + 1) for q in s.values())
    return -math.log2(P(range(len(b)), 0))
r = np.random.default_rng(3)
for lags in ([1], [3, 1], [2, 5, 1]):
    b = r.integers(0, 2, 60).astype(np.uint8); b[10:] |= b[8:-2] & b[5:-5]
    a = SparseNet(1, 0, [lags]).code(b, silent=False).sum(); z = brute(b.tolist(), lags); check(f"sum over all agents, parents {lags}", abs(a - z) < 1e-3, f"{a:.5f} vs {z:.5f}")
for silent in (True, False):
    net = SparseNet(2, 1, [[1, 3], [2, 1, 4]]); b = r.integers(0, 2, 200).astype(np.uint8); worst = 0
    for t in range(1, 200, 7):
        c = b.copy(); c[t] ^= 1; x, y = net.code(b, silent=silent), net.code(c, silent=silent); worst = max(worst, abs(2 ** -x[t] + 2 ** -y[t] - 1), abs(x[:t] - y[:t]).max())
    check(f"next-bit probabilities sum to one, no look-ahead (silent={silent})", worst < 1e-9, f"{worst:.1e}")
b = np.zeros(40000, np.uint8); b[:40] = r.integers(0, 2, 40); u = r.random(40000)
for t in range(40, 40000): b[t] = (b[t - 7] ^ b[t - 12]) if t % 4 == 1 else (b[t - 5] if t % 4 == 2 else 0) if t % 4 else 0; b[t] ^= u[t] < .1
net = grow_net(b, 4); check("finds parents, xor pair included", net.lags[1][:2] in ([7, 12], [12, 7]) and net.lags[2] == [5] and net.lags[0] == net.lags[3] == [], str(net.lags))
sh = grow_net(b[3:], 4); same = [net.lags[(i + 3) % 4] for i in range(4)] == sh.lags
check("starting point does not matter", same and abs(net.code(b)[100:].sum() - sh.code(b[3:])[97:].sum()) < 5, f"{net.code(b)[100:].sum():.1f} vs {sh.code(b[3:])[97:].sum():.1f}")
print("all passed" if ok else "SOME FAILED")
