"""Observers that choose their own question: attention found by description length, without gradients and without being told what to look for.

The text is a stream of raw bits. The width of a letter and the marks between words come from exact information volume (infovol.py, chunk_ladder.py).
A lookup observer is a triple
  question   which earlier word to ask about
  match      the last, or the last but one, earlier place where that word stood
  reading    which word near that place to propose
Two vocabularies for questions and readings:
  position   by counting words: the word a places back, the word b places from the match, or the most surprising words in a window
  kind       by kinds of words: the last (or last but one) word of kind k; the next (or previous) word of kind k from the match. Nothing is counted.
  kind1      kind, and also: the last (or last but one) word that comes right after a word of kind k (one step of position, measured from content)
  both       position and kind1
Kinds come from the training text alone (class Kinds). Surprise is the cost of a word for the slow model, in bits.
Every observer of the family is tried on the training text. The one that saves most bits joins if it saves more than the bits needed to name it, and so on.
Its trust is learned per pair of preceding words. In the language of transformers: question = query, match = key, reading = value.
Nothing here is told what a name or a place is."""
from __future__ import annotations
import ctypes as ct, math, multiprocessing as mp, os, subprocess, tempfile
from pathlib import Path
import numpy as np
from .chunk_ladder import discover_ladder, look_back_keys, pooled_code
from .infovol import choose_clock, chunk_values

LAGS, WINDOWS, OFFSETS, REACH, RANKS = range(1, 15), (4, 8, 16), [b for b in range(-14, 15) if b], (6, 12), 2
KINDS = (8, 16, 24)
WORKERS = int(os.environ.get("WORKERS", 6))
_LIB = None
def _lib():
    global _LIB
    if _LIB is None:
        so = Path(tempfile.mkdtemp()) / "lookup.so"; subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", str(so), str(Path(__file__).with_name("lookup_kernel.c")), "-lm"], check=True); _LIB = ct.CDLL(str(so)); _LIB.lookup_run.restype = ct.c_double
    return _LIB
_p = lambda a, t: a.ctypes.data_as(ct.POINTER(t)); D, U, I = ct.c_double, ct.c_uint8, ct.c_int


def edge_marks(v, marks):
    """The marks, plus the letters that stand only at the edge of the words they cut (full stop, comma, quotes, capitals)."""
    M = np.isin(v, list(marks)); near = np.r_[True, M[:-1]] | np.r_[M[1:], True]; n = np.bincount(v[~M]); e = np.bincount(v[~M & near], minlength=len(n)); return sorted(set(int(m) for m in marks) | {int(c) for c in np.flatnonzero((n >= 3) & (e >= .95 * n))})


class Text:
    """Words of a stream of letters: identity, cost for the slow model (with the mark that ends the word), and the item they belong to."""
    def __init__(self, v, cost, marks, ids, item=None, pm=None):
        M = np.isin(v, list(marks)); ends = np.flatnonzero(M); starts = np.r_[0, ends[:-1] + 1]; keep = ends > starts; self.start, self.end = starts[keep], ends[keep]; cum = np.r_[0, np.cumsum(cost)]; self.bits = cum[self.end + 1] - cum[self.start]; self.w = np.array([ids.setdefault(v[a:b].tobytes(), len(ids)) for a, b in zip(self.start, self.end)], np.int64)
        self.n = len(self.w); self.item = np.zeros(self.n, np.int64) if item is None else item[self.start]; m = v[self.end]; self.first = np.r_[True, self.item[1:] != self.item[:-1]]; first = np.maximum.accumulate(np.where(self.first, np.arange(self.n), 0)); self.lo = first
        if pm is None: k = {int(x): i for i, x in enumerate(sorted(marks))}; c = np.full(len(k), .5); self.pm = np.zeros(self.n); mi = [k[int(x)] for x in m]; [(self.pm.__setitem__(t, c[i] / c.sum()), c.__setitem__(i, c[i] + 1)) for t, i in enumerate(mi)]; self.marks = (k, c / c.sum())
        else: k, c = pm; self.pm = np.array([c[k[int(x)]] for x in m]); self.marks = pm
        prev, last = np.full(self.n, -1), {}
        for t in range(self.n):
            if self.first[t]: last = {} if item is not None else last
            prev[t] = last.get(self.w[t], -1); last[self.w[t]] = t
        self.prev = prev; self.prev2 = np.where(prev >= 0, prev[prev], -1); self.set_kinds(None, None)

    def set_kinds(self, kb, kl):
        """kb: kind of each word seen with both neighbours; kl: seen with the word before only (used for the newest word, whose follower is not known yet)."""
        self.kb, self.kl, self._last, self._next, self._lasts = kb, kl, {}, {}, {}
        if kb is not None: self.slot = np.where((np.arange(self.n) >= 1) & ~self.first, np.roll(kb, 1), -1)     # the kind of the word just before

    def ranked(self, centre, side, m, need=None):
        """Places of the RANKS most surprising words among the m words before or after `centre`, inside the item."""
        c = centre[:, None] + (np.arange(1, m + 1) if side > 0 else -np.arange(1, m + 1))[None]; ok = (centre[:, None] >= 0) & (c >= self.lo[:, None]) & (c < np.arange(self.n)[:, None]); c = np.where(ok, c, 0); s = np.where(ok if need is None else ok & need[c], self.bits[c], -1); o = np.argsort(-s, 1, kind="stable")[:, :RANKS]; r = np.take_along_axis(c, o, 1); return np.where(np.take_along_axis(s, o, 1) >= 0, r, -1)

    def lastk(self, k):
        """lastk(k)[i]: the last place at or before i whose word is of kind k (by kb), or -1."""
        if k not in self._last: self._last[k] = np.maximum.accumulate(np.where(self.kb == k, np.arange(self.n), -1))
        return self._last[k]

    def nextk(self, k):
        """nextk(k)[i]: the first place at or after i whose word is of kind k (by kb), or n; one extra entry at the end."""
        if k not in self._next: a = np.where(self.kb == k, np.arange(self.n), self.n); self._next[k] = np.r_[np.minimum.accumulate(a[::-1])[::-1], self.n]
        return self._next[k]

    def after_question(self, k, r):
        """At every place t: the last (r = 0) or last but one (r = 1) earlier word that comes right after a word of kind k, in the item."""
        if k not in self._lasts: self._lasts[k] = np.maximum.accumulate(np.where(self.slot == k, np.arange(self.n), -1))
        t = np.arange(self.n); L = self._lasts[k]; j = np.where(t >= 1, L[np.maximum(t - 1, 0)], -1)
        if r == 1: j = np.where(j >= 1, L[np.maximum(j - 1, 0)], -1)
        return np.where(j >= self.lo, j, -1)

    def kind_question(self, k, r):
        """At every place t: the last (r = 0) or last but one (r = 1) earlier word of kind k in the item. The word just before t is judged by kl only."""
        t = np.arange(self.n); L = self.lastk(k); lb = np.where(t >= 2, L[np.maximum(t - 2, 0)], -1); c1 = (t >= 1) & (self.kl[np.maximum(t - 1, 0)] == k)
        j = np.where(c1, t - 1, lb) if r == 0 else np.where(c1, lb, np.where(lb >= 1, L[np.maximum(lb - 1, 0)], -1))
        return np.where(j >= self.lo, j, -1)

    def kind_reading(self, m, k, side, r=0):
        """From the match m: the next (side > 0; r = 1: the second next) or previous word of kind k, strictly before t and inside the item."""
        t = np.arange(self.n); mm = np.maximum(m, 0)
        if side > 0:
            N = self.nextk(k); i1 = N[mm + 1]; tl = (t >= 1) & (self.kl[np.maximum(t - 1, 0)] == k) & (t - 1 > m)
            if r == 0: x = np.where(i1 <= t - 2, i1, np.where(tl, t - 1, -1))
            else: i2 = N[np.minimum(i1 + 1, self.n)]; x = np.where(i1 <= t - 2, np.where(i2 <= t - 2, i2, np.where(tl, t - 1, -1)), -1)
        else: x = np.where(mm >= 1, self.lastk(k)[np.maximum(mm - 1, 0)], -1); x = np.where(x >= self.lo, x, -1)
        return np.where(m >= 0, x, -1)


class Kinds:
    """Kinds of words, from the training text alone. A word seen at least twice is a point on the sphere: the square roots of the chances of the word
    after it and of the word before it (each half has squared length 1/2). Close points (large Hellinger affinity) form a kind: spherical k-means,
    each word weighted by how often it occurs, best of 4 starts. A new word, or one seen once, gets the kind its two neighbours point to (naive Bayes
    learned on the training text); the newest word of all, whose follower is not known yet, is judged by the word before it."""
    def __init__(self, T, K, starts=4):
        V = self.V = int(T.w.max()) + 1; w = T.w; self.K = K; left = np.where(T.first, V, np.roll(w, 1)); right = np.where(np.r_[T.first[1:], True], V, np.roll(w, -1))
        cnt = np.bincount(w, minlength=V); kn = np.flatnonzero(cnt >= 2); row = np.full(V, -1); row[kn] = np.arange(len(kn)); m = row[w] >= 0
        X = np.zeros((len(kn), 2 * (V + 1)), np.float32); np.add.at(X, (row[w[m]], right[m]), 1); np.add.at(X, (row[w[m]], V + 1 + left[m]), 1)
        X[:, :V + 1] /= X[:, :V + 1].sum(1, keepdims=True); X[:, V + 1:] /= X[:, V + 1:].sum(1, keepdims=True); X = np.sqrt(X / 2); wt = cnt[kn].astype(float); best = None
        for s in range(starts):
            g = np.random.default_rng(s); C = X[[g.choice(len(kn), p=wt / wt.sum())]]
            while len(C) < K: d = np.maximum(0, 1 - (X @ C.T).max(1)) * wt; C = np.vstack([C, X[g.choice(len(kn), p=d / d.sum())]])
            a = None
            for _ in range(60):
                b = (X @ C.T).argmax(1)
                if a is not None and (a == b).all(): break
                a = b; z = (X @ C.T).max(1) > 1e-6; Cn = np.zeros_like(C); np.add.at(Cn, a[z], X[z] * wt[z, None].astype(np.float32)); nr = np.linalg.norm(Cn, axis=1); Cn[nr > 0] /= nr[nr > 0, None]; C = np.where(nr[:, None] > 0, Cn, C)
            obj = float((wt * (X @ C.T).max(1)).sum())
            if best is None or obj > best[0]: best = (obj, np.where((X @ C.T).max(1) > 1e-6, a, -1))
        self.kind = np.full(V, -1); self.kind[kn] = best[1]; self.affinity = best[0] / wt.sum()     # a word that shares no neighbour with any kind stays without one, like a new word
        kk = self.kind[w]; ok = kk >= 0; L = np.zeros((V + 2, K)); R = np.zeros((V + 2, K)); np.add.at(L, (left[ok], kk[ok]), 1); np.add.at(R, (right[ok], kk[ok]), 1); pk = np.bincount(kk[ok], minlength=K) + 1.
        self.logp = np.log(pk / pk.sum()); self.logL = np.log((L + .1) / (L.sum(0) + .1 * (V + 2))); self.logR = np.log((R + .1) / (R.sum(0) + .1 * (V + 2)))
        o = np.argsort(-cnt, kind="stable"); self.members = [[int(x) for x in o if self.kind[x] == k][:4] for k in range(K)]

    def label(self, T):
        V = self.V; ww = np.where(T.w < V, T.w, V + 1); left = np.where(T.first, V, np.roll(ww, 1)); right = np.where(np.r_[T.first[1:], True], V, np.roll(ww, -1)); own = np.where(T.w < V, self.kind[np.minimum(T.w, V - 1)], -1)
        sl = self.logp + self.logL[left]; sb = sl + self.logR[right]; return np.where(own >= 0, own, sb.argmax(1)), np.where(own >= 0, own, sl.argmax(1))


def family(arm="position", K=0):
    qp = [("back", a, 0) for a in LAGS] + [("surprise", m, r) for m in WINDOWS for r in range(RANKS)]; vp = [("at", b, 0) for b in OFFSETS] + [("after", m, r) for m in REACH for r in range(RANKS)] + [("before", m, r) for m in REACH for r in range(RANKS)]
    qk = [("kind", k, r) for k in range(K) for r in range(RANKS)]; qa = [("afterkind", k, r) for k in range(K) for r in range(RANKS)]; vk = [("next", k, r) for k in range(K) for r in range(RANKS)] + [("prev", k, 0) for k in range(K)]
    q, v = {"position": (qp, vp), "kind": (qk, vk), "kind1": (qk + qa, vk), "both": (qp + qk + qa, vp + vk)}[arm]
    return [(a, h, b) for a in q for h in (1, 2) for b in v]


def _rows(T, observers, places=False):
    """For every observer, the word it proposes at every place, or -1 (places=True: the places of the word asked about, of its match, and of the word read).
    The family is ordered by question, so caches are dropped when the question changes."""
    t = np.arange(T.n); cache, at = {}, None
    for q, h, v in observers:
        if q != at: cache, at = {}, q
        if "q" not in cache: cache["q"] = np.where(t - q[1] >= T.lo, t - q[1], -1) if q[0] == "back" else T.ranked(t, -1, q[1], T.prev >= 0)[:, q[2]] if q[0] == "surprise" else T.kind_question(q[1], q[2]) if q[0] == "kind" else T.after_question(q[1], q[2])
        if h not in cache: j = cache["q"]; cache[h] = np.where(j >= 0, (T.prev if h == 1 else T.prev2)[np.maximum(j, 0)], -1)
        j = cache[h]
        if v[0] == "at": x = np.where((j >= 0) & (j + v[1] >= T.lo) & (j + v[1] < t), j + v[1], -1)
        elif v[0] in ("after", "before"):
            if (h, v[:2]) not in cache: cache[h, v[:2]] = T.ranked(j, 1 if v[0] == "after" else -1, v[1])
            x = cache[h, v[:2]][:, v[2]]
        else: x = T.kind_reading(j, v[1], 1 if v[0] == "next" else -1, v[2])
        yield (cache["q"], j, x) if places else np.where(x >= 0, T.w[np.maximum(x, 0)], -1)


def trace(T, f):
    """Where one observer looks at every place: the place of the word it asks about, of that word's matching appearance, and of the word it reads (or -1)."""
    return next(_rows(T, [f], places=True))


def proposals(T, observers):
    return np.array(list(_rows(T, observers)), np.int64).reshape(len(observers), T.n)


def votes(T, F):
    """One byte per observer and place: bit 0, it proposes a word; bit 1, the proposal is the word that came."""
    code = np.zeros((len(F), T.n), np.uint8)
    for i, x in enumerate(_rows(T, F)): code[i] = (x >= 0) + 2 * (x == T.w)
    return code


def _contexts(T, seen):
    a = np.where(T.first, -1, np.roll(T.w, 1)); b = np.where(T.first | np.roll(T.first, 1), -1, np.roll(T.w, 2)); c1 = np.array([seen[0].setdefault(int(x), len(seen[0])) for x in a], np.int32); c2 = np.array([seen[1].setdefault((int(x), int(y)), len(seen[1])) for x, y in zip(b, a)], np.int32); return c1, c2


class LookupObservers:
    def __init__(self, bits, max_observers=16, log=None, allowed=None, arm="position"):
        self.n, self.phase, _ = choose_clock(bits, sizes=range(1, 13)); self.v = chunk_values(bits, self.n, self.phase); self.levels = [l.marks for l in discover_ladder(self.v, max_levels=2)]; self.ids, self.chosen, self.tables, self.gains = {}, [], [], []
        self.structured = bool(self.levels); self.marks = []; self.tried = {}; self.kinds = None; self.arm = arm; self.kinds_tried = {}
        if not self.structured: return
        c = self.slow(np.zeros(0, self.v.dtype)); F = [f for f in family() if allowed is None or allowed(f)]; price = math.log2(len(F)) + 1; per_mark = math.log2(len(np.unique(self.v))) + 1; ways = {tuple(sorted(int(m) for m in l)) for l in self.levels}; ways |= {tuple(edge_marks(self.v, w)) for w in ways}
        # Which cut into words? Start from every level of the ladder, with and without its edge letters, then drop or add one mark at a time.
        # A cut is worth the bits that its first few position observers save on the training text, less the price of the change. All arms use this cut.
        _lib()
        def worth(W):
            with mp.get_context("fork").Pool(min(WORKERS, len(W))) as P: return dict(zip(W, P.map(self._worth, [(c, w, F, price) for w in W], chunksize=1)))
        self.tried = worth(sorted(ways)); at = max(self.tried, key=self.tried.get); top = self.tried[at]; steps = [("drop", m) for m in at] + [("add", m) for m in edge_marks(self.v, at) if m not in at]
        for _ in range(4):
            W = {tuple(sorted(set(at) - {m} if d == "drop" else set(at) | {m})): (d, m) for d, m in steps}; W = {w: x for w, x in W.items() if w and w != at}
            if not W: break
            g = worth(sorted(W)); new = max(g, key=g.get)
            if g[new] - per_mark <= top: break
            steps = [W[w] for w in W if g[w] - per_mark > top and w != new]; at, top = new, g[new] - per_mark; self.tried[at] = top
        S = self._setup(c, at)
        if arm != "position":
            # How many kinds? A whole society is grown for each choice, one after the other (to spare memory); the one that saves most bits wins.
            # Naming the choice costs log2(len(KINDS)) bits, once.
            res, kd = {}, {}
            for K in KINDS: kd[K] = Kinds(S["train"], K); S["train"].set_kinds(*kd[K].label(S["train"])); F = family(arm, K); res[K] = self._grow(S, F, math.log2(len(F)) + 1, max_observers)
            self.kinds_tried = {K: (sum(r["gains"]) - math.log2(len(KINDS)), kd[K]) for K, r in res.items()}; K = max(self.kinds_tried, key=lambda k: self.kinds_tried[k][0])
            self.kinds = kd[K]; S["train"].set_kinds(*self.kinds.label(S["train"])); best = res[K]; F = family(arm, K)
        else: F = [f for f in family() if allowed is None or allowed(f)]; best = self._grow(S, F, price, max_observers)
        self.__dict__.update(S); self.__dict__.update(best); self.family_size = len(F); self.max_observers = max_observers
        if log:
            for f, g, h in zip(self.chosen, self.gains, self.right): log(f"asks {self.describe(f)}: saves {g:.0f} bits, right {100 * h:.0f}% of the time")

    def _setup(self, c, marks):
        ids = {}; T = Text(self.v, c, marks, ids); seen = ({}, {}); return dict(ids=ids, train=T, seen=seen, c12=_contexts(T, seen), marks=marks)

    def _worth(self, a):
        """Bits saved by the first four observers; after the first pick only the 150 best single observers stay in the race (a screen, used only to compare cuts)."""
        c, marks, F, price = a; return sum(self._grow(self._setup(c, marks), F, price, 4, screen=150)["gains"])

    def _grow(self, S, F, price, most, screen=None, threads=None):
        T = S["train"]; c1, c2 = S["c12"]; n1, n2 = len(S["seen"][0]), len(S["seen"][1]); p = 2. ** -T.bits; code = votes(T, F); chosen, tables, gains, right = [], [], [], []
        while len(chosen) < most:
            g = np.zeros(len(F)); _lib().lookup_many(ct.c_long(T.n), ct.c_long(len(F)), _p(p, D), _p(code, U), _p(T.pm, D), _p(c1, I), _p(c2, I), n1, n2, _p(g, D), threads or (1 if mp.current_process().daemon else WORKERS)); k = int(g.argmax())
            if g[k] <= price: break
            if screen and len(F) > screen: o = np.argsort(-g, kind="stable")[:screen]; F, code, g, k = [F[i] for i in o], code[o].copy(), g[o], 0
            tab = np.zeros(2 * (1 + n1 + n2)); q = np.zeros(T.n); _lib().lookup_run(ct.c_long(T.n), _p(p, D), _p(code[k], U), _p(T.pm, D), _p(c1, I), _p(c2, I), n1, n2, ct.c_long(T.n), _p(q, D), _p(tab, D)); p = q; chosen.append(F[k]); tables.append(tab); gains.append(float(g[k]) - price); right.append((code[k] >> 1).sum() / max(1, (code[k] & 1).sum()))
        return dict(chosen=chosen, tables=tables, gains=gains, right=right, price=price, p_train=p)

    def slow(self, more):
        """Cost of every letter for the slow model (contexts of letters, words and phrases), which learns on the training text only."""
        x = np.concatenate([self.v, more]); c, _, _ = pooled_code(x, self.n, look_back_keys(x, self.levels, depth=6), learn_chunks=len(self.v)); return c.reshape(-1, self.n).sum(1)[len(self.v) if len(more) else 0:]

    def score(self, items, use=None):
        """Bits of every word of every item, for the slow model and with the lookup observers. Nothing is learned here; an observer sees only its item."""
        x = np.concatenate(items); it = np.repeat(np.arange(len(items)), [len(i) for i in items]); T = Text(x, self.slow(x), self.marks, self.ids, it, self.train.marks); s = (dict(self.seen[0]), dict(self.seen[1])); c1, c2 = _contexts(T, s); n1, n2 = len(s[0]), len(s[1]); p = 2. ** -T.bits; m1, m2 = len(self.seen[0]), len(self.seen[1])
        if self.kinds is not None: T.set_kinds(*self.kinds.label(T))
        for k, f in enumerate(self.chosen if use is None else self.chosen[:use]):
            V = proposals(T, [f])[0]; tab = np.zeros(2 * (1 + n1 + n2)); a = self.tables[k]; tab[:2 + 2 * m1] = a[:2 + 2 * m1]; tab[2 + 2 * n1:2 + 2 * n1 + 2 * m2] = a[2 + 2 * m1:]; code, q = ((V >= 0) + 2 * (V == T.w)).astype(np.uint8), np.zeros(T.n); _lib().lookup_run(ct.c_long(T.n), _p(p, D), _p(code, U), _p(T.pm, D), _p(c1, I), _p(c2, I), n1, n2, ct.c_long(0), _p(q, D), _p(tab, D)); p = q
        return T, T.bits, -np.log2(p)

    def word(self, i):
        b = next(k for k, v in self.ids.items() if v == i); return "".join(chr(c) if 32 <= c < 127 else "·" for c in np.frombuffer(b, self.v.dtype))

    def kind_name(self, k):
        return "{" + ", ".join(self.word(i) for i in self.kinds.members[k]) + "}"

    def describe(self, f):
        q, h, v = f; R = lambda r: "" if r == 0 else "second "
        a = f"about the word {q[1]} back" if q[0] == "back" else f"about the {R(q[2])}most surprising of the last {q[1]} words" if q[0] == "surprise" else f"about the {'last' if q[2] == 0 else 'last but one'} word like {self.kind_name(q[1])}" if q[0] == "kind" else f"about the {'last' if q[2] == 0 else 'last but one'} word right after a word like {self.kind_name(q[1])}"
        b = f"{abs(v[1])} words {'after' if v[1] > 0 else 'before'} it" if v[0] == "at" else f"the {R(v[2])}most surprising of the {v[1]} words {v[0]} it" if v[0] in ("after", "before") else f"the {R(v[2])}{v[0]} word like {self.kind_name(v[1])}"
        return f"{a}, finds its {'last' if h == 1 else 'last but one'} appearance, reads {b}"
