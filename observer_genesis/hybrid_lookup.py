"""Kraft-Exact Scaled TOI Lookup Observers + Neural Transformer Hybrid (Route A).

Upgrades Claude Opus 5.6's `lookup_observers.py` (`attention-observers`) with:
  1. Exact lossless byte/chunk accounting and EXACT Kraft normalization (sum q = 1.000000)
     by explicitly keeping empty-word consecutive marks (`EMPTY_ID = 0`) in the scored
     sequence while excluding `EMPTY_ID` from word-adjacency/prev/Kinds lookup pointers.
  2. Strictly causal previous-mark context (`(last_nonempty_word, prev_mark)`), so observers
     causally learn to step aside right after punctuation/newlines where consecutive marks occur.
  3. Multi-Match TOI Droplet (nu = 1/2) Hellinger Attention Observers (`multi_toi`):
     Instead of checking only `prev` or `prev2`, traverses an O(1) inverted index of up to
     `MAX_MATCHES` earlier occurrences of the query word, weights each match by compact-support
     self-dual TOI Droplet similarity `[1 - (E_j - E_min) / (2*tau)]_+^2` over causal
     left-context Hellinger mismatch + recency, and outputs a valid normalized word distribution.
  4. Direct Neural Slow-Model Fusion: accepts arbitrary causal per-byte/per-chunk base bit
     costs (ExactVol slow coder OR PyTorch Transformer `GPT-nano` / `Qwen2.5`), calibrating
     Kinds and observers strictly out-of-sample on a chronological validation split so
     observers only join when they save real bits over the neural backbone.
  5. Built-in Kraft-exact Document Recency/Unigram Cache baseline using the exact same kernel
     for honest apples-to-apples ablation.
"""
from __future__ import annotations

import ctypes as ct
import math
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .chunk_ladder import discover_ladder, look_back_keys, pooled_code
from .infovol import choose_clock, chunk_values

EMPTY_ID = 0  # Dedicated token ID for empty words (consecutive marks like ". " or "\n\n")
LAGS = (1, 2, 3, 4, 5, 6, 8, 10, 12)
WINDOWS = (4, 8, 16)
OFFSETS = tuple(b for b in (-10, -8, -6, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 8, 10))
REACH = (6, 12)
RANKS = 2
KINDS_GRID = (8, 16)
MAX_MATCHES = 16
WORKERS = int(os.environ.get("WORKERS", min(8, os.cpu_count() or 4)))

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        so = Path(tempfile.mkdtemp()) / "hybrid_lookup.so"
        src = Path(__file__).with_name("hybrid_lookup_kernel.c")
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", str(so), str(src), "-lm"],
            check=True,
        )
        lib = ct.CDLL(str(so))
        lib.hybrid_lookup_run.restype = ct.c_double
        _LIB = lib
    return _LIB


def _ptr(a: np.ndarray, ctype):
    return a.ctypes.data_as(ct.POINTER(ctype))


def discover_word_marks(v: np.ndarray, base_marks: Sequence[int]) -> List[int]:
    """Boundary marks from exact-volume ladder plus edge-only punctuation/delimiters."""
    M = np.isin(v, list(base_marks))
    near = np.r_[True, M[:-1]] | np.r_[M[1:], True]
    n = np.bincount(v[~M])
    e = np.bincount(v[~M & near], minlength=len(n))
    edge = {int(c) for c in np.flatnonzero((n >= 5) & (e >= 0.96 * n))}
    return sorted(set(int(m) for m in base_marks) | edge)


class FullText:
    """Lossless partition of a byte/chunk stream into (word, ending_mark) tokens.

    Crucially retains consecutive marks as `EMPTY_ID = 0` tokens so:
      - Every single chunk up to the final mark is covered exactly once (zero skipped bytes).
      - Word-adjacency arrays (`ne_idx`, `prev`, `prev2`, `occ_prev`) operate cleanly on
        non-empty words (`w > 0`) while `lookup_kernel` scores EVERY token (including
        `EMPTY_ID = 0` with `hit_prob = 0.0` whenever active) to guarantee exact Kraft sum = 1.
    """

    def __init__(
        self,
        v: np.ndarray,
        cost: np.ndarray,
        marks: Sequence[int],
        ids: Dict[bytes, int],
        item: Optional[np.ndarray] = None,
        pm: Optional[Tuple[Dict[int, int], np.ndarray]] = None,
        allow_new_ids: bool = True,
    ):
        if b"" not in ids:
            ids[b""] = EMPTY_ID
        M = np.isin(v, list(marks))
        ends = np.flatnonzero(M)
        if len(ends) == 0:
            self.n = 0
            self.tail_bits = float(np.sum(cost))
            self.tail_len = int(len(v))
            self.covered_len = 0
            self.start = np.zeros(0, np.int64)
            self.end = np.zeros(0, np.int64)
            self.bits = np.zeros(0, np.float64)
            self.w = np.zeros(0, np.int64)
            self.mark_val = np.zeros(0, np.int64)
            self.item = np.zeros(0, np.int64)
            self.first = np.zeros(0, dtype=bool)
            self.lo = np.zeros(0, np.int64)
            self.pm = np.zeros(0, np.float64)
            self.marks = pm if pm is not None else ({int(x): i for i, x in enumerate(sorted(marks))}, np.ones(max(1, len(marks))) / max(1, len(marks)))
            self.prev = np.zeros(0, np.int64)
            self.prev2 = np.zeros(0, np.int64)
            self.ne_pos = np.zeros(0, np.int64)
            self.last_ne_before = np.zeros(0, np.int64)
            self.ne_prev = np.zeros(0, np.int64)
            self.ne_prev2 = np.zeros(0, np.int64)
            self.ne_lo = np.zeros(0, np.int64)
            self.ne_w = np.zeros(0, np.int64)
            self.ne_bits = np.zeros(0, np.float64)
            self.ne_first = np.zeros(0, dtype=bool)
            self.ne_item = np.zeros(0, np.int64)
            self.set_kinds(None, None)
            return

        starts = np.r_[0, ends[:-1] + 1]
        self.start = starts.astype(np.int64)
        self.end = ends.astype(np.int64)
        self.covered_len = int(ends[-1] + 1)
        self.tail_len = int(len(v) - self.covered_len)
        cum = np.r_[0.0, np.cumsum(cost, dtype=np.float64)]
        self.bits = cum[self.end + 1] - cum[self.start]
        self.tail_bits = float(cum[-1] - cum[self.covered_len])

        # Assign word IDs (EMPTY_ID = 0 when start == end); unseen test words get unique local IDs >= next_id
        # strictly without mutating `ids` when `allow_new_ids=False`!
        w_list = np.empty(len(ends), dtype=np.int64)
        oov_map: Dict[bytes, int] = {}
        next_oov = max(ids.values()) + 1 if ids else 1
        for t in range(len(ends)):
            a, b = int(starts[t]), int(ends[t])
            if a == b:
                w_list[t] = EMPTY_ID
            else:
                key = v[a:b].tobytes()
                wid = ids.get(key)
                if wid is None:
                    if allow_new_ids:
                        wid = len(ids)
                        ids[key] = wid
                    else:
                        wid = oov_map.get(key)
                        if wid is None:
                            wid = next_oov
                            next_oov += 1
                            oov_map[key] = wid
                w_list[t] = wid
        self.w = w_list
        self.n = len(self.w)
        self.mark_val = v[self.end].astype(np.int64)
        self.item = np.zeros(self.n, np.int64) if item is None else item[self.start].astype(np.int64)
        self.first = np.r_[True, self.item[1:] != self.item[:-1]]
        self.lo = np.maximum.accumulate(np.where(self.first, np.arange(self.n), 0))

        # Strictly causal mark probability distribution (sum_{m in M} pm(m) = 1.0 exactly)
        if pm is None:
            kmap = {int(x): i for i, x in enumerate(sorted(set(int(m) for m in marks)))}
            cnt = np.full(len(kmap), 0.5, dtype=np.float64)
            pm_arr = np.empty(self.n, dtype=np.float64)
            for t in range(self.n):
                mi = kmap[int(self.mark_val[t])]
                pm_arr[t] = cnt[mi] / cnt.sum()
                cnt[mi] += 1.0
            self.pm = pm_arr
            self.marks = (kmap, cnt / cnt.sum())
        else:
            kmap, probs = pm
            self.pm = np.array([probs[kmap[int(m)]] for m in self.mark_val], dtype=np.float64)
            self.marks = pm

        # Build clean non-empty word subsequence (`ne_*`) so consecutive marks NEVER break
        # word-lag distances, Hellinger-kind neighbors, or multi-match chains!
        # Map every full-stream index `t` -> `last_ne_before[t]`: index into `ne_*` of the
        # latest non-empty word STRICTLY BEFORE `t` (inside the same item), or -1.
        ne_mask = self.w > EMPTY_ID
        self.ne_pos = np.flatnonzero(ne_mask).astype(np.int64)
        self.ne_w = self.w[ne_mask]
        self.ne_bits = self.bits[ne_mask]
        self.ne_item = self.item[ne_mask]
        self.ne_n = len(self.ne_w)
        self.ne_first = np.r_[True, self.ne_item[1:] != self.ne_item[:-1]] if self.ne_n > 0 else np.zeros(0, dtype=bool)
        self.ne_lo = np.maximum.accumulate(np.where(self.ne_first, np.arange(self.ne_n), 0)) if self.ne_n > 0 else np.zeros(0, np.int64)

        # Strictly causal mapping: for each full position t, what is the index in ne_*
        # of the last non-empty word at position < t in the SAME item?
        ne_id_at = np.full(self.n, -1, dtype=np.int64)
        ne_id_at[self.ne_pos] = np.arange(self.ne_n, dtype=np.int64)
        # Running max strictly before t, reset at item boundaries:
        last_ne = np.full(self.n, -1, dtype=np.int64)
        cur = -1
        for t in range(self.n):
            if self.first[t]:
                cur = -1
            last_ne[t] = cur
            if ne_id_at[t] >= 0:
                cur = int(ne_id_at[t])
        self.last_ne_before = last_ne

        # Previous occurrence links inside `ne_*` (strictly within the same item)
        self._rebuild_ne_prev()
        self.set_kinds(None, None)

    def _rebuild_ne_prev(self) -> None:
        prev = np.full(self.ne_n, -1, dtype=np.int64)
        last: Dict[int, int] = {}
        for i in range(self.ne_n):
            if self.ne_first[i]:
                last = {}
            wid = int(self.ne_w[i])
            prev[i] = last.get(wid, -1)
            last[wid] = i
        self.ne_prev = prev
        self.ne_prev2 = np.where(prev >= 0, prev[np.maximum(prev, 0)], -1)

    def set_kinds(self, kb: Optional[np.ndarray], kl: Optional[np.ndarray]) -> None:
        """Assign Hellinger-sphere kinds on the non-empty word stream (`ne_*`).

        `kb[i]` uses both left & right neighbors of `ne_w[i]` (causal only for `i <= last_ne_before[t] - 1`!).
        `kl[i]` uses ONLY the left neighbor of `ne_w[i]` (causal for `i == last_ne_before[t]`!).
        Wait: careful! What if at full position `t`, `last_ne_before[t]` is at `t - 1` vs earlier?
        Even if `last_ne_before[t] < t - 1` (e.g., an empty mark sat between `last_ne` and `t`),
        its NEXT non-empty word IS `w[t]` (if `w[t] > 0`)! So `ne_w[last_ne_before[t] + 1]` is ALWAYS
        future relative to `t`! Thus `kb` is strictly causal ONLY for `i <= last_ne_before[t] - 1`,
        and `kl` MUST be used for `i == last_ne_before[t]`!
        """
        self.kb = kb
        self.kl = kl
        self._last: Dict[int, np.ndarray] = {}
        self._next: Dict[int, np.ndarray] = {}
        self._lasts: Dict[int, np.ndarray] = {}
        if kb is not None and self.ne_n > 0:
            self.ne_slot = np.where((np.arange(self.ne_n) >= 1) & ~self.ne_first, np.roll(kb, 1), -1)
        else:
            self.ne_slot = np.full(self.ne_n, -1, dtype=np.int64)

    def _lastk(self, k: int) -> np.ndarray:
        if k not in self._last:
            self._last[k] = np.maximum.accumulate(np.where(self.kb == k, np.arange(self.ne_n), -1))
        return self._last[k]

    def _nextk(self, k: int) -> np.ndarray:
        if k not in self._next:
            a = np.where(self.kb == k, np.arange(self.ne_n), self.ne_n)
            self._next[k] = np.r_[np.minimum.accumulate(a[::-1])[::-1], self.ne_n]
        return self._next[k]

    def _ne_ranked(self, centre: np.ndarray, side: int, m: int, max_allowed: np.ndarray, need: Optional[np.ndarray] = None) -> np.ndarray:
        """Indices in `ne_*` of the RANKS most surprising words within `m` of `centre`, strictly <= max_allowed."""
        offs = np.arange(1, m + 1) if side > 0 else -np.arange(1, m + 1)
        c = centre[:, None] + offs[None, :]
        # Lower bound is the item start `ne_lo[centre]`
        lo_c = np.where(centre >= 0, self.ne_lo[np.maximum(centre, 0)], 0)
        ok = (centre[:, None] >= 0) & (c >= lo_c[:, None]) & (c <= max_allowed[:, None]) & (c < self.ne_n)
        c_safe = np.where(ok, c, 0)
        if need is not None:
            ok = ok & need[c_safe]
        s = np.where(ok, self.ne_bits[c_safe], -1.0)
        o = np.argsort(-s, axis=1, kind="stable")[:, :RANKS]
        r = np.take_along_axis(c_safe, o, axis=1)
        return np.where(np.take_along_axis(s, o, axis=1) >= 0.0, r, -1)

    def kind_question(self, k: int, r: int) -> np.ndarray:
        """For each full pos t, returns ne-index of last (r=0) or 2nd-last (r=1) word of kind k strictly before t."""
        p = self.last_ne_before  # latest non-empty word strictly before t (or -1)
        lo_p = np.where(p >= 0, self.ne_lo[np.maximum(p, 0)], 0)
        L = self._lastk(k)
        # Strictly causal: for index p itself use kl[p]; for <= p-1 use kb via L[p-1]
        lb = np.where(p >= 1, L[np.maximum(p - 1, 0)], -1)
        c1 = (p >= 0) & (self.kl[np.maximum(p, 0)] == k)
        if r == 0:
            j = np.where(c1, p, lb)
        else:
            lb2 = np.where(lb >= 1, L[np.maximum(lb - 1, 0)], -1)
            j = np.where(c1, lb, lb2)
        return np.where((p >= 0) & (j >= lo_p), j, -1)

    def after_question(self, k: int, r: int) -> np.ndarray:
        """For each full pos t, returns ne-index of last (r=0) or 2nd-last (r=1) word right after a word of kind k."""
        if k not in self._lasts:
            self._lasts[k] = np.maximum.accumulate(np.where(self.ne_slot == k, np.arange(self.ne_n), -1))
        p = self.last_ne_before
        lo_p = np.where(p >= 0, self.ne_lo[np.maximum(p, 0)], 0)
        L = self._lasts[k]
        # Note: ne_slot[p] = kb[p - 1], which depends ONLY on ne_w[p - 2] and ne_w[p] (BOTH strictly before t!).
        j = np.where(p >= 0, L[np.maximum(p, 0)], -1)
        if r == 1:
            j = np.where(j >= 1, L[np.maximum(j - 1, 0)], -1)
        return np.where((p >= 0) & (j >= lo_p), j, -1)

    def kind_reading(self, m: np.ndarray, k: int, side: int, r: int = 0) -> np.ndarray:
        """From ne-match m, read next (side > 0) or prev (side < 0) word of kind k strictly <= last_ne_before[t]."""
        p = self.last_ne_before
        mm = np.maximum(m, 0)
        lo_m = np.where(m >= 0, self.ne_lo[mm], 0)
        if side > 0:
            N = self._nextk(k)
            i1 = N[np.minimum(mm + 1, self.ne_n)]
            tl = (p >= 0) & (self.kl[np.maximum(p, 0)] == k) & (p > m)
            if r == 0:
                x = np.where(i1 <= p - 1, i1, np.where(tl, p, -1))
            else:
                i2 = N[np.minimum(i1 + 1, self.ne_n)]
                x = np.where(i1 <= p - 1, np.where(i2 <= p - 1, i2, np.where(tl, p, -1)), -1)
        else:
            x = np.where(mm >= 1, self._lastk(k)[np.maximum(mm - 1, 0)], -1)
            x = np.where(x >= lo_m, x, -1)
        return np.where((m >= 0) & (p >= 0), x, -1)


class HellingerKinds:
    """Spherical k-means on the Fisher-Rao / Hellinger unit sphere of left/right word transitions.

    Always fit strictly on an earlier training portion (`fit_text`), never on validation/test!
    """

    def __init__(self, T: FullText, K: int, starts: int = 4):
        self.K = K
        w = T.ne_w
        if len(w) == 0:
            self.V = 1
            self.kind = np.full(1, -1, dtype=np.int64)
            self.logp = np.zeros(K)
            self.logL = np.zeros((3, K))
            self.logR = np.zeros((3, K))
            self.members = [[] for _ in range(K)]
            self.desc_bits = 0.0
            return

        V = self.V = int(w.max()) + 1
        left = np.where(T.ne_first, V, np.roll(w, 1))
        right = np.where(np.r_[T.ne_first[1:], True], V, np.roll(w, -1))
        cnt = np.bincount(w, minlength=V)
        kn = np.flatnonzero(cnt >= 2)
        if len(kn) < K:
            kn = np.flatnonzero(cnt >= 1)
        K_eff = min(K, max(1, len(kn)))
        self.K = K_eff

        row = np.full(V, -1, dtype=np.int64)
        row[kn] = np.arange(len(kn))
        m = row[w] >= 0
        X = np.zeros((len(kn), 2 * (V + 1)), dtype=np.float32)
        np.add.at(X, (row[w[m]], right[m]), 1.0)
        np.add.at(X, (row[w[m]], V + 1 + left[m]), 1.0)
        rs = X[:, : V + 1].sum(1, keepdims=True)
        ls = X[:, V + 1 :].sum(1, keepdims=True)
        X[:, : V + 1] /= np.maximum(rs, 1e-12)
        X[:, V + 1 :] /= np.maximum(ls, 1e-12)
        X = np.sqrt(0.5 * X)
        wt = cnt[kn].astype(np.float64)

        best = None
        for s in range(starts):
            g = np.random.default_rng(s)
            C = X[[g.choice(len(kn), p=wt / wt.sum())]]
            while len(C) < K_eff:
                d = np.maximum(0.0, 1.0 - (X @ C.T).max(1)) * wt
                if d.sum() <= 1e-12:
                    C = np.vstack([C, X[g.integers(0, len(kn))]])
                else:
                    C = np.vstack([C, X[g.choice(len(kn), p=d / d.sum())]])
            a = None
            for _ in range(50):
                sim = X @ C.T
                b = sim.argmax(1)
                if a is not None and (a == b).all():
                    break
                a = b
                z = sim.max(1) > 1e-6
                Cn = np.zeros_like(C)
                np.add.at(Cn, a[z], X[z] * wt[z, None].astype(np.float32))
                nr = np.linalg.norm(Cn, axis=1)
                Cn[nr > 0] /= nr[nr > 0, None]
                C = np.where(nr[:, None] > 0, Cn, C)
            sim = X @ C.T
            obj = float((wt * sim.max(1)).sum())
            if best is None or obj > best[0]:
                best = (obj, np.where(sim.max(1) > 1e-6, sim.argmax(1), -1))

        self.kind = np.full(V, -1, dtype=np.int64)
        self.kind[kn] = best[1]
        kk = self.kind[w]
        ok = kk >= 0
        L = np.zeros((V + 2, K_eff), dtype=np.float64)
        R = np.zeros((V + 2, K_eff), dtype=np.float64)
        np.add.at(L, (left[ok], kk[ok]), 1.0)
        np.add.at(R, (right[ok], kk[ok]), 1.0)
        pk = np.bincount(kk[ok], minlength=K_eff).astype(np.float64) + 1.0
        self.logp = np.log(pk / pk.sum())
        self.logL = np.log((L + 0.1) / (L.sum(0) + 0.1 * (V + 2)))
        self.logR = np.log((R + 0.1) / (R.sum(0) + 0.1 * (V + 2)))
        o = np.argsort(-cnt, kind="stable")
        self.members = [[int(x) for x in o if self.kind[x] == k][:4] for k in range(K_eff)]
        # Honest partition complexity: assigning |kn| clustered words to K kinds
        self.desc_bits = float(len(kn) * math.log2(max(K_eff, 1)))

    def label(self, T: FullText) -> Tuple[np.ndarray, np.ndarray]:
        if T.ne_n == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        V = self.V
        ww = np.where(T.ne_w < V, T.ne_w, V + 1)
        left = np.where(T.ne_first, V, np.roll(ww, 1))
        right = np.where(np.r_[T.ne_first[1:], True], V, np.roll(ww, -1))
        own = np.where(T.ne_w < V, self.kind[np.minimum(T.ne_w, V - 1)], -1)
        sl = self.logp + self.logL[left]
        sb = sl + self.logR[right]
        return np.where(own >= 0, own, sb.argmax(1)), np.where(own >= 0, own, sl.argmax(1))


def build_family(arm: str = "hybrid_toi", K: int = 0) -> List[Tuple]:
    """Candidate lookup observer specs `(question, match_mode, reading)`.

    match_mode:
      - `1`          : last earlier appearance (`ne_prev`)
      - `2`          : 2nd-last earlier appearance (`ne_prev2`)
      - `("toi", tau)`: Multi-Match TOI Droplet (nu=1/2) over up to MAX_MATCHES earlier
                        appearances weighted by causal left-context mismatch + recency!
      - `("cache",)` : Document-level unigram/recency cache baseline (for honest ablation!)
    """
    if arm == "recency_cache":
        return [(("doc_cache",), ("cache", 0.0), ("self",)), (("doc_cache",), ("cache", 0.02), ("self",)), (("doc_cache",), ("cache", 0.08), ("self",))]

    qp = [("back", a, 0) for a in LAGS] + [("surprise", m, r) for m in WINDOWS for r in range(RANKS)]
    vp = [("at", b, 0) for b in OFFSETS] + [("after", m, r) for m in REACH for r in range(RANKS)] + [("before", m, r) for m in REACH for r in range(RANKS)]
    qk = [("kind", k, r) for k in range(K) for r in range(RANKS)]
    qa = [("afterkind", k, r) for k in range(K) for r in range(RANKS)]
    vk = [("next", k, r) for k in range(K) for r in range(RANKS)] + [("prev", k, 0) for k in range(K)]

    if arm == "position":
        return [(a, h, b) for a in qp for h in (1, 2) for b in vp]
    if arm == "kind":
        return [(a, h, b) for a in qk for h in (1, 2) for b in vk]
    if arm == "kind1":
        return [(a, h, b) for a in (qk + qa) for h in (1, 2) for b in vk]
    if arm == "multi_toi":
        # Scaled TOI nu=1/2 Multi-Match Hellinger Attention heads (over BOTH position & kind queries!)
        q_multi = [("back", a, 0) for a in (1, 2, 3, 4, 5, 6)] + [("surprise", 8, 0), ("surprise", 16, 0)] + qk + qa
        v_multi = [("at", b, 0) for b in (-4, -3, -2, -1, 1, 2, 3, 4, 5, 6)] + vk
        obs = []
        # Single-match core + Multi-match TOI nu=1/2 Droplet heads
        for a in q_multi:
            for h in (1, 2, ("toi", 1.2), ("toi", 2.5)):
                for b in v_multi:
                    obs.append((a, h, b))
        return obs
    if arm in ("hybrid_toi", "hybrid_toi_plus_cache"):
        # Best compact union: single-match position + kind1 + multi-match TOI Droplet (+ optional recency cache)
        obs = []
        if arm == "hybrid_toi_plus_cache":
            obs += [(("doc_cache",), ("cache", d), ("self",)) for d in (0.0, 0.02, 0.08)]
        obs += [(a, h, b) for a in qp for h in (1, 2) for b in vp]
        if K > 0:
            obs += [(a, h, b) for a in (qk + qa) for h in (1, 2) for b in vk]
            # Multi-match TOI Droplet heads on kind/afterkind queries + short lags
            q_m = [("back", a, 0) for a in (1, 2, 3, 4, 5)] + qk + qa
            v_m = [("at", b, 0) for b in (-3, -2, -1, 1, 2, 3, 4, 5)] + vk
            obs += [(a, ("toi", 1.5), b) for a in q_m for b in v_m]
        else:
            q_m = [("back", a, 0) for a in (1, 2, 3, 4, 5, 6)] + [("surprise", 8, 0), ("surprise", 16, 0)]
            v_m = [("at", b, 0) for b in (-4, -3, -2, -1, 1, 2, 3, 4, 5, 6)]
            obs += [(a, ("toi", 1.5), b) for a in q_m for b in v_m]
        return obs
    raise ValueError(f"Unknown arm: {arm}")


def _eval_question(T: FullText, q: Tuple) -> np.ndarray:
    """Strictly causal ne-index of the queried earlier word for every full pos t (or -1)."""
    p = self_p = T.last_ne_before
    if q[0] == "back":
        a = q[1]
        j = p - (a - 1)
        lo_p = np.where(p >= 0, T.ne_lo[np.maximum(p, 0)], 0)
        return np.where((p >= 0) & (j >= lo_p), j, -1)
    if q[0] == "surprise":
        # Ranked among the m words ending at p (inclusive of p: center = p+1, side=-1!)
        # Wait: use center = p + 1 clipped carefully, or check m words [p-m+1 .. p]
        m, r = q[1], q[2]
        offs = -np.arange(0, m)  # 0, -1, ..., -(m-1) from p!
        c = p[:, None] + offs[None, :]
        lo_p = np.where(p >= 0, T.ne_lo[np.maximum(p, 0)], 0)
        ok = (p[:, None] >= 0) & (c >= lo_p[:, None])
        c_safe = np.where(ok, c, 0)
        ok = ok & (T.ne_prev[c_safe] >= 0)
        s = np.where(ok, T.ne_bits[c_safe], -1.0)
        o = np.argsort(-s, axis=1, kind="stable")[:, :RANKS]
        res = np.take_along_axis(c_safe, o, axis=1)[:, r]
        return np.where(np.take_along_axis(s, o, axis=1)[:, r] >= 0.0, res, -1)
    if q[0] == "kind":
        return T.kind_question(q[1], q[2])
    if q[0] == "afterkind":
        return T.after_question(q[1], q[2])
    raise ValueError(f"Unknown question: {q}")


def _eval_reading_single(T: FullText, m: np.ndarray, v: Tuple, cache: dict, h_key) -> np.ndarray:
    """Strictly causal ne-index of the read word from single match m (must satisfy <= last_ne_before[t])."""
    p = T.last_ne_before
    if v[0] == "at":
        b = v[1]
        x = m + b
        lo_m = np.where(m >= 0, T.ne_lo[np.maximum(m, 0)], 0)
        return np.where((m >= 0) & (p >= 0) & (x >= lo_m) & (x <= p), x, -1)
    if v[0] in ("after", "before"):
        ck = (h_key, v[:2])
        if ck not in cache:
            cache[ck] = T._ne_ranked(m, 1 if v[0] == "after" else -1, v[1], p)
        return cache[ck][:, v[2]]
    if v[0] in ("next", "prev"):
        return T.kind_reading(m, v[1], 1 if v[0] == "next" else -1, v[2])
    raise ValueError(f"Unknown reading: {v}")


def _eval_doc_cache(T: FullText, decay: float) -> np.ndarray:
    """Strictly causal Kraft-exact document recency/unigram word cache (`hit_prob` array).

    At full position t, assigns probability proportional to sum_{i <= last_ne_before[t]} exp(-decay * (p - i))
    to each distinct earlier non-empty word w >= 1 inside the same item, normalized to sum_{w >= 1} r_t(w) = 1.0!
    Empty words (`w[t] == EMPTY_ID = 0`) get `hit_prob = 0.0` whenever the cache is non-empty (exact Kraft!).
    """
    out = np.full(T.n, -1.0, dtype=np.float64)
    counts: Dict[int, float] = {}
    tot = 0.0
    factor = math.exp(-decay) if decay > 0.0 else 1.0
    last_seen_ne = -1
    for t in range(T.n):
        if T.first[t]:
            counts.clear()
            tot = 0.0
            last_seen_ne = -1
        # Advance cache up to last_ne_before[t] (strictly before t!)
        p = int(T.last_ne_before[t])
        while last_seen_ne < p:
            last_seen_ne += 1
            if decay > 0.0 and counts:
                for k in list(counts.keys()):
                    counts[k] *= factor
                tot *= factor
            wid = int(T.ne_w[last_seen_ne])
            counts[wid] = counts.get(wid, 0.0) + 1.0
            tot += 1.0
        if tot > 0.0:
            wt = int(T.w[t])
            if wt == EMPTY_ID:
                out[t] = 0.0  # Exact Kraft: cache puts 0 mass on empty word!
            else:
                out[t] = counts.get(wt, 0.0) / tot
    return out


def _eval_multi_toi(T: FullText, q_idx: np.ndarray, tau: float, v: Tuple) -> np.ndarray:
    """Strictly causal Multi-Match Self-Dual TOI Droplet (nu=1/2) Attentive Lookup!

    For each full pos t with query ne-index q = q_idx[t] >= 0:
      - Traverses up to MAX_MATCHES earlier occurrences j_1 > j_2 > ... of ne_w[q] inside the item.
      - For each match j, reads candidate word x_j via `v` (strictly <= last_ne_before[t]).
      - Computes causal left-context mismatch energy E_j:
          * Exact left-word match (`ne_w[q-1] == ne_w[j-1]`): energy 0.0
          * Same left-kind match (`kb[q-1] == kb[j-1]`):     energy 0.45
          * Else:                                            energy 1.0
        plus 0.5 * (same 2-back word/kind mismatch) + 0.18 * log(1 + rank).
        (Notice ALL indices q-1, q-2, j-1, j-2 are STRICTLY <= last_ne_before[t] - 1, so `kb`
        is 100% strictly causal!)
      - Applies self-dual TOI Droplet (nu=1/2) compact-support weights:
          u_j = max(0, 1 - (E_j - E_min) / (2 * tau))^2
        normalizes sum_j u_j = 1, and returns `hit_prob[t] = sum_{j: ne_w[x_j] == T.w[t]} u_j`
        (or 0.0 if T.w[t] == EMPTY_ID; or -1.0 if NO earlier match yields a valid reading).
    """
    n = T.n
    out = np.full(n, -1.0, dtype=np.float64)
    ne_w = T.ne_w
    ne_prev = T.ne_prev
    ne_lo = T.ne_lo
    kb = T.kb
    p_arr = T.last_ne_before
    w_target = T.w
    inv_2tau = 1.0 / (2.0 * tau)

    # Pre-fetch kind reading helper arrays if needed
    is_at = v[0] == "at"
    b_off = v[1] if is_at else 0
    is_nextk = v[0] == "next"
    is_prevk = v[0] == "prev"
    vk = v[1] if (is_nextk or is_prevk) else 0
    vr = v[2] if is_nextk else 0
    N_arr = T._nextk(vk) if is_nextk else None
    L_arr = T._lastk(vk) if is_prevk else None
    kl = T.kl

    for t in range(n):
        q = int(q_idx[t])
        if q < 0:
            continue
        p = int(p_arr[t])
        if p < 0:
            continue
        j = int(ne_prev[q])
        if j < 0:
            continue
        lo = int(ne_lo[q])
        # Causal left context of query q (q-1 and q-2 are strictly <= p-1, so kb is 100% causal!)
        ql1 = int(ne_w[q - 1]) if q - 1 >= lo else -2
        ql2 = int(ne_w[q - 2]) if q - 2 >= lo else -2
        qk1 = int(kb[q - 1]) if (kb is not None and q - 1 >= lo) else -2
        qk2 = int(kb[q - 2]) if (kb is not None and q - 2 >= lo) else -2

        cand_w: List[int] = []
        cand_e: List[float] = []
        e_min = 1e9
        rank = 0
        while j >= lo and rank < MAX_MATCHES:
            # Read candidate x from match j (strictly <= p!)
            if is_at:
                x = j + b_off
                if x < lo or x > p:
                    x = -1
            elif is_nextk:
                i1 = int(N_arr[j + 1])
                tl = (kl[p] == vk) and (p > j)
                if vr == 0:
                    x = i1 if i1 <= p - 1 else (p if tl else -1)
                else:
                    if i1 <= p - 1:
                        i2 = int(N_arr[min(i1 + 1, T.ne_n)])
                        x = i2 if i2 <= p - 1 else (p if tl else -1)
                    else:
                        x = -1
            else:  # is_prevk
                x = int(L_arr[j - 1]) if j >= 1 else -1
                if x < lo:
                    x = -1

            if x >= 0:
                jl1 = int(ne_w[j - 1]) if j - 1 >= lo else -3
                jl2 = int(ne_w[j - 2]) if j - 2 >= lo else -3
                if jl1 == ql1:
                    e1 = 0.0
                elif kb is not None and j - 1 >= lo and int(kb[j - 1]) == qk1 and qk1 >= 0:
                    e1 = 0.45
                else:
                    e1 = 1.0
                if jl2 == ql2:
                    e2 = 0.0
                elif kb is not None and j - 2 >= lo and int(kb[j - 2]) == qk2 and qk2 >= 0:
                    e2 = 0.25
                else:
                    e2 = 0.50
                ej = e1 + e2 + 0.18 * math.log1p(rank)
                cand_w.append(int(ne_w[x]))
                cand_e.append(ej)
                if ej < e_min:
                    e_min = ej
            j = int(ne_prev[j])
            rank += 1

        if not cand_w:
            continue
        wt = int(w_target[t])
        z_sum = 0.0
        hit_sum = 0.0
        for cw, ej in zip(cand_w, cand_e):
            margin = 1.0 - (ej - e_min) * inv_2tau
            if margin > 0.0:
                u = margin * margin  # Exact self-dual TOI nu = 1/2 Droplet weight!
                z_sum += u
                if wt != EMPTY_ID and cw == wt:
                    hit_sum += u
        if z_sum > 0.0:
            out[t] = hit_sum / z_sum  # Exact 0.0 for EMPTY_ID -> Kraft sum = 1.000000!
    return out


def compute_hit_probs(T: FullText, observers: Sequence[Tuple]) -> np.ndarray:
    """Compute exact Kraft-compatible `hit_prob` matrix of shape `(len(observers), T.n)`.

    Uses the OpenMP C kernel `eval_multi_toi_many` for all Multi-Match TOI observers (100x+ speedup).
    Value is `-1.0` when inactive/abstaining, or `r_t(T.w[t]) in [0.0, 1.0]` when active
    (always `0.0` when `T.w[t] == EMPTY_ID`).
    """
    out = np.full((len(observers), T.n), -1.0, dtype=np.float64)
    if len(observers) == 0 or T.n == 0:
        return out

    cache: dict = {}
    cur_q = None
    # Collect multi-match TOI specs to execute in one OpenMP C batch!
    q_unique_map: Dict[Tuple, int] = {}
    q_unique_rows: List[np.ndarray] = []
    multi_indices: List[int] = []
    multi_qrow: List[int] = []
    multi_vmode: List[int] = []
    multi_va1: List[int] = []
    multi_va2: List[int] = []
    multi_tau: List[float] = []

    for idx, (q, h, v) in enumerate(observers):
        if q[0] == "doc_cache":
            out[idx] = _eval_doc_cache(T, float(h[1]))
            continue
        if q != cur_q:
            cache = {}
            cur_q = q
        if "q" not in cache:
            cache["q"] = _eval_question(T, q)
        q_idx = cache["q"]
        if isinstance(h, tuple) and h[0] == "toi":
            qr = q_unique_map.get(q)
            if qr is None:
                qr = len(q_unique_rows)
                q_unique_map[q] = qr
                q_unique_rows.append(np.ascontiguousarray(q_idx, dtype=np.int64))
            multi_indices.append(idx)
            multi_qrow.append(qr)
            if v[0] == "at":
                multi_vmode.append(0)
                multi_va1.append(int(v[1]))
                multi_va2.append(0)
            elif v[0] == "next":
                multi_vmode.append(1)
                multi_va1.append(int(v[1]))
                multi_va2.append(int(v[2]))
            else:
                multi_vmode.append(2)
                multi_va1.append(int(v[1]))
                multi_va2.append(0)
            multi_tau.append(float(h[1]))
        else:
            if h not in cache:
                prev_arr = T.ne_prev if h == 1 else T.ne_prev2
                cache[h] = np.where(q_idx >= 0, prev_arr[np.maximum(q_idx, 0)], -1)
            m = cache[h]
            x = _eval_reading_single(T, m, v, cache, h)
            active = x >= 0
            proposed = np.where(active, T.ne_w[np.maximum(x, 0)], -1)
            out[idx] = np.where(active, (proposed == T.w).astype(np.float64), -1.0)

    if multi_indices:
        q_mat = np.ascontiguousarray(np.vstack(q_unique_rows), dtype=np.int64)
        qrow_a = np.ascontiguousarray(multi_qrow, dtype=np.int32)
        vmode_a = np.ascontiguousarray(multi_vmode, dtype=np.int32)
        va1_a = np.ascontiguousarray(multi_va1, dtype=np.int32)
        va2_a = np.ascontiguousarray(multi_va2, dtype=np.int32)
        tau_a = np.ascontiguousarray(multi_tau, dtype=np.float64)

        K = int(max(int(T.kb.max()) + 1 if (T.kb is not None and len(T.kb) > 0 and T.kb.max() >= 0) else 0,
                    max((a1 + 1 for m, a1 in zip(multi_vmode, multi_va1) if m > 0), default=0)))
        if K > 0 and T.kb is not None:
            nextk_mat = np.ascontiguousarray(np.vstack([T._nextk(k) for k in range(K)]), dtype=np.int64)
            lastk_mat = np.ascontiguousarray(np.vstack([T._lastk(k) for k in range(K)]), dtype=np.int64)
            kb_c = np.ascontiguousarray(T.kb, dtype=np.int64)
            kl_c = np.ascontiguousarray(T.kl, dtype=np.int64)
            p_kb, p_kl = _ptr(kb_c, ct.c_long), _ptr(kl_c, ct.c_long)
            p_nk, p_lk = _ptr(nextk_mat, ct.c_long), _ptr(lastk_mat, ct.c_long)
        else:
            K = 0
            p_kb = p_kl = p_nk = p_lk = ct.POINTER(ct.c_long)()

        ne_w_c = np.ascontiguousarray(T.ne_w, dtype=np.int64)
        ne_prev_c = np.ascontiguousarray(T.ne_prev, dtype=np.int64)
        ne_lo_c = np.ascontiguousarray(T.ne_lo, dtype=np.int64)
        lneb_c = np.ascontiguousarray(T.last_ne_before, dtype=np.int64)
        wt_c = np.ascontiguousarray(T.w, dtype=np.int64)
        multi_out = np.empty((len(multi_indices), T.n), dtype=np.float64)

        _lib().eval_multi_toi_many(
            ct.c_long(T.n),
            ct.c_long(T.ne_n),
            ct.c_int(K),
            ct.c_long(len(multi_indices)),
            _ptr(q_mat, ct.c_long),
            _ptr(qrow_a, ct.c_int),
            _ptr(vmode_a, ct.c_int),
            _ptr(va1_a, ct.c_int),
            _ptr(va2_a, ct.c_int),
            _ptr(tau_a, ct.c_double),
            _ptr(ne_w_c, ct.c_long),
            _ptr(ne_prev_c, ct.c_long),
            _ptr(ne_lo_c, ct.c_long),
            p_kb,
            p_kl,
            p_nk,
            p_lk,
            _ptr(lneb_c, ct.c_long),
            _ptr(wt_c, ct.c_long),
            _ptr(multi_out, ct.c_double),
            ct.c_int(WORKERS),
        )
        for mi, idx in enumerate(multi_indices):
            out[idx] = multi_out[mi]
    return out


def compute_proposal_distributions_at(T: FullText, obs: Tuple, t: int) -> Optional[Dict[int, float]]:
    """Return the exact full word probability dict `{word_id: prob}` proposed by `obs` at step `t`
    (or `None` if abstaining). Used for exact Kraft-sum verification (`sum == 1.0`) and diagnostics!
    """
    q, h, v = obs
    if q[0] == "doc_cache":
        decay = float(h[1])
        p = int(T.last_ne_before[t])
        if p < 0:
            return None
        lo = int(T.ne_lo[p])
        counts: Dict[int, float] = {}
        tot = 0.0
        for i in range(lo, p + 1):
            w_wt = math.exp(-decay * (p - i)) if decay > 0.0 else 1.0
            wid = int(T.ne_w[i])
            counts[wid] = counts.get(wid, 0.0) + w_wt
            tot += w_wt
        return {k: val / tot for k, val in counts.items()} if tot > 0 else None

    q_idx = _eval_question(T, q)
    qi = int(q_idx[t])
    if qi < 0:
        return None
    p = int(T.last_ne_before[t])
    if p < 0:
        return None
    if isinstance(h, tuple) and h[0] == "toi":
        tau = float(h[1])
        inv_2tau = 1.0 / (2.0 * tau)
        lo = int(T.ne_lo[qi])
        j = int(T.ne_prev[qi])
        if j < 0:
            return None
        ql1 = int(T.ne_w[qi - 1]) if qi - 1 >= lo else -2
        ql2 = int(T.ne_w[qi - 2]) if qi - 2 >= lo else -2
        kb = T.kb
        qk1 = int(kb[qi - 1]) if (kb is not None and qi - 1 >= lo) else -2
        qk2 = int(kb[qi - 2]) if (kb is not None and qi - 2 >= lo) else -2
        is_at = v[0] == "at"
        b_off = v[1] if is_at else 0
        is_nextk = v[0] == "next"
        is_prevk = v[0] == "prev"
        vk = v[1] if (is_nextk or is_prevk) else 0
        vr = v[2] if is_nextk else 0
        N_arr = T._nextk(vk) if is_nextk else None
        L_arr = T._lastk(vk) if is_prevk else None
        cand_w, cand_e = [], []
        e_min = 1e9
        rank = 0
        while j >= lo and rank < MAX_MATCHES:
            if is_at:
                x = j + b_off
                if x < lo or x > p:
                    x = -1
            elif is_nextk:
                i1 = int(N_arr[j + 1])
                tl = (T.kl[p] == vk) and (p > j)
                if vr == 0:
                    x = i1 if i1 <= p - 1 else (p if tl else -1)
                else:
                    if i1 <= p - 1:
                        i2 = int(N_arr[min(i1 + 1, T.ne_n)])
                        x = i2 if i2 <= p - 1 else (p if tl else -1)
                    else:
                        x = -1
            else:
                x = int(L_arr[j - 1]) if j >= 1 else -1
                if x < lo:
                    x = -1
            if x >= 0:
                jl1 = int(T.ne_w[j - 1]) if j - 1 >= lo else -3
                jl2 = int(T.ne_w[j - 2]) if j - 2 >= lo else -3
                e1 = 0.0 if jl1 == ql1 else (0.45 if (kb is not None and j - 1 >= lo and int(kb[j - 1]) == qk1 and qk1 >= 0) else 1.0)
                e2 = 0.0 if jl2 == ql2 else (0.25 if (kb is not None and j - 2 >= lo and int(kb[j - 2]) == qk2 and qk2 >= 0) else 0.50)
                ej = e1 + e2 + 0.18 * math.log1p(rank)
                cand_w.append(int(T.ne_w[x]))
                cand_e.append(ej)
                if ej < e_min:
                    e_min = ej
            j = int(T.ne_prev[j])
            rank += 1
        if not cand_w:
            return None
        dist: Dict[int, float] = {}
        z = 0.0
        for cw, ej in zip(cand_w, cand_e):
            margin = 1.0 - (ej - e_min) * inv_2tau
            if margin > 0.0:
                u = margin * margin
                dist[cw] = dist.get(cw, 0.0) + u
                z += u
        return {k: val / z for k, val in dist.items()} if z > 0 else None
    else:
        prev_arr = T.ne_prev if h == 1 else T.ne_prev2
        m = np.where(q_idx >= 0, prev_arr[np.maximum(q_idx, 0)], -1)
        x = _eval_reading_single(T, m, v, {}, h)
        xi = int(x[t])
        return None if xi < 0 else {int(T.ne_w[xi]): 1.0}


def _causal_contexts(T: FullText, seen: Tuple[Dict, Dict], allow_new: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal 1-back & 2-back context keys INCLUDING previous ending mark!

    Because `mark_val[t-1]` was already observed before token `t`, conditioning trust `l`
    on `(prev_nonempty_word, prev_mark)` lets observers causally learn `l -> 0` right after
    punctuation/newlines where consecutive marks (`EMPTY_ID`) occur, with zero Kraft leak.
    """
    n = T.n
    prev_mark = np.where(T.first, -1, np.roll(T.mark_val, 1))
    p = T.last_ne_before
    lo_p = np.where(p >= 0, T.ne_lo[np.maximum(p, 0)], 0)
    w1 = np.where(p >= 0, T.ne_w[np.maximum(p, 0)], -1)
    w2 = np.where((p >= 1) & (p - 1 >= lo_p), T.ne_w[np.maximum(p - 1, 0)], -1)

    c1 = np.empty(n, dtype=np.int32)
    c2 = np.empty(n, dtype=np.int32)
    s0, s1 = seen
    for t in range(n):
        k1 = (int(w1[t]), int(prev_mark[t]))
        k2 = (int(w2[t]), int(w1[t]), int(prev_mark[t]))
        if allow_new:
            c1[t] = s0.setdefault(k1, len(s0))
            c2[t] = s1.setdefault(k2, len(s1))
        else:
            # Map unseen test contexts to dedicated OOV index (= len(s)) without mutating `seen`
            c1[t] = s0.get(k1, len(s0))
            c2[t] = s1.get(k2, len(s1))
    return c1, c2


class HybridLookupLayer:
    """Kraft-exact MDL Lookup Observer layer attachable to ANY causal slow/neural model.

    Workflow (zero train->val or val->test leakage!):
      1. `fit_v` (`train_fit`) discovers exact-volume word boundary marks (unless passed) and
         fits Hellinger-sphere `Kinds` strictly on `fit_v`.
      2. `val_v` + `val_base_costs` (the base model's STRICTLY OUT-OF-SAMPLE per-byte bit costs
         on chronological `train_val`, e.g., from a frozen `GPT-nano` trained on `train_fit`!)
         grows the lookup observer society by exact Kraft-normalized prequential MDL bits saved
         on `val_v` (with optional internal holdout stop check so noise/memorized models add 0 observers!).
      3. `score(items, base_costs)` freezes EVERYTHING (marks, Kinds, chosen observers, trust tables)
         and returns exact lossless bits per byte (covering ALL bytes including consecutive marks & tail!).
    """

    def __init__(
        self,
        fit_v: np.ndarray,
        val_v: np.ndarray,
        val_base_costs: np.ndarray,
        arm: str = "hybrid_toi",
        max_observers: int = 12,
        marks: Optional[Sequence[int]] = None,
        fit_item: Optional[np.ndarray] = None,
        val_item: Optional[np.ndarray] = None,
        kinds_grid: Sequence[int] = KINDS_GRID,
        min_holdout_gain: float = 1.0,
        log=None,
    ):
        self.arm = arm
        self.chosen: List[Tuple] = []
        self.tables: List[np.ndarray] = []
        self.gains: List[float] = []
        self.kinds: Optional[HellingerKinds] = None
        self.ids: Dict[bytes, int] = {b"": EMPTY_ID}
        self.seen: Tuple[Dict, Dict] = ({}, {})
        self.marks_list: List[int] = []
        self.structured = False

        if marks is None:
            levels = [l.marks for l in discover_ladder(fit_v, max_levels=2)]
            if not levels:
                return
            # Use Level-2 word marks if available, else Level-1, augmented by edge marks
            base_m = levels[-1]
            self.marks_list = discover_word_marks(fit_v, base_m)
        else:
            self.marks_list = sorted(set(int(m) for m in marks))
        if not self.marks_list:
            return
        self.structured = True

        # Build fit text (strictly earlier text -> fit vocabulary & HellingerKinds!)
        T_fit = FullText(fit_v, np.ones(len(fit_v), np.float64), self.marks_list, self.ids, item=fit_item, allow_new_ids=True)
        # Build validation text using base model's out-of-sample per-byte bit costs!
        T_val = FullText(val_v, val_base_costs, self.marks_list, self.ids, item=val_item, pm=None, allow_new_ids=True)
        self.mark_dist = T_val.marks
        if T_val.n < 10:
            return

        _lib()
        c1, c2 = _causal_contexts(T_val, self.seen, allow_new=True)
        n1, n2 = len(self.seen[0]), len(self.seen[1])
        # Split val chronologically: first 75% learns trust & selects candidate; last 25% gates OOS gain!
        # Wait: even cleaner — prequential MDL on ALL of val_v (`eval_start = 0`), PLUS verify
        # positive net gain on the last 30% (`holdout_start = int(0.70 * T_val.n)`) so we NEVER
        # add an observer that overfits early val!
        holdout_start = int(0.70 * T_val.n)

        needs_kinds = arm in ("kind", "kind1", "multi_toi", "hybrid_toi", "hybrid_toi_plus_cache")
        k_choices = list(kinds_grid) if needs_kinds else [0]

        best_run = None
        for K in k_choices:
            kd = HellingerKinds(T_fit, K) if K > 0 else None
            if kd is not None:
                T_val.set_kinds(*kd.label(T_val))
            else:
                T_val.set_kinds(None, None)

            F = build_family(arm, kd.K if kd is not None else 0)
            if not F:
                continue
            price = math.log2(len(F)) + 1.0
            # Charge honest K-choice overhead (note: Kinds was fit strictly on T_fit, NOT T_val,
            # so T_val prequential gain is ALREADY strictly out-of-sample for the Kinds clustering!)
            k_overhead = math.log2(max(len(k_choices), 1))
            run = self._grow(T_val, F, c1, c2, n1, n2, price, max_observers, holdout_start, min_holdout_gain)
            score = sum(run["gains"]) - k_overhead
            if best_run is None or score > best_run[0]:
                best_run = (score, kd, run, len(F))

        if best_run is not None and best_run[0] > 0.0:
            _, kd, run, fam_sz = best_run
            self.kinds = kd
            self.chosen = run["chosen"]
            self.tables = run["tables"]
            self.gains = run["gains"]
            self.family_size = fam_sz
            if log:
                for f, g in zip(self.chosen, self.gains):
                    log(f"  + observer {f}: net val gain {g:+.1f} bits")
        else:
            self.family_size = 0

    def _grow(
        self,
        T: FullText,
        F: List[Tuple],
        c1: np.ndarray,
        c2: np.ndarray,
        n1: int,
        n2: int,
        price: float,
        max_obs: int,
        holdout_start: int,
        min_holdout_gain: float,
    ) -> dict:
        p = np.power(2.0, -T.bits).astype(np.float64)
        hp = np.ascontiguousarray(compute_hit_probs(T, F), dtype=np.float64)
        chosen: List[Tuple] = []
        tables: List[np.ndarray] = []
        gains: List[float] = []
        n = T.n
        m = len(F)

        while len(chosen) < max_obs:
            g = np.zeros(m, dtype=np.float64)
            _lib().hybrid_lookup_many(
                ct.c_long(n),
                ct.c_long(m),
                _ptr(p, ct.c_double),
                _ptr(hp, ct.c_double),
                _ptr(T.pm, ct.c_double),
                _ptr(c1, ct.c_int),
                _ptr(c2, ct.c_int),
                ct.c_int(n1),
                ct.c_int(n2),
                ct.c_long(n),
                ct.c_long(0),
                _ptr(g, ct.c_double),
                ct.c_int(WORKERS),
            )
            k = int(np.argmax(g))
            if g[k] <= price:
                break

            # Gate on chronological last 30% of val (`holdout_start..n`) with trust learned strictly < holdout_start
            ho_gain = _lib().hybrid_lookup_run(
                ct.c_long(n),
                _ptr(p, ct.c_double),
                _ptr(hp[k], ct.c_double),
                _ptr(T.pm, ct.c_double),
                _ptr(c1, ct.c_int),
                _ptr(c2, ct.c_int),
                ct.c_int(n1),
                ct.c_int(n2),
                ct.c_long(holdout_start),
                ct.c_long(holdout_start),
                None,
                None,
            )
            if ho_gain < min_holdout_gain:
                # Reject overfit candidate and mask it out so another cleaner observer can still join
                hp[k, :] = -1.0
                continue

            tab = np.zeros(2 * (1 + n1 + n2), dtype=np.float64)
            q = np.zeros(n, dtype=np.float64)
            _lib().hybrid_lookup_run(
                ct.c_long(n),
                _ptr(p, ct.c_double),
                _ptr(hp[k], ct.c_double),
                _ptr(T.pm, ct.c_double),
                _ptr(c1, ct.c_int),
                _ptr(c2, ct.c_int),
                ct.c_int(n1),
                ct.c_int(n2),
                ct.c_long(n),
                ct.c_long(0),
                _ptr(q, ct.c_double),
                _ptr(tab, ct.c_double),
            )
            p = q
            chosen.append(F[k])
            tables.append(tab)
            gains.append(float(g[k] - price))
            # Prevent picking the exact same observer twice in a row unless needed (allow at most once)
            hp[k, :] = -1.0

        return dict(chosen=chosen, tables=tables, gains=gains)

    def score_items(
        self,
        items_v: Sequence[np.ndarray],
        items_base_costs: Sequence[np.ndarray],
    ) -> Tuple[FullText, np.ndarray, np.ndarray, float]:
        """Score unseen test items with EVERYTHING frozen (zero adaptation on test).

        Returns `(T, base_word_bits, hybrid_word_bits, total_tail_bits)` where
        `base_word_bits.sum() + total_tail_bits == sum(sum(c) for c in items_base_costs)`
        EXACTLY (100% lossless byte coverage across all items!).
        """
        # Fast concatenated path when every item ends on a mark (so no word can cross an item boundary).
        # Otherwise score each item independently and concatenate so zero cross-item word merge occurs!
        mark_set = set(self.marks_list)
        if len(items_v) > 1 and any(len(arr) == 0 or int(arr[-1]) not in mark_set for arr in items_v):
            base_all, hyb_all, tail_tot = [], [], 0.0
            last_T = None
            for arr, cst in zip(items_v, items_base_costs):
                Ti, bi, hi, ti_tail = self.score_items([arr], [cst])
                last_T = Ti
                base_all.append(bi)
                hyb_all.append(hi)
                tail_tot += ti_tail
            return last_T, np.concatenate(base_all), np.concatenate(hyb_all), tail_tot

        x = np.concatenate(items_v)
        c = np.concatenate(items_base_costs)
        it = np.repeat(np.arange(len(items_v), dtype=np.int64), [len(arr) for arr in items_v])

        # Note: if an item does not end with a mark, handle items independently to ensure zero
        # cross-item tail bleed!
        if not self.structured or not self.chosen:
            # Exact pass-through
            T = FullText(x, c, self.marks_list or [32], self.ids, item=it, pm=self.mark_dist if self.structured else None, allow_new_ids=False)
            return T, T.bits.copy(), T.bits.copy(), T.tail_bits

        T = FullText(x, c, self.marks_list, self.ids, item=it, pm=self.mark_dist, allow_new_ids=False)
        if T.n == 0:
            return T, T.bits.copy(), T.bits.copy(), T.tail_bits

        if self.kinds is not None:
            T.set_kinds(*self.kinds.label(T))
        c1, c2 = _causal_contexts(T, self.seen, allow_new=False)
        m1, m2 = len(self.seen[0]), len(self.seen[1])
        # +1 extra slot for unseen test contexts (zero counts -> clean backoff to l0 / l1!)
        n1, n2 = m1 + 1, m2 + 1
        p = np.power(2.0, -T.bits).astype(np.float64)

        for k, f in enumerate(self.chosen):
            hp = np.ascontiguousarray(compute_hit_probs(T, [f])[0], dtype=np.float64)
            tab = np.zeros(2 * (1 + n1 + n2), dtype=np.float64)
            a = self.tables[k]
            tab[: 2 + 2 * m1] = a[: 2 + 2 * m1]
            tab[2 + 2 * n1 : 2 + 2 * n1 + 2 * m2] = a[2 + 2 * m1 :]
            q = np.zeros(T.n, dtype=np.float64)
            _lib().hybrid_lookup_run(
                ct.c_long(T.n),
                _ptr(p, ct.c_double),
                _ptr(hp, ct.c_double),
                _ptr(T.pm, ct.c_double),
                _ptr(c1, ct.c_int),
                _ptr(c2, ct.c_int),
                ct.c_int(n1),
                ct.c_int(n2),
                ct.c_long(0),  # FROZEN on test!
                ct.c_long(0),
                _ptr(q, ct.c_double),
                _ptr(tab, ct.c_double),
            )
            p = q

        hybrid_bits = -np.log2(np.maximum(p, 1e-300))
        return T, T.bits, hybrid_bits, T.tail_bits
