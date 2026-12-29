"""Sparse bitnet agents: a chunk is a net of bits with few arrows, not a full table.

A full table on n bits needs 2^n - 1 numbers, out of reach for 16-bit sound. Here every bit of the
chunk names its own few parents among the earlier bits of the stream, inside the chunk or before it.
The order of the stream orders the arrows, so any choice is a legal net and each bit chooses alone.
"""
from __future__ import annotations

import ctypes as ct
import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .infovol import integer_price_bits

_L = None


def _lib():
    global _L
    if _L is None:
        here = Path(__file__).resolve().parent
        src, so = here / "sparse_kernel.c", here / "libsparse_kernel.so"
        if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
            tmp = here / f"libsparse_kernel.{os.getpid()}.so"
            subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(src), "-o", str(tmp), "-lm"], check=True)
            os.replace(tmp, so)
        _L = ct.CDLL(str(so))
        _L.sparse_bits.restype = ct.c_int64
    return _L


def _p(a, t):
    return a.ctypes.data_as(ct.POINTER(t))


def log2_volume_lower_bound(parents: Sequence[Sequence[int]]) -> float:
    """Closed-form lower bound of the volume of a bitnet (Rodriguez 2004, eq. 33); exact for complete
    nets and for nets where no parent has parents."""
    out = 0.0
    for i, p in enumerate(parents):
        a = -1 + sum(2.0 ** (len(q) - len(p) - 1) for q in parents if i in q)
        out += 2 ** len(p) * (2 * math.lgamma(a / 2 + 1) - math.lgamma(a + 2))
    return out / math.log(2)


@dataclass
class SparseNet:
    n: int
    phase: int
    lags: List[List[int]]
    price: float = 0.0
    gains: List[List[float]] = field(default_factory=list)

    contexts: int = 0      # contexts really met, filled by code()

    def code(self, bits: np.ndarray, learn_until: Optional[int] = None, silent: bool = True) -> np.ndarray:
        b = np.ascontiguousarray(bits, dtype=np.uint8)
        D = max(1, max(map(len, self.lags)))
        L = np.zeros((self.n, D), dtype=np.int32)
        for i, l in enumerate(self.lags):
            L[i, : len(l)] = l
        dl = np.array([len(l) for l in self.lags], dtype=np.int32)
        out = np.zeros(len(b))
        u = _lib().sparse_bits(_p(b, ct.c_uint8), ct.c_int64(len(b)), self.n, self.phase, D, _p(L, ct.c_int32), _p(dl, ct.c_int32),
                               int(silent), ct.c_int64(len(b) if learn_until is None else learn_until), _p(out, ct.c_double))
        if u < 0:
            raise RuntimeError("sparse kernel failed")
        self.contexts = int(u)
        return out


def far_lags(bits: np.ndarray, n: int, phase: int, i: int, window: int, reach: int, keep: int) -> List[int]:
    """Whole-chunk look-backs, far away, that agree or disagree most with bit i."""
    y = bits[phase + i :: n].astype(float)
    y = y - y.mean()
    m = min(reach, len(y) // 4)
    if m < 2 or not y.any():
        return []
    F = np.fft.rfft(y, 2 * len(y))
    r = np.abs(np.fft.irfft(F * F.conj())[: m + 2])
    k = np.arange(1, m + 1)
    k = k[(k * n > window) & (r[k] >= r[k - 1]) & (r[k] >= r[k + 1])]     # local peaks beyond the window
    return [int(q) * n for q in k[np.argsort(-r[k])][:keep]]


def grow_net(bits: np.ndarray, n: int, phase: int = 0, window: Optional[int] = None, max_parents: int = 16,
             reach: int = 0, keep: int = 6, pairs: bool = True) -> SparseNet:
    """Let every bit of the chunk pick its parents by exact evidence. `bits` is the training stream."""
    b = np.ascontiguousarray(bits, dtype=np.uint8)
    W = window or max(48, 3 * n)
    net = SparseNet(n, phase, [], integer_price_bits(n) + math.log2(n))
    for i in range(n):
        far = far_lags(b, n, phase, i, W, reach, keep) if reach else []
        extra = sorted({l + d for l in far for d in (-n, 0, n) if l + d > W})
        cand = np.array(list(range(1, W + 1)) + extra, dtype=np.int32)
        first = phase + i
        while first < cand.max():
            first += n
        cost = math.log2(len(cand)) + 1            # naming one parent, and saying "one more"
        lags, gain = np.zeros(64, dtype=np.int32), np.zeros(64)
        d = _lib().grow_parents(_p(b, ct.c_uint8), ct.c_int64(len(b)), n, ct.c_int64(first), _p(cand, ct.c_int32), len(cand),
                                max_parents, ct.c_double(cost), int(pairs and len(cand) <= 200), _p(lags, ct.c_int32), _p(gain, ct.c_double))
        net.lags.append(lags[:d].tolist())
        net.gains.append(gain[:d].tolist())
        net.price += 1 + d * cost
    return net


def choose_sparse_net(bits: np.ndarray, sizes: Sequence[int], judge_bits: int = 400_000, **kw) -> Tuple[SparseNet, List[Tuple[int, float]]]:
    """Grow a net for every chunk size and keep the one with the smallest total bill (net + stream)."""
    x = bits[:judge_bits]
    best, table = None, []
    for n in sizes:
        net = grow_net(x, n, **kw)
        bill = net.price + float(net.code(x).sum())
        table.append((n, bill))
        if best is None or bill < best[0]:
            best = (bill, net)
    return best[1], table


@dataclass
class Choice:
    family: str                       # "dense look-back", "sparse net", "sparse net, far look-back"
    n: int
    bill: float                       # bits paid for the training stream, the agent's own description included
    code: object                      # code(bits, learn_until) -> bits paid per bit
    net: Optional[SparseNet] = None
    table: dict = field(default_factory=dict)


def choose_agent(bits: np.ndarray, sizes: Sequence[int] = (1, 4, 7, 8, 12, 16, 24, 32), reach: int = 1000, judge_bits: int = 400_000) -> Choice:
    """Dense and sparse families compete for the training stream; the smallest total bill wins."""
    from .infovol import choose_clock, society_code

    x = bits[:judge_bits]
    n, ph, _ = choose_clock(x)
    options = []
    for m, p in {(n, ph), (8, 0), (16, 0), (24, 0)}:
        for d in (1, 2, 3, 4, 5, 6):
            if m * d <= 64:
                bill = float(society_code(x, m, p, d)[0].sum()) + integer_price_bits(m) + math.log2(m) + integer_price_bits(d)
                options.append(Choice("dense look-back", m, bill, lambda b, until=None, m=m, p=p, d=d: society_code(b, m, p, d, learn_until=until)[0]))
    net, _ = choose_sparse_net(x, sizes)
    for far in (0, reach):
        q = grow_net(x, net.n, reach=far) if far else net
        options.append(Choice("sparse net, far look-back" if far else "sparse net", q.n, q.price + float(q.code(x).sum()), lambda b, until=None, q=q: q.code(b, until), q))
    table = {}
    for o in options:
        table[o.family] = min(table.get(o.family, 1e99), o.bill)
    best = min(options, key=lambda o: o.bill)
    best.table = table
    return best
