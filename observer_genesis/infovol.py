"""Information volume as the judge of how a bit stream is cut into chunks.

Follows C. C. Rodriguez, "The ABC of Model Selection: AIC, BIC and the New CIC" (2005).
A chunk of n bits with nothing assumed about its inside is the complete bitnet on n bits,
i.e. the simplex with K = 2^n outcomes. In the Hellinger/Fisher metric that is the positive
part of a sphere of radius 2, with k = K/2:

    d = K - 1,    V = pi^k / (k-1)!,    R = d(d-1)/4.

Choosing a point uniformly in volume and then the data gives a closed form, so nothing has
to be approximated:

    P(x | n) = (1/V) * integral p_theta(x) dV
             = Gamma(k)/Gamma(N+k) * prod_v Gamma(c_v + 1/2)/Gamma(1/2).

CIC is the large-N expansion of -log P. `exact_bits` is -log2 P itself. AIC, BIC and CIC are
kept for comparison only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import gammaln

LN2 = math.log(2.0)
LN_PI = math.log(math.pi)
_G_HALF = 0.5 * LN_PI  # ln Gamma(1/2)


def log2_volume(n_bits: int) -> float:
    """log2 of the information volume of the complete bitnet on n bits."""
    k = 2.0 ** (n_bits - 1)
    return float((k * LN_PI - gammaln(k)) / LN2)


def integer_price_bits(j: int) -> float:
    """Price of naming a positive integer (same universal code the bit agents pay)."""
    if j <= 1:
        return 1.5
    lg = math.log2(float(j))
    return 1.5 + lg + 2.0 * math.log2(max(lg, 1.0) + 1.0)


def chunk_values(bits: np.ndarray, n: int, phase: int = 0) -> np.ndarray:
    """Read bits[phase:] as consecutive n-bit numbers (first bit = most significant)."""
    N = (len(bits) - phase) // n
    if N <= 0:
        return np.zeros(0, dtype=np.int64)
    w = 1 << np.arange(n - 1, -1, -1, dtype=np.int64)
    return bits[phase : phase + N * n].reshape(N, n).astype(np.int64) @ w


def exact_bits_from_counts(counts: np.ndarray, K: float) -> float:
    """-log2 of the volume-uniform integral for one simplex with K outcomes (zeros optional)."""
    c = counts[counts > 0].astype(np.float64)
    N, k = c.sum(), 0.5 * K
    return float((gammaln(N + k) - gammaln(k) - (gammaln(c + 0.5) - _G_HALF).sum()) / LN2)


@dataclass(frozen=True)
class ChunkScore:
    n: int
    phase: int
    exact: float      # -log2 P(x | n, phase), incl. 1 bit for each bit outside a whole chunk
    price: float      # naming n and the phase
    aic: float
    bic: float
    cic: float
    cic_no_curvature: float

    @property
    def total(self) -> float:
        return self.exact + self.price


def score_chunking(bits: np.ndarray, n: int, phase: int = 0) -> ChunkScore:
    v = chunk_values(bits, n, phase)
    N = max(len(v), 1)
    outside = float(len(bits) - len(v) * n)
    c = np.unique(v, return_counts=True)[1].astype(np.float64) if len(v) else np.zeros(0)
    K = 2.0 ** n
    d = K - 1.0
    fit = float(-(c * np.log2(c / N)).sum()) + outside
    three = fit + 0.5 * d * math.log2(N / (2 * math.pi)) + log2_volume(n)
    R = d * (d - 1.0) / 4.0
    return ChunkScore(
        n=n,
        phase=phase,
        exact=exact_bits_from_counts(c, K) + outside,
        price=integer_price_bits(n) + math.log2(n),
        aic=fit + d / LN2,
        bic=fit + 0.5 * d * math.log2(N),
        cic=three + math.pi * R / (N * math.log(K)) / LN2,
        cic_no_curvature=three,
    )


def choose_chunking(
    bits: np.ndarray, sizes: Iterable[int] = range(1, 21), search_phase: bool = True
) -> Tuple[ChunkScore, List[ChunkScore]]:
    """Cheapest (size, starting offset) by the exact volume integral plus the price of naming it."""
    table = [
        score_chunking(bits, n, ph) for n in sizes for ph in (range(n) if search_phase else (0,))
    ]
    return min(table, key=lambda s: s.total), table


# =============================================================================
# C KERNEL
# =============================================================================
_LIB = None


def _lib():
    """Compile once and load infovol_kernel.c."""
    global _LIB
    if _LIB is not None:
        return _LIB
    import ctypes as ct
    import os
    import subprocess
    from pathlib import Path

    here = Path(__file__).resolve().parent
    src, so = here / "infovol_kernel.c", here / "libinfovol_kernel.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        tmp = here / f"libinfovol_kernel.{os.getpid()}.so"  # atomic, so parallel runs are safe
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(src), "-o", str(tmp), "-lm"], check=True)
        os.replace(tmp, so)
    lib = ct.CDLL(str(so))
    u8, f8 = ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_double)
    lib.society_bits.argtypes = [u8, ct.c_int64, ct.c_int, ct.c_int, ct.c_int, ct.c_double, ct.c_int, ct.c_int64, f8]
    lib.society_bits.restype = ct.c_int64
    lib.segment_costs.argtypes = [u8, ct.c_int64, ct.c_int, ct.c_int, ct.c_int, f8]
    lib.segment_costs.restype = ct.c_int
    _LIB = lib
    return lib


def _ptr(a: np.ndarray, t):
    import ctypes as ct

    return a.ctypes.data_as(ct.POINTER(t))


def society_code(
    bits: np.ndarray,
    n: int,
    phase: int = 0,
    depth: int = 6,
    learn_until: Optional[int] = None,
    silent: bool = True,
    coin_mass: float = 0.5,
) -> Tuple[np.ndarray, int]:
    """Bits paid for each bit by the summed society of clocked look-back agents.

    Returns (per-bit cost, number of contexts stored). With learn_until = len(train), the rest is
    predicted by frozen agents that never learn from the test part.
    """
    import ctypes as ct

    b = np.ascontiguousarray(bits, dtype=np.uint8)
    out = np.zeros(len(b), dtype=np.float64)
    used = _lib().society_bits(
        _ptr(b, ct.c_uint8), len(b), n, phase, depth, coin_mass, int(silent),
        len(b) if learn_until is None else learn_until, _ptr(out, ct.c_double),
    )
    if used < 0:
        raise RuntimeError("society kernel failed")
    return out, int(used)


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    n: int
    bits: float


def segment_stream(
    bits: np.ndarray, sizes: Sequence[int] = tuple(range(1, 17)), block: int = 2048, max_blocks: int = 400
) -> List[Segment]:
    """Cheapest way to cut a stream into regimes, each with its own chunk size.

    Every regime pays its exact volume code, the price of naming its chunk size, and log2(#blocks)
    for saying where it starts. Exact dynamic programming over block boundaries.
    """
    import ctypes as ct

    b = np.ascontiguousarray(bits, dtype=np.uint8)
    nb = len(b) // block
    best = np.full((nb, nb), np.inf)
    arg = np.zeros((nb, nb), dtype=np.int64)
    for n in sizes:
        cost = np.full((nb, nb), np.inf)
        if _lib().segment_costs(_ptr(b, ct.c_uint8), len(b), n, block, max_blocks, _ptr(cost, ct.c_double)):
            raise RuntimeError("segment kernel failed")
        cost += integer_price_bits(n)
        better = cost < best
        best[better], arg[better] = cost[better], n
    where = math.log2(max(nb, 2))
    F, back = np.full(nb + 1, np.inf), np.zeros(nb + 1, dtype=np.int64)
    F[0] = 0.0
    for e in range(1, nb + 1):
        tot = F[:e] + best[:e, e - 1] + where
        back[e] = int(np.argmin(tot))
        F[e] = tot[back[e]]
    out, e = [], nb
    while e > 0:
        s = int(back[e])
        out.append(Segment(s * block, e * block, int(arg[s, e - 1]), float(best[s, e - 1])))
        e = s
    return out[::-1]


def choose_clock(
    bits: np.ndarray, sizes: Sequence[int] = tuple(range(1, 17)), look_back_bits: int = 48, judge_bits: int = 400_000
) -> Tuple[int, int, List[Tuple[int, int, float]]]:
    """Clock (n, phase) for agents that also look back.

    Independent chunks grow with the data (letter pairs eventually beat letters) because they have
    no other way to use what came before. So volume shortlists clocks on growing prefixes, and the
    summed society, look-backs included, gives each its exact bill. Returns the cheapest clock and
    the table of (n, phase, bill).
    """
    short = {(1, 0)}
    L = 1000
    while True:
        x = bits[: min(L, len(bits))]
        first, _ = choose_chunking(x, sizes, search_phase=False)
        ph = sorted((score_chunking(x, first.n, p) for p in range(first.n)), key=lambda s: s.total)
        short |= {(first.n, s.phase) for s in ph[:2]}
        if L >= len(bits):
            break
        L *= 4
    x = bits[:judge_bits]
    table = []
    for n, p in sorted(short):
        bill = society_code(x, n, p, max(1, round(look_back_bits / n)))[0].sum()
        table.append((n, p, float(bill) + integer_price_bits(n) + math.log2(n)))
    n, p, _ = min(table, key=lambda t: t[2])
    return n, p, table
