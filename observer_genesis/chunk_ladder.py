"""Bits -> letters -> words, each cut chosen by the exact information volume.

Level 1, fixed clock: a chunk ends after n bits (infovol.choose_chunking).
Level 2, event clock: a chunk ends when an end mark appears. Which letters are end marks is not
    given; a mark is added only if the total bill falls:
        bill = volume code of the words (simplex over the words seen)
             + volume code of the letters needed to spell each new word once
             + price of naming the marks.
    The letters that spell the new words form a stream of their own, so the same question is asked
    of it again. That is how lines, then words, then letters come out of one rule.
Prediction: one society looks back by letters and one by the chunks of each level found. Each
society is summed exactly, then they are pooled (pooling weights learned from coding cost).
"""

from __future__ import annotations

import ctypes as ct
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .infovol import _lib, _ptr, exact_bits_from_counts, integer_price_bits

_M1, _M2 = np.uint64(0xFF51AFD7ED558CCD), np.uint64(0xC4CEB9FE1A85EC53)


def _mix(h: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorised 64-bit hash step."""
    with np.errstate(over="ignore"):
        x = (h ^ (v + np.uint64(0x9E3779B97F4A7C15))) * _M1
        x ^= x >> np.uint64(29)
        x = x * _M2
        return x ^ (x >> np.uint64(32))


def split_words(v: np.ndarray, marks: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """(start, end) of each event-clock chunk; a chunk includes its end mark."""
    ends = np.flatnonzero(np.isin(v, list(marks))) + 1
    if len(v) and (len(ends) == 0 or ends[-1] != len(v)):
        ends = np.r_[ends, len(v)]
    return np.r_[0, ends[:-1]].astype(np.int64), ends.astype(np.int64)


def _prefix_hash(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rolling hash so that every word gets an id without a Python loop."""
    P = np.uint64(0x100000001B3)
    with np.errstate(over="ignore"):
        pw = np.cumprod(np.r_[np.uint64(1), np.full(len(v), P)], dtype=np.uint64)
        # H[i] = sum_{j<i} v[j] * P^j ; compare words after shifting to a common power
        H = np.r_[np.uint64(0), np.cumsum((v.astype(np.uint64) + np.uint64(1)) * pw[:-1], dtype=np.uint64)]
    return H, pw


def words_bill(v: np.ndarray, marks: Sequence[int], alphabet: int) -> float:
    """Total bill for the event clock with these marks (no marks = plain letters)."""
    if not len(marks):
        return exact_bits_from_counts(np.unique(v, return_counts=True)[1], alphabet)
    s, e = split_words(v, marks)
    H, pw = _prefix_hash(v)
    with np.errstate(over="ignore"):
        ids = (H[e] - H[s]) * pw[len(v) - s]
    _, first, cnt = np.unique(ids, return_index=True, return_counts=True)
    ln = (e - s)[first]
    pos = np.repeat(s[first] - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(int(ln.sum()))
    spell = exact_bits_from_counts(np.unique(v[pos], return_counts=True)[1], alphabet)
    return exact_bits_from_counts(cnt, len(cnt)) + spell + len(marks) * math.log2(alphabet) + integer_price_bits(len(marks) + 1)


def discover_end_marks(v: np.ndarray, max_marks: int = 12) -> Tuple[List[int], List[float]]:
    """Greedy: keep adding the letter that lowers the bill most; stop when none does."""
    letters = np.unique(v)
    marks: List[int] = []
    trace = [words_bill(v, marks, len(letters))]
    while len(marks) < max_marks:
        opts = [(words_bill(v, marks + [int(a)], len(letters)), int(a)) for a in letters if int(a) not in marks]
        if not opts or min(opts)[0] >= trace[-1]:
            break
        b, a = min(opts)
        marks.append(a)
        trace.append(b)
    return marks, trace


def spelled_once(v: np.ndarray, marks: Sequence[int]) -> np.ndarray:
    """The letters of every distinct word, in order of first appearance."""
    s, e = split_words(v, marks)
    H, pw = _prefix_hash(v)
    with np.errstate(over="ignore"):
        ids = (H[e] - H[s]) * pw[len(v) - s]
    first = np.sort(np.unique(ids, return_index=True)[1])
    ln = (e - s)[first]
    return v[np.repeat(s[first] - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(int(ln.sum()))]


@dataclass(frozen=True)
class Level:
    marks: Tuple[int, ...]
    letters_in: int          # length of the stream cut at this level
    bill_uncut: float        # its bill as plain letters
    bill_cut: float


def discover_ladder(v: np.ndarray, max_levels: int = 4) -> List[Level]:
    """Repeat: find end marks, keep one copy of each new chunk, look inside those."""
    out: List[Level] = []
    while len(out) < max_levels and len(v) > 1:
        marks, trace = discover_end_marks(v)
        if not marks:
            break
        out.append(Level(tuple(marks), len(v), trace[0], trace[-1]))
        nxt = spelled_once(v, marks)
        if len(nxt) >= len(v):
            break
        v = nxt
    return out


def look_back_keys(v: np.ndarray, levels: Sequence[Sequence[int]], depth: int) -> np.ndarray:
    """Keys (chunks x (1 + levels) x depth) built only from chunks strictly before each position.

    Society 0 looks back letter by letter. Society m >= 1 sees the current chunk of level m so far,
    then the whole chunks before it.
    """
    N = len(v)
    u = v.astype(np.uint64) + np.uint64(1)
    one = np.uint64(1)
    out = np.zeros((N, 1 + len(levels), depth), dtype=np.uint64)
    h = np.full(N, 7, dtype=np.uint64)
    for k in range(1, depth + 1):
        prev = np.zeros(N, dtype=np.uint64)
        prev[k:] = u[:-k]
        h = _mix(h, prev)
        out[:, 0, k - 1] = h | one
    H, pw = _prefix_hash(v)
    for m, marks in enumerate(levels, start=1):
        s, e = split_words(v, marks)
        wid = np.repeat(np.arange(len(s)), e - s)
        with np.errstate(over="ignore"):
            full = (H[e] - H[s]) * pw[N - s]
            sofar = (H[np.arange(N)] - H[s[wid]]) * pw[N - s[wid]]
        h = _mix(np.full(N, 11, dtype=np.uint64), sofar)
        out[:, m, 0] = h | one
        for k in range(1, min(depth, 5)):       # up to four whole chunks back
            prev = np.zeros(N, dtype=np.uint64)
            good = wid >= k
            prev[good] = full[wid[good] - k]
            h = _mix(h, prev)
            out[:, m, k] = h | one
    return out


def pooled_code(
    v: np.ndarray, n: int, keys: np.ndarray, learn_chunks: Optional[int] = None, lr: float = 0.02, silent: bool = True
) -> Tuple[np.ndarray, int, np.ndarray]:
    """Per-bit cost of the pooled societies, contexts stored, and final pooling weights."""
    N, T, D = keys.shape
    b = ((v[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.uint8).ravel()
    out, w = np.zeros(N * n), np.zeros(T)
    f = _lib().pooled_society_bits
    f.argtypes = [ct.POINTER(ct.c_uint8), ct.c_int64, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_uint64),
                  ct.c_int, ct.c_double, ct.c_int64, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)]
    f.restype = ct.c_int64
    k = np.ascontiguousarray(keys)
    used = f(_ptr(b, ct.c_uint8), N, n, T, D, _ptr(k, ct.c_uint64), int(silent), lr,
             N if learn_chunks is None else learn_chunks, _ptr(out, ct.c_double), _ptr(w, ct.c_double))
    if used < 0:
        raise RuntimeError("pooled kernel failed")
    return out, int(used), w
