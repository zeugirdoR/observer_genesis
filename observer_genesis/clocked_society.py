"""Evolving society whose agents carry a clock.

An agent is (n, phase, look-backs, rule):
  n, phase    how the stream is cut into chunks and where the first whole chunk starts
  look-backs  which earlier chunks it consults (none = chunks are independent)
  rule        how it combines them: "each" (keep them separate), "xor", or "sum" modulo 2^n
For every situation it can meet, its odds are a point on the simplex with 2^n outcomes, integrated
uniformly in information volume. Its bill is that exact integral plus the price of its description.
With n = 1 these are the look-back agents of Phase 1, so the vacuum coin and all earlier
table agents stay in the race.

Evolution follows the repo's postulates: families x replicas, plausibility [1 - dE/H]_+^2 with exact
extinction, borrowing between agents, and the clue "given what A already sees, what is still
unexplained?". The clue is asked of the volume bill itself, so it works for any rule.

Each family keeps one clock size. A half-right clock improves early and would otherwise crowd out
the right one; this way clocks compete only through their final bills, i.e. through volume.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import gammaln

from .infovol import LN2, _G_HALF, chunk_values, integer_price_bits, log2_volume

RULES = ("each", "xor", "sum")


@dataclass(frozen=True)
class ClockedAgent:
    n: int = 1
    phase: int = 0
    lags: Tuple[int, ...] = ()
    rule: str = "each"

    def price_bits(self) -> float:
        p = integer_price_bits(self.n) + math.log2(self.n) + integer_price_bits(len(self.lags) + 1)
        p += sum(integer_price_bits(l) for l in self.lags)
        return p + (math.log2(len(RULES)) if len(self.lags) > 1 else 0.0)

    def contexts(self, v: np.ndarray) -> np.ndarray:
        """Situation number of every chunk (a missing look-back is its own situation)."""
        K, N = 1 << self.n, len(v)
        if not self.lags:
            return np.zeros(N, dtype=np.int64)
        cols = []
        for l in self.lags:
            c = np.full(N, K, dtype=np.int64)
            if l < N:
                c[l:] = v[:-l]
            cols.append(c)
        if self.rule == "each" or len(cols) == 1:
            ctx = np.zeros(N, dtype=np.int64)
            for c in cols:
                ctx = ctx * (K + 1) + c
            return ctx
        missing = np.any([c == K for c in cols], axis=0)
        ctx = cols[0].copy()
        for c in cols[1:]:
            ctx = (ctx ^ c) if self.rule == "xor" else (ctx + c)
        ctx &= K - 1
        ctx[missing] = K
        return ctx

    def describe(self) -> str:
        if self == ClockedAgent():
            return "coin"
        what = f"chunks of {self.n}" + (f" starting at {self.phase}" if self.phase else "")
        return what + (f", {self.rule} of {list(self.lags)} back" if self.lags else ", independent")


class Fitted:
    """An agent with its counts on a training stream."""

    def __init__(self, agent: ClockedAgent, bits: np.ndarray, judge: str = "exact"):
        self.agent = agent
        K = 1 << agent.n
        v = chunk_values(bits, agent.n, agent.phase)
        ctx = agent.contexts(v)
        key = ctx * K + v
        size = (int(ctx.max(initial=0)) + 1) * K
        if size <= 1 << 16:
            c = np.bincount(key, minlength=size).reshape(-1, K)
            tot = c.sum(1)
            cells = c[c > 0].astype(np.float64)
            tot = tot[tot > 0].astype(np.float64)
        else:
            cells = np.unique(key, return_counts=True)[1].astype(np.float64)
            tot = np.unique(ctx, return_counts=True)[1].astype(np.float64)
        outside = len(bits) - len(v) * agent.n
        if judge == "exact":
            k = 0.5 * K
            data = (gammaln(tot + k) - gammaln(k)).sum() - (gammaln(cells + 0.5) - _G_HALF).sum()
            data = float(data / LN2)
        else:  # comparison only
            fit = float((tot * np.log2(tot)).sum() - (cells * np.log2(cells)).sum())
            pen = {"bic": 0.5 * math.log2(max(len(v), 2)), "aic": 1 / LN2}[judge]
            data = fit + len(tot) * (K - 1) * pen
        self.data_bits = data + outside
        self.bill = self.data_bits + agent.price_bits()
        self._train = (key, ctx)

    def heldout_bits_per_bit(self, train: np.ndarray, test: np.ndarray) -> float:
        """Frozen prediction of the test part, continuing the stream where training stopped."""
        a, K = self.agent, 1 << self.agent.n
        x = np.concatenate([train, test])
        v = chunk_values(x, a.n, a.phase)
        ctx = a.contexts(v)
        key = ctx * K + v
        starts = a.phase + np.arange(len(v)) * a.n
        seen = starts + a.n <= len(train)
        new = starts >= len(train)
        uk, ck = np.unique(key[seen], return_counts=True)
        uc, cc = np.unique(ctx[seen], return_counts=True)

        def look(u, c, q):
            i = np.minimum(np.searchsorted(u, q), len(u) - 1)
            return np.where(u[i] == q, c[i], 0)

        p = (look(uk, ck, key[new]) + 0.5) / (look(uc, cc, ctx[new]) + 0.5 * K)
        return float(-np.log2(p).sum() / (new.sum() * a.n))


def write_stream(agent: ClockedAgent, train: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """The agent as author: a new stream drawn from its own theory."""
    K = 1 << agent.n
    v = chunk_values(train, agent.n, agent.phase)
    ctx = agent.contexts(v)
    table: Dict[int, np.ndarray] = {}
    for c in np.unique(ctx):
        table[int(c)] = np.bincount(v[ctx == c], minlength=K) + 0.5
    need = max(agent.lags, default=0) + 1
    seq = list(v[-need:])
    for _ in range(length // agent.n + 1):
        seq.append(0)
        c = int(agent.contexts(np.asarray(seq[-need - 1 :], dtype=np.int64))[-1])
        w = table.get(c, np.full(K, 0.5))
        seq[-1] = int(rng.choice(K, p=w / w.sum()))
    s = np.asarray(seq[need:], dtype=np.int64)
    return ((s[:, None] >> np.arange(agent.n - 1, -1, -1)) & 1).astype(np.uint8).ravel()[:length]


@dataclass
class SocietyConfig:
    max_n: int = 12            # one family per clock size 1..max_n
    replicas: int = 4
    rounds: int = 12
    sweeps: int = 18
    max_lag: int = 32          # in chunks
    max_lags: int = 4
    base_horizon: float = 32.0
    horizon_step: float = 1.85
    clue: bool = True
    probes: int = 6            # extra random look-back pairs each family questions per round
    borrow: bool = True
    clock: bool = True         # False: a single clock size, n = 1, with the same total effort
    judge: str = "exact"
    seed: int = 0


@dataclass
class SocietyResult:
    best: ClockedAgent
    bill: float
    coin_bill: float
    heldout: float
    history: List[Tuple[int, float, str]] = field(default_factory=list)
    evaluations: int = 0


def evolve(train: np.ndarray, test: np.ndarray, cfg: SocietyConfig = SocietyConfig()) -> SocietyResult:
    rng = np.random.default_rng(cfg.seed)
    cache: Dict[ClockedAgent, float] = {}

    def bill(a: ClockedAgent) -> float:
        if a not in cache:
            cache[a] = Fitted(a, train, cfg.judge).bill
        return cache[a]

    def tidy(n: int, phase: int, lags: Sequence[int], rule: str) -> ClockedAgent:
        ls = tuple(sorted({int(l) for l in lags if 1 <= l <= cfg.max_lag}))[: cfg.max_lags]
        return ClockedAgent(n, int(phase) % n, ls, rule if len(ls) > 1 else "each")

    def new_lag() -> int:
        return int(rng.geometric(0.25)) if rng.random() < 0.35 else int(rng.integers(1, cfg.max_lag + 1))

    def vary(a: ClockedAgent, others: List[ClockedAgent], clues: List[ClockedAgent]) -> ClockedAgent:
        moves = ["add", "drop", "swap", "rule"] + (["phase"] if a.n > 1 else [])
        if cfg.borrow and others:
            moves += ["borrow"] * 2
        if clues:
            moves += ["clue"] * 2
        m = moves[int(rng.integers(len(moves)))]
        n, ph, ls, rule = a.n, a.phase, list(a.lags), a.rule
        if m == "add":
            ls.append(new_lag())
        elif m == "drop" and ls:
            ls.pop(int(rng.integers(len(ls))))
        elif m == "swap" and ls:
            ls[int(rng.integers(len(ls)))] = new_lag()
        elif m == "rule":
            rule = RULES[int(rng.integers(len(RULES)))]
        elif m == "phase":
            ph = int(rng.integers(n))
        elif m == "borrow":
            o = others[int(rng.integers(len(others)))]
            theirs = [max(1, round(l * o.n / n)) for l in o.lags]   # same distance back, in my chunks
            ls = theirs if rng.random() < 0.3 else ls + theirs
            rule = (rule, o.rule)[int(rng.integers(2))]
        elif m == "clue":
            return clues[int(rng.integers(len(clues)))]
        return tidy(n, ph, ls, rule)

    def weight(e: float, floor: float, h: float) -> float:
        return max(0.0, 1.0 - (e - floor) / h) ** 2

    coin = ClockedAgent()
    sizes = list(range(1, cfg.max_n + 1)) if cfg.clock else [1] * cfg.max_n
    pop = [[ClockedAgent(n) for _ in range(cfg.replicas)] for n in sizes]
    H = [cfg.base_horizon * cfg.horizon_step ** r for r in range(cfg.replicas)]
    best = min((a for fam in pop for a in fam), key=bill)
    hist: List[Tuple[int, float, str]] = []
    for rd in range(cfg.rounds):
        leaders = [min(fam, key=bill) for fam in pop]
        # plausibility of each family among families decides whose ideas are borrowed
        top = min(bill(a) for a in leaders)
        span = max(25.0, 0.05 * bill(coin))
        credible = [a for a in leaders if weight(bill(a), top, span) > 0 and a.lags]
        for f, fam in enumerate(pop):
            n = sizes[f]
            floor = bill(leaders[f]) - 1.0
            clues = _clues(fam, n, train, cfg, rng, tidy, new_lag) if cfg.clue else []
            others = [a for a in credible if a != leaders[f]]
            for _ in range(cfg.sweeps):
                for r in range(cfg.replicas):
                    c = vary(fam[r], others, clues)
                    w0, w1 = weight(bill(fam[r]), floor, H[r]), weight(bill(c), floor, H[r])
                    if (w1 > 0 and (w1 >= w0 or rng.random() < w1 / w0)) or (w0 == 0 and bill(c) < bill(fam[r])):
                        fam[r] = c
                        if bill(c) < bill(best):
                            best = c
                for r in range(cfg.replicas - 1):
                    if bill(fam[r + 1]) < bill(fam[r]):
                        fam[r], fam[r + 1] = fam[r + 1], fam[r]
        hist.append((rd + 1, bill(best), best.describe()))
    fit = Fitted(best, train, "exact")
    return SocietyResult(best, bill(best), bill(coin), fit.heldout_bits_per_bit(train, test), hist, len(cache))


def _clues(fam, n, train, cfg, rng, tidy, new_lag) -> List[ClockedAgent]:
    """For each agent (and a few random probes): the look-back that best explains what it still misses."""
    asked, out = set(), []
    pool = list(dict.fromkeys(fam)) + [
        tidy(n, int(rng.integers(n)), (new_lag(), new_lag()), "each") for _ in range(cfg.probes)
    ]
    for a in pool:
        if (a.phase, a.lags) in asked or len(a.lags) >= 3 or n * (len(a.lags) + 2) > 14:
            continue
        asked.add((a.phase, a.lags))
        # contexts and chunks once; then only the added look-back changes
        table = replace(a, rule="each")
        base = Fitted(table, train, cfg.judge).data_bits
        opts = [tidy(n, a.phase, a.lags + (l,), "each") for l in range(1, cfg.max_lag + 1) if l not in a.lags]
        g, c = min(((Fitted(o, train, cfg.judge).data_bits, o) for o in opts), key=lambda t: t[0])
        if g < base:
            out.append((g, c))
    out.sort(key=lambda t: t[0])
    return [c for _, c in out[:3]]
