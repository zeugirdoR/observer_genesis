"""Diagnostic Bitstream Ladder for Observer Genesis Experiments.

Spans null anti-hallucination controls, elementary stochastic processes,
non-Markovian hidden-state processes (Even Process, Golden Mean), 1D cellular
automata (Rule 90, Rule 110, Rule 30), serialized 2D & 3D spatial fields
with hidden strides, and non-stationary regime-shifting streams.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class BitstreamSpec:
    name: str
    category: str
    description: str
    bits: np.ndarray  # uint8 array of 0/1
    true_entropy_rate: float  # theoretical asymptotic bits/bit (or -1 if unknown)
    true_spatial_dim: int  # 0 for coin, 1 for 1D/Markov/CA-local, 2 for 2D grid, 3 for 3D lattice
    true_strides: Tuple[int, ...] = ()


def make_fair_coin(n: int = 4000, seed: int = 42) -> BitstreamSpec:
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=n, dtype=np.uint8)
    return BitstreamSpec(
        name="FairCoin_Null",
        category="null_control",
        description="i.i.d. Bernoulli(0.5) — honest observer must stop at M_0 (d=1)",
        bits=bits,
        true_entropy_rate=1.0,
        true_spatial_dim=0,
    )


def make_biased_coin(n: int = 4000, p: float = 0.80, seed: int = 42) -> BitstreamSpec:
    rng = np.random.default_rng(seed)
    bits = (rng.random(n) < p).astype(np.uint8)
    h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return BitstreamSpec(
        name="BiasedCoin_0.80",
        category="elementary",
        description="i.i.d. Bernoulli(0.80) — 1-state Hellinger coin at phi=arcsin(sqrt(0.8))",
        bits=bits,
        true_entropy_rate=float(h),
        true_spatial_dim=0,
    )


def make_markov1(n: int = 4000, p01: float = 0.85, p10: float = 0.85, seed: int = 42) -> BitstreamSpec:
    rng = np.random.default_rng(seed)
    bits = np.zeros(n, dtype=np.uint8)
    bits[0] = rng.integers(0, 2)
    for t in range(1, n):
        if bits[t - 1] == 0:
            bits[t] = 1 if rng.random() < p01 else 0
        else:
            bits[t] = 0 if rng.random() < p10 else 1
    h = -(p01 * np.log2(p01) + (1 - p01) * np.log2(1 - p01))
    return BitstreamSpec(
        name="Markov1_Alt",
        category="elementary",
        description="Order-1 anti-persistent Markov chain (lag 1, 2 causal states)",
        bits=bits,
        true_entropy_rate=float(h),
        true_spatial_dim=1,
        true_strides=(1,),
    )


def make_golden_mean(n: int = 4000, seed: int = 42) -> BitstreamSpec:
    """Golden Mean Process: no two consecutive 0s (after 0 -> always 1; after 1 -> 50/50)."""
    rng = np.random.default_rng(seed)
    bits = np.zeros(n, dtype=np.uint8)
    bits[0] = 1
    for t in range(1, n):
        if bits[t - 1] == 0:
            bits[t] = 1
        else:
            bits[t] = rng.integers(0, 2)
    # Stationary probs: P(1) = 2/3, P(0) = 1/3 -> entropy rate = 2/3 * 1 + 1/3 * 0 = 2/3
    return BitstreamSpec(
        name="GoldenMean",
        category="causal_state",
        description="Golden Mean process: no '00' allowed (order-1 subshift, h = 2/3 bit)",
        bits=bits,
        true_entropy_rate=2.0 / 3.0,
        true_spatial_dim=1,
        true_strides=(1,),
    )


def make_even_process(n: int = 4000, seed: int = 42) -> BitstreamSpec:
    """Crutchfield's Even Process: 1s occur only in even-length runs!

    NON-MARKOVIAN (infinite Markov order), yet has exactly 2 recurrent causal states:
        State A (even run of 1s): emits 0 -> A (p=0.5), emits 1 -> B (p=0.5)
        State B (odd run of 1s):  emits 1 -> A (p=1.0)
    Pure lag-tap models require infinite order; a 1-state-bit recurrent observer solves it exactly!
    """
    rng = np.random.default_rng(seed)
    bits = np.zeros(n, dtype=np.uint8)
    state = 0  # 0 = even (A), 1 = odd (B)
    for t in range(n):
        if state == 0:
            b = int(rng.integers(0, 2))
            bits[t] = b
            state = 1 if b == 1 else 0
        else:
            bits[t] = 1
            state = 0
    return BitstreamSpec(
        name="EvenProcess_NonMarkov",
        category="non_markovian",
        description="Even Process: infinite Markov order, 2 recurrent causal states (h = 2/3 bit)",
        bits=bits,
        true_entropy_rate=2.0 / 3.0,
        true_spatial_dim=1,
        true_strides=(1,),
    )


def make_ca_1d(rule: int, width: int = 11, n: int = 4000, noise: float = 0.02, seed: int = 42) -> BitstreamSpec:
    """Helically serialized 1D Cellular Automaton of hidden width W (-> raw 1D bitstring).

    Shift-invariant helical CA: each bit b_t depends strictly on {b_{t-W-1}, b_{t-W}, b_{t-W+1}}
    (exact Wolfram rule applied to the 3-cell causal neighborhood with optional flip noise).
    """
    rng = np.random.default_rng(seed)
    burn = width * 10
    total = n + width + 2 + burn
    bits = np.zeros(total, dtype=np.uint8)
    bits[: width + 2] = rng.integers(0, 2, size=width + 2, dtype=np.uint8)
    for t in range(width + 2, total):
        left = int(bits[t - width - 1])
        mid = int(bits[t - width])
        right = int(bits[t - width + 1])
        idx = (left << 2) | (mid << 1) | right
        val = (rule >> idx) & 1
        if noise > 0.0 and rng.random() < noise:
            val ^= 1
        bits[t] = val
    out = bits[width + 2 + burn :].copy()
    h = 0.0 if noise == 0.0 else float(-(noise * np.log2(noise) + (1 - noise) * np.log2(1 - noise)))
    return BitstreamSpec(
        name=f"CA_Rule{rule}_W{width}",
        category="cellular_automaton",
        description=f"Serialized 1D CA Rule {rule} (hidden width W={width}, noise={noise})",
        bits=out,
        true_entropy_rate=h,
        true_spatial_dim=2,  # 1 spatial + 1 CA time serialized into 1D
        true_strides=(width - 1, width, width + 1),
    )


def make_rule30_null(n: int = 4000, seed: int = 42) -> BitstreamSpec:
    """Center column of Wolfram Rule 30 (width=101) — cryptographic-grade pseudo-random control."""
    rng = np.random.default_rng(seed)
    width = 101
    row = np.zeros(width, dtype=np.uint8)
    row[width // 2] = 1
    row[rng.integers(0, width, size=5)] ^= 1
    out = np.zeros(n, dtype=np.uint8)
    for t in range(n + 200):
        if t >= 200:
            out[t - 200] = row[width // 2]
        left = np.roll(row, 1)
        right = np.roll(row, -1)
        row = left ^ (row | right)
    return BitstreamSpec(
        name="Rule30_CenterCol_Null",
        category="null_control",
        description="Center column of Rule 30 — chaotic PRNG control (must not hallucinate)",
        bits=out,
        true_entropy_rate=1.0,
        true_spatial_dim=0,
    )


def make_spatial_lattice_2d(
    width: int = 7,
    n: int = 4000,
    p_agree: float = 0.90,
    seed: int = 42,
) -> BitstreamSpec:
    """Serialized 2D causal stochastic lattice (hidden stride W):

    b_t = XOR(b_{t-1}, b_{t-W}) with probability p_agree (2D parity/Ising-like causal field).
    A blind observer must discover BOTH spatial lags {1, W} AND their XOR coupling!
    """
    rng = np.random.default_rng(seed)
    bits = np.zeros(n + width, dtype=np.uint8)
    bits[:width] = rng.integers(0, 2, size=width, dtype=np.uint8)
    for t in range(width, n + width):
        pred = bits[t - 1] ^ bits[t - width]
        bits[t] = pred if rng.random() < p_agree else (pred ^ 1)
    h = -(p_agree * np.log2(p_agree) + (1 - p_agree) * np.log2(1 - p_agree))
    return BitstreamSpec(
        name=f"Spatial2D_W{width}",
        category="spatial_2d",
        description=f"Serialized 2D causal parity field with hidden lags {{1, {width}}} (2D space)",
        bits=bits[width:].copy(),
        true_entropy_rate=float(h),
        true_spatial_dim=2,
        true_strides=(1, width),
    )


def make_spatial_lattice_3d(
    w1: int = 4,
    w2: int = 4,
    n: int = 6000,
    p_agree: float = 0.92,
    mode: str = "majority",
    seed: int = 42,
) -> BitstreamSpec:
    """Serialized 3D causal stochastic lattice with hidden strides {1, w1, w1*w2}.

    Every bit b_t depends on its 3 orthogonal causal spatial neighbors:
        x-neighbor: b_{t - 1}
        y-neighbor: b_{t - w1}
        z-neighbor: b_{t - w1*w2}
    Mode 'majority': ferromagnetic 3D directed Ising (b_t = MAJ(x, y, z) w.p. p_agree,
      with mild symmetry-breaking flip when all three agree, or pure noisy majority).
    Mode 'xor3': 3D linear parity field b_t = x ^ y ^ z w.p. p_agree (harder: EVERY 1-lag
      and 2-lag marginal has ZERO correlation — pure 3-body XOR barrier!).
    Mode 'ising3d': soft ferromagnetic logistic P(b_t=1) = sigmoid(J * (s_x + s_y + s_z))
      where s in {-1, +1} — EVERY single lag {1, w1, w1*w2} carries partial pairwise signal
      so competing observers can discover x, y, z separately and Meta-Simmy recombines them!
    """
    rng = np.random.default_rng(seed)
    s1, s2, s3 = 1, w1, w1 * w2
    burn = 200
    total = n + s3 + burn
    bits = np.zeros(total, dtype=np.uint8)
    bits[:s3] = rng.integers(0, 2, size=s3, dtype=np.uint8)

    if mode == "ising3d":
        # J chosen so all-agree gives ~0.94, 2-vs-1 gives ~0.72 -> genuine 3D coupling
        J = 0.92
        for t in range(s3, total):
            sx = 2 * int(bits[t - s1]) - 1
            sy = 2 * int(bits[t - s2]) - 1
            sz = 2 * int(bits[t - s3]) - 1
            prob1 = 1.0 / (1.0 + np.exp(-J * (sx + sy + sz)))
            bits[t] = 1 if rng.random() < prob1 else 0
        # Estimate empirical conditional entropy rate
        out = bits[s3 + burn :].copy()
        # Approximate theoretical entropy rate via conditional probabilities
        h = 0.62  # approximate reference
        desc = f"Serialized 3D directed Ising field with hidden strides {{{s1}, {s2}, {s3}}}"
        name = f"Spatial3D_Ising_{w1}x{w2}"
    elif mode == "xor3":
        for t in range(s3, total):
            pred = bits[t - s1] ^ bits[t - s2] ^ bits[t - s3]
            bits[t] = pred if rng.random() < p_agree else (pred ^ 1)
        out = bits[s3 + burn :].copy()
        h = float(-(p_agree * np.log2(p_agree) + (1 - p_agree) * np.log2(1 - p_agree)))
        desc = f"Serialized 3D XOR parity field with hidden strides {{{s1}, {s2}, {s3}}} (3-body barrier)"
        name = f"Spatial3D_XOR3_{w1}x{w2}"
    else:
        # Majority with mild anti-ferromagnetic balance so chain doesn't freeze to all-0/all-1:
        # b_t = 1 - MAJ(x, y, z) w.p. p_agree (frustrated 3D anti-ferromagnetic majority!)
        # Every single neighbor has negative correlation, all 3 needed for exact prediction!
        for t in range(s3, total):
            s = int(bits[t - s1]) + int(bits[t - s2]) + int(bits[t - s3])
            pred = 0 if s >= 2 else 1
            bits[t] = pred if rng.random() < p_agree else (pred ^ 1)
        out = bits[s3 + burn :].copy()
        h = float(-(p_agree * np.log2(p_agree) + (1 - p_agree) * np.log2(1 - p_agree)))
        desc = f"Serialized 3D anti-ferro majority field with hidden strides {{{s1}, {s2}, {s3}}}"
        name = f"Spatial3D_AntiMaj_{w1}x{w2}"

    return BitstreamSpec(
        name=name,
        category="spatial_3d",
        description=desc,
        bits=out,
        true_entropy_rate=h,
        true_spatial_dim=3,
        true_strides=(s1, s2, s3),
    )


def make_regime_shift(n: int = 4000, seed: int = 42) -> BitstreamSpec:
    """Non-stationary bitstream: first half biased coin (0.8), second half alternating Markov."""
    n1 = n // 2
    n2 = n - n1
    b1 = make_biased_coin(n1, p=0.80, seed=seed).bits
    b2 = make_markov1(n2, p01=0.88, p10=0.88, seed=seed + 1).bits
    bits = np.concatenate([b1, b2])
    return BitstreamSpec(
        name="RegimeShift_CoinToMarkov",
        category="non_stationary",
        description="Non-stationary phase shift at t=N/2: BiasedCoin(0.8) -> Markov1(0.88)",
        bits=bits,
        true_entropy_rate=0.625,
        true_spatial_dim=1,
        true_strides=(1,),
    )


def build_diagnostic_ladder(n: int = 4000, seed: int = 42) -> Dict[str, BitstreamSpec]:
    """Return the standard 9-world diagnostic ladder for controlled ablations."""
    specs = [
        make_fair_coin(n=n, seed=seed),
        make_rule30_null(n=n, seed=seed),
        make_biased_coin(n=n, p=0.80, seed=seed),
        make_markov1(n=n, p01=0.85, p10=0.85, seed=seed),
        make_even_process(n=n, seed=seed),
        make_ca_1d(rule=90, width=11, n=n, noise=0.03, seed=seed),
        make_spatial_lattice_2d(width=7, n=n, p_agree=0.90, seed=seed),
        make_spatial_lattice_3d(w1=4, w2=4, n=max(n, 5000), p_agree=0.92, mode="majority", seed=seed),
        make_spatial_lattice_3d(w1=4, w2=4, n=max(n, 5000), p_agree=0.92, mode="xor3", seed=seed),
    ]
    return {s.name: s for s in specs}
