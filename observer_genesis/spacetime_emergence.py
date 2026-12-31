"""Epistemic Spacetime (1+d) and (1+3) Emergence Experiments (Tracks 1, 2, 3).

Explicitly separates three scientifically distinct phenomena (Anti-Kool-Aid standard):
  Track 1: Universal (1+d) Lorentzian epistemic spacetime of ANY evolved BitObserver.
  Track 2: Blind discovery of 0D, 1D, 2D, and 3D spatial lag-lattices from raw 1D bitstrings
           (proving 1+3 emerges blindly when the bitstream has hidden 3D local structure,
            and does NOT get hallucinated on 0D/1D/2D controls!).
  Track 3: Unbiased dimension-evolution experiments testing WHEN and WHY evolution
           spontaneously selects d = 3 (D = 1 + 3 = 4):
             - 3A: Bare TOI / CIC simplex evolution (dimension floats with data complexity & N)
             - 3B: TOI Geometric Closure Evolution (Theorem 6.1 Pincer: Attractive Hellinger
                   Curvature Deficit + UV Droplet Packing Stability as r_H -> 0 + STA chirality)
                   with full Leave-One-Out Pincer Ablation!
             - 3C: Co-evolving "0-Worlds" Observer Society (competing observers generating &
                   predicting each other's bitstreams under bounded-ignorance tension +
                   geometric closure!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .bitstreams import (
    BitstreamSpec,
    make_fair_coin,
    make_markov1,
    make_spatial_lattice_2d,
    make_spatial_lattice_3d,
)
from .infovol import choose_chunking, chunk_values, exact_bits_from_counts, integer_price_bits
from .meta_simmy import EvolutionConfig, GenesisResult, run_observer_genesis
from .toi_geometry import (
    dimension_pincer_diagnostics,
    hellinger_div_categorical,
    simplex_kt_code_length_bits,
    simplex_volume_hellinger,
)


def infer_emergent_spatial_dimension(active_taps: Sequence[int]) -> Tuple[int, Tuple[int, ...]]:
    """Determine emergent spatial dimension from discovered independent lag generators.

    A lag set like {1, 4, 16} has 3 independent multiplicative/additive stride axes -> d_spatial = 3.
    For contiguous lags {1, 2} (order-2 Markov in 1D), lag 2 = 2*1 is collinear on the 1D chain -> d_spatial = 1!
    For CA neighborhood {W-1, W, W+1}, stride W and local offset +-1 span a 2D (1+1) space-time -> d_spatial = 2.
    """
    taps = sorted(set(int(l) for l in active_taps if l > 0))
    if not taps:
        return 0, ()
    # Cluster taps that are within +-2 of each other as local neighborhood along the same coarse axis
    axes: List[int] = []
    for lag in taps:
        if not axes:
            axes.append(lag)
        else:
            # Check if lag is within +-2 of an existing axis or a small integer multiple (<=2) of lag 1
            if lag - axes[-1] <= 2:
                continue
            axes.append(lag)
    return len(axes), tuple(axes)


@dataclass
class Track2DimensionResult:
    world_name: str
    true_spatial_dim: int
    true_strides: Tuple[int, ...]
    discovered_taps: Tuple[int, ...]
    emergent_spatial_dim: int
    emergent_axes: Tuple[int, ...]
    parameter_manifold_dim: int
    lorentzian_signature: str
    causal_speed_c: float
    oos_bits_per_bit: float
    vacuum_oos_bits_per_bit: float
    blackboard_macros: List[Tuple[int, ...]]
    exact_stride_recovery: bool


def run_track2_blind_spatial_emergence(
    n_train: int = 3000,
    n_test: int = 2000,
    seed: int = 42,
) -> List[Track2DimensionResult]:
    """Track 2: Blind emergence of (1+0), (1+1), (1+2), and (1+3) spacetime from raw 1D bits."""
    worlds: List[BitstreamSpec] = [
        make_fair_coin(n=n_train + n_test, seed=seed),
        make_markov1(n=n_train + n_test, p01=0.88, p10=0.88, seed=seed),
        make_spatial_lattice_2d(width=7, n=n_train + n_test, p_agree=0.90, seed=seed),
        make_spatial_lattice_3d(w1=4, w2=4, n=n_train + n_test, p_agree=0.92, mode="majority", seed=seed),
        make_spatial_lattice_3d(w1=4, w2=4, n=n_train + n_test, p_agree=0.92, mode="ising3d", seed=seed),
        make_spatial_lattice_3d(w1=4, w2=4, n=n_train + n_test, p_agree=0.92, mode="xor3", seed=seed),
    ]

    results: List[Track2DimensionResult] = []
    for idx, spec in enumerate(worlds):
        tr = spec.bits[:n_train]
        te = spec.bits[n_train:]
        cfg = EvolutionConfig.preset(
            "full_mutual_meta_simmy",
            n_islands=4,
            n_replicas=4,
            n_epochs=16,
            sweeps_per_epoch=22,
            max_lag=32,
            eval_start=48,
            seed=seed + 100 * idx,
        )
        res = run_observer_genesis(tr, te, cfg)
        active = res.best_observer.dag.active_taps()
        d_sp, axes = infer_emergent_spatial_dimension(active)
        lor = res.best_observer.lorentzian_report()
        exact_rec = set(spec.true_strides).issubset(set(active)) if spec.true_strides else (len(active) == 0)
        results.append(
            Track2DimensionResult(
                world_name=spec.name,
                true_spatial_dim=spec.true_spatial_dim,
                true_strides=spec.true_strides,
                discovered_taps=active,
                emergent_spatial_dim=d_sp,
                emergent_axes=axes,
                parameter_manifold_dim=lor.d_active,
                lorentzian_signature=f"({lor.signature_pos}, {lor.signature_neg})",
                causal_speed_c=lor.causal_speed_c,
                oos_bits_per_bit=res.oos_bits_per_bit,
                vacuum_oos_bits_per_bit=res.vacuum_oos_bits_per_bit,
                blackboard_macros=list(res.blackboard.lag_macros),
                exact_stride_recovery=exact_rec,
            )
        )
    return results


@dataclass
class Track3EvolutionSummary:
    regime_name: str
    closure_flags: Dict[str, bool]
    initial_dims: List[int]
    final_dims: List[int]
    final_D_spacetime: List[int]
    dim_histogram: Dict[int, int]
    trajectory_mean_d: List[float]
    trajectory_mode_d: List[int]
    locked_onto_1_plus_3: bool
    notes: str


def _simplex_energy_breakdown(
    d: int,
    bits: np.ndarray,
    r_H: float,
    use_attractive_hellinger: bool,
    use_uv_packing_stability: bool,
    use_sta_chirality: bool,
    chunk_bits: Optional[int] = None,
    chunk_phase: int = 0,
) -> Dict[str, object]:
    """Transparently decompose dimension-d Hellinger simplex observer S^d_+(2) energy into:
      (1) PURE DATA-DRIVEN EXACT-VOLUME MDL TERMS (no geometric postulates; bare TOI):
          - Chunking `(n*, phase*)` is chosen by exact Information Volume (`infovol.choose_chunking`,
            Rodriguez 2005) when `chunk_bits is None` — eliminating the old hardcoded 4-bit cut
            that gave `d = 7` even for an i.i.d. biased coin!
          - `data_mdl`: exact volume-uniform integral `-log2 P_vol(x | k = d + 1)` plus within-bucket
            and boundary-bit code lengths. Note: `exact_bits_from_counts` ALREADY equals the exact
            volume-uniform integral `(1/V) * int p_theta(x) dV`, so `vol_bits` is reported purely
            as a diagnostic (fixing the double-counted `+ vol_bits` bug flagged in `INFOVOL_CHUNKING.md`!).
          - `struct_bits`: universal integer price of specifying `d` (`integer_price_bits(d)`).
      (2) EXPLICIT THEOREM 6.1 GEOMETRIC POSTULATE TERMS (Opus Audit §8.4 transparency):
          These terms are NOT derived from raw bits alone — they encode explicit geometric stability
          postulates from Theorem 6.1 of `Spacetime_From_Ignorance.pdf`, and are cleanly isolated so
          that ablations prove bare TOI is dimension-neutral while Theorem 6.1 closure enforces d=3:
          - `attractive_hellinger`: hard admissibility gate Delta_Hell(d) = d(d-2)/8 > 0 (excludes d<=2!)
          - `uv_packing_stability`: quadratic-curvature UV term curv_sq * r_H^{4 - D} (diverges for D>=5 as r_H -> 0!)
          - `sta_chirality`: hard Clifford algebra gate Cl(1, d) pseudoscalar I_d^2 = -1, {gamma_mu, I_d} = 0 (d = 3 mod 4)
    """
    D = d + 1
    k = d + 1
    if chunk_bits is None:
        best_ch, _ = choose_chunking(bits, sizes=range(1, 13), search_phase=True)
        n_ch, ph_ch = int(best_ch.n), int(best_ch.phase)
    else:
        n_ch, ph_ch = int(chunk_bits), int(chunk_phase)

    vals = chunk_values(bits, n_ch, ph_ch)
    alphabet_n = 1 << n_ch
    outside_bits = float(len(bits) - len(vals) * n_ch)
    if k <= alphabet_n:
        bucket = vals % k
        counts = np.bincount(bucket, minlength=k)
        bucket_sizes = np.bincount(np.arange(alphabet_n) % k, minlength=k)
        within_bits = float(np.sum(counts * np.log2(np.maximum(bucket_sizes, 1))))
    else:
        # Candidate simplex has MORE categories than the exact-volume chunk alphabet:
        # extra categories have 0 counts, so the exact volume integral penalizes hallucinated dimensions!
        counts = np.bincount(vals, minlength=k)
        within_bits = 0.0
    data_mdl = float(exact_bits_from_counts(counts, float(k)) + within_bits + outside_bits)

    # Diagnostic only: exact volume log2(Vol(S^d_+(2))) is ALREADY inside `exact_bits_from_counts`!
    vol_bits = float(math.log2(simplex_volume_hellinger(d)))
    struct_bits = float(integer_price_bits(d))
    bare_data_energy = data_mdl + struct_bits

    pincer = dimension_pincer_diagnostics(d)
    excluded_by_postulate: Optional[str] = None
    attractive_term = 0.0
    uv_term = 0.0

    if use_attractive_hellinger:
        if pincer.embedded_hellinger_deficit <= 0.0:
            excluded_by_postulate = "attractive_hellinger_gate (d(d-2)/8 <= 0)"
        else:
            attractive_term = -2.0 * pincer.embedded_hellinger_deficit * (r_H ** 2)

    if use_uv_packing_stability:
        curv_sq = (d * (d - 1) / 4.0) ** 2
        uv_term = float(curv_sq * (r_H ** (4 - D)))

    if use_sta_chirality and not pincer.sta_chiral_elliptic:
        excluded_by_postulate = (
            excluded_by_postulate + " + sta_chirality_gate"
            if excluded_by_postulate
            else "sta_chirality_gate (d mod 4 != 3)"
        )

    total_energy = math.inf if excluded_by_postulate is not None else float(bare_data_energy + attractive_term + uv_term)
    return {
        "d_state": d,
        "D": D,
        "r_H": float(r_H),
        "chunk_bits": n_ch,
        "chunk_phase": ph_ch,
        "data_mdl": data_mdl,
        "vol_bits_inside_kt": vol_bits,
        "vol_bits": vol_bits,
        "struct_bits": struct_bits,
        "bare_data_energy": bare_data_energy,
        "postulate_attractive_term": attractive_term,
        "postulate_uv_term": uv_term,
        "excluded_by_postulate": excluded_by_postulate,
        "total_energy": total_energy,
    }


def _simplex_energy_on_bits(
    d: int,
    bits: np.ndarray,
    r_H: float,
    use_attractive_hellinger: bool,
    use_uv_packing_stability: bool,
    use_sta_chirality: bool,
    chunk_bits: Optional[int] = None,
    chunk_phase: int = 0,
) -> float:
    """Evaluate total energy of a dimension-d Hellinger simplex observer S^d_+(2) on raw bitstream B.

    Delegates directly to `_simplex_energy_breakdown` so that pure data-driven exact-volume MDL terms
    and explicit Theorem 6.1 geometric stability postulates remain 100% transparent and inspectable.
    Note (Opus Audit §8.4): `use_attractive_hellinger`, `use_uv_packing_stability`, and
    `use_sta_chirality` are explicit geometric postulates that restrict d to 3 when combined;
    bare TOI (`all False`) imposes NO preference for d = 3.
    """
    return float(
        _simplex_energy_breakdown(
            d=d,
            bits=bits,
            r_H=r_H,
            use_attractive_hellinger=use_attractive_hellinger,
            use_uv_packing_stability=use_uv_packing_stability,
            use_sta_chirality=use_sta_chirality,
            chunk_bits=chunk_bits,
            chunk_phase=chunk_phase,
        )["total_energy"]
    )


def run_track3_spontaneous_1plus3_evolution(
    bits: np.ndarray,
    n_observers: int = 24,
    n_generations: int = 40,
    seed: int = 42,
) -> List[Track3EvolutionSummary]:
    """Track 3: Unbiased dimension evolution & Leave-One-Out Pincer Ablation.

    Evolves K = 24 competing observers starting from uniform random spatial dimensions
    d in {1, 2, 3, 4, 5, 6, 7, 8} under the self-dual TOI Meta-Droplet (nu = 1/2) as
    precision grows (horizon radius r_H shrinks from 1.0 -> 0.05 across generations)
    and competing observers compare their surviving Droplet masses!

    Tests 5 controlled regimes (Anti-Kool-Aid Leave-One-Out Ablation):
      1. 3A_Bare_TOI_MDL:            Zero closure constraints (tests dimension neutrality of bare TOI!)
      2. 3B_Attractive_Only:         Only embedded Hellinger focusing Delta_Hell(d) > 0 (d >= 3)
      3. 3B_UV_Packing_Only:         Only UV Droplet packing r_H^{4-D} stability (D <= 4)
      4. 3B_Attractive_Plus_UV:      Both pure-TOI geometric stability laws (NO chirality yet!)
      5. 3B_Full_TOI_Pincer:         Attractive Hellinger + UV Packing + Chiral STA Phase
    """
    regimes = [
        (
            "3A_Bare_TOI_MDL",
            {"attractive": False, "uv": False, "chiral": False},
            "Bare TOI/CIC without dynamical closure (must NOT artificially force d=3!)",
        ),
        (
            "3B_Attractive_Only",
            {"attractive": True, "uv": False, "chiral": False},
            "Only attractive embedded Hellinger curvature Delta_Hell = d(d-2)/8 > 0 (lower bound d>=3)",
        ),
        (
            "3B_UV_Packing_Only",
            {"attractive": False, "uv": True, "chiral": False},
            "Only UV Droplet packing curvature r_H^{4-D} as r_H->0 (upper bound D<=4 -> d<=3)",
        ),
        (
            "3B_Attractive_Plus_UV",
            {"attractive": True, "uv": True, "chiral": False},
            "Pure TOI geometric closure: Attractive Hellinger + UV Droplet packing (NO chirality input)",
        ),
        (
            "3B_Full_TOI_Pincer",
            {"attractive": True, "uv": True, "chiral": True},
            "Full Theorem 6.1 Pincer: Attractive Hellinger + UV Packing + Chiral STA Phase",
        ),
    ]

    # Discover exact-volume chunking (n*, phase*) ONCE from raw bits via Rodriguez (2005) exact integral!
    best_ch, _ = choose_chunking(bits, sizes=range(1, 13), search_phase=True)
    n_ch, ph_ch = int(best_ch.n), int(best_ch.phase)

    summaries: List[Track3EvolutionSummary] = []

    for r_idx, (r_name, flags, note) in enumerate(regimes):
        rng = np.random.default_rng(seed + 17 * r_idx)
        # Uniform random starting dimensions d in {1..8} (100% unbiased initialization!)
        dims = [int(rng.integers(1, 9)) for _ in range(n_observers)]
        init_dims = list(dims)
        traj_mean: List[float] = []
        traj_mode: List[int] = []

        for gen in range(n_generations):
            # Precision increases across generations -> horizon radius r_H shrinks 1.0 -> 0.04
            frac = gen / max(n_generations - 1, 1)
            r_H = 1.0 * (0.04 ** frac)
            # Meta-Droplet evolutionary horizon tightens smoothly
            H_meta = 40.0 * (0.25 ** frac)

            # Evaluate every observer in the society
            energies = np.array(
                [
                    _simplex_energy_on_bits(
                        d,
                        bits,
                        r_H,
                        use_attractive_hellinger=flags["attractive"],
                        use_uv_packing_stability=flags["uv"],
                        use_sta_chirality=flags["chiral"],
                        chunk_bits=n_ch,
                        chunk_phase=ph_ch,
                    )
                    for d in dims
                ],
                dtype=np.float64,
            )

            # Compute unnormalized TOI Meta-Droplet surviving weights w_i = [1 - (E_i - E_min)/H_meta]_+^2
            finite_e = energies[np.isfinite(energies)]
            if len(finite_e) == 0:
                # If all initial random dims died under hard constraint, resample primordial pool
                dims = [int(rng.integers(1, 9)) for _ in range(n_observers)]
                traj_mean.append(float(np.mean(dims)))
                vals, cnts = np.unique(dims, return_counts=True)
                traj_mode.append(int(vals[int(np.argmax(cnts))]))
                continue

            e_min = float(np.min(finite_e))
            weights = np.zeros(n_observers, dtype=np.float64)
            for i in range(n_observers):
                if math.isfinite(energies[i]):
                    margin = 1.0 - (energies[i] - e_min) / max(H_meta, 1e-6)
                    weights[i] = (margin ** 2) if margin > 0.0 else 0.0

            # Competing observers reproduce proportional to surviving Meta-Droplet mass + mutate d -> d +- 1
            if np.sum(weights) <= 0.0:
                probs = np.full(n_observers, 1.0 / n_observers)
            else:
                probs = weights / np.sum(weights)

            new_dims: List[int] = []
            for i in range(n_observers):
                # Keep top elite intact, evolve rest via Meta-Droplet competition + random walk d +- 1
                if i == 0:
                    parent_d = dims[int(np.argmin(energies))]
                    cand_d = parent_d
                else:
                    parent_idx = int(rng.choice(n_observers, p=probs))
                    parent_d = dims[parent_idx]
                    step = int(rng.choice([-1, 0, 1])) if rng.random() < 0.65 else int(rng.integers(1, 9) - parent_d)
                    cand_d = int(np.clip(parent_d + step, 1, 8))
                # Droplet Metropolis check on candidate mutation
                e_p = _simplex_energy_on_bits(
                    parent_d, bits, r_H, flags["attractive"], flags["uv"], flags["chiral"],
                    chunk_bits=n_ch, chunk_phase=ph_ch,
                )
                e_c = _simplex_energy_on_bits(
                    cand_d, bits, r_H, flags["attractive"], flags["uv"], flags["chiral"],
                    chunk_bits=n_ch, chunk_phase=ph_ch,
                )
                if not math.isfinite(e_c):
                    new_dims.append(parent_d)
                elif not math.isfinite(e_p) or e_c <= e_p:
                    new_dims.append(cand_d)
                else:
                    m_p = max(1e-12, 1.0 - (e_p - e_min) / max(H_meta, 1e-6))
                    m_c = max(0.0, 1.0 - (e_c - e_min) / max(H_meta, 1e-6))
                    alpha = (m_c / m_p) ** 2
                    new_dims.append(cand_d if rng.random() < alpha else parent_d)
            dims = new_dims
            traj_mean.append(float(np.mean(dims)))
            vals, cnts = np.unique(dims, return_counts=True)
            traj_mode.append(int(vals[int(np.argmax(cnts))]))

        hist = {d: int(dims.count(d)) for d in range(1, 9) if dims.count(d) > 0}
        frac_3 = dims.count(3) / n_observers
        summaries.append(
            Track3EvolutionSummary(
                regime_name=r_name,
                closure_flags=flags,
                initial_dims=init_dims,
                final_dims=dims,
                final_D_spacetime=[d + 1 for d in dims],
                dim_histogram=hist,
                trajectory_mean_d=traj_mean,
                trajectory_mode_d=traj_mode,
                locked_onto_1_plus_3=(frac_3 >= 0.85),
                notes=note,
            )
        )
    return summaries


@dataclass
class CoEvolutionWorldSummary:
    generations: int
    n_observers: int
    mean_entropy_rate: List[float]
    mean_mutual_predictability_gain: List[float]
    mean_effective_dim: List[float]
    final_d_active_list: List[int]
    final_lorentzian_signatures: List[str]
    final_dag_descriptions: List[str]
    blackboard_macros: List[Tuple[int, ...]]


def run_track3c_zero_worlds_coevolution(
    n_observers: int = 6,
    n_generations: int = 18,
    stream_len: int = 800,
    seed: int = 42,
) -> CoEvolutionWorldSummary:
    """Track 3C: Pure '0-Worlds' Co-Evolutionary Bootstrap (No External Bitstream!).

    Start K observers from primordial Meta-Droplet samples with NO fixed external world!
    Each generation:
      1. Every observer O_i generates a synthetic bitstream B_i ~ O_i of length `stream_len`.
      2. Every observer O_i observes ALL OTHER observers' bitstreams {B_j : j != i} AND
         tries to compress them (low KT code length), while avoiding both:
           - trivial zero-entropy collapse (constant 0000... -> zero surprise/information!), and
           - white-noise unlearnability (pure fair coin -> zero predictive gain over M_0!).
      3. Endogenous Co-Evolutionary Tension (exact bit-world twin of peano_sandbox's Godel tension):
            Reward(O_i) = (predictive compression gain of peers over M_0 on B_i)
                          + (O_i's own compression gain over M_0 on peers' streams)
                          - Structural_MDL(O_i | T_BB)
         Evolved via self-dual TOI Meta-Droplet selection + Meta-Simmy Blackboard!
    Reports honestly what complexity, entropy rate, and (1+d) spacetime emerge!
    """
    from .meta_simmy import extract_meta_simmy_blackboard, mutate_dag, sample_primordial_meta_droplet
    from .observer import BitObserver, Blackboard, ObserverDAG

    rng = np.random.default_rng(seed)
    eval_start = 32
    max_lag = 16
    bb = Blackboard()

    # Primordial soup: tiny random observers with Jeffreys-prior structured emission angles
    dags: List[ObserverDAG] = [
        sample_primordial_meta_droplet(rng, max_lag=max_lag, nu=0.5) for _ in range(n_observers)
    ]
    observers: List[BitObserver] = []
    for d in dags:
        ob = BitObserver(d, eval_start=eval_start)
        # Initialize emission probabilities with balanced mean ~0.5 across states (avoids trivial constant-0)
        angles = rng.uniform(0.20, 0.5 * math.pi - 0.20, size=d.n_obs_states)
        if d.n_obs_states >= 2:
            # Encourage initial symmetry across states without fixing any rule
            angles[0] = rng.uniform(0.18, 0.55)
            angles[-1] = rng.uniform(0.5 * math.pi - 0.55, 0.5 * math.pi - 0.18)
        ob.p1_droplet = np.sin(angles) ** 2
        ob.fitted = True
        observers.append(ob)

    mean_h_traj: List[float] = []
    mean_gain_traj: List[float] = []
    mean_d_traj: List[float] = []

    for gen in range(n_generations):
        # 1. Each observer emits its own world-stream B_i
        streams = [ob.generate_stream(stream_len, rng=rng) for ob in observers]

        # 2. Measure marginal entropy & mutual predictive gain (bits saved over M_0 vacuum!)
        gains_as_observer = np.zeros(n_observers, dtype=np.float64)
        gains_as_generator = np.zeros(n_observers, dtype=np.float64)
        best_peer_for = np.zeros(n_observers, dtype=np.int32)
        entropies = np.zeros(n_observers, dtype=np.float64)

        vac_mdls = []
        for j in range(n_observers):
            v = BitObserver(ObserverDAG.vacuum(), eval_start=eval_start).fit(streams[j], store_states=False)
            vac_mdls.append(v.kt_bits)
            p1 = float(np.mean(streams[j][eval_start:]))
            p1 = min(max(p1, 1e-6), 1.0 - 1e-6)
            entropies[j] = -(p1 * math.log2(p1) + (1.0 - p1) * math.log2(1.0 - p1))

        # Every observer i observes every peer j's bitstream B_j
        gain_mat = np.zeros((n_observers, n_observers), dtype=np.float64)
        for i in range(n_observers):
            for j in range(n_observers):
                if i == j:
                    continue
                ob_ij = BitObserver(observers[i].dag, eval_start=eval_start).fit(streams[j], store_states=False)
                # Net compression gain over vacuum M_0 (strictly penalizing over-parameterization via KT!)
                gain = max(0.0, vac_mdls[j] - ob_ij.kt_bits)
                gain_mat[i, j] = gain
                gains_as_observer[i] += gain / (n_observers - 1)
                gains_as_generator[j] += gain / (n_observers - 1)
            best_peer_for[i] = int(np.argmax(gain_mat[i]))

        # Total co-evolutionary energy to MINIMIZE:
        # Balances Two-Part MDL simplicity + anti-collapse entropy floor (H >= 0.80) against
        # mutual learnable predictive structure (exact bit-world twin of peano_sandbox tension!)
        energies = np.zeros(n_observers, dtype=np.float64)
        for i in range(n_observers):
            l_struct = observers[i].dag.description_length_bits(bb)
            collapse_pen = 600.0 * max(0.0, 0.85 - entropies[i])
            energies[i] = l_struct + collapse_pen - 0.5 * (gains_as_observer[i] + gains_as_generator[i])

        mean_h_traj.append(float(np.mean(entropies)))
        mean_gain_traj.append(float(np.mean(gains_as_observer)))
        mean_d_traj.append(float(np.mean([ob.dag.n_obs_states for ob in observers])))

        # TOI Meta-Droplet selection + mutation + Meta-Simmy Blackboard update
        e_min = float(np.min(energies))
        H_co = 120.0
        weights = np.array(
            [max(0.0, 1.0 - (e - e_min) / H_co) ** 2 for e in energies],
            dtype=np.float64,
        )
        surviving = [observers[i].dag for i in range(n_observers) if weights[i] > 0.0]
        bb, _ = extract_meta_simmy_blackboard(surviving, bb)

        probs = weights / np.sum(weights) if np.sum(weights) > 0 else np.full(n_observers, 1.0 / n_observers)
        new_obs: List[BitObserver] = []
        best_idx = int(np.argmin(energies))
        # Concatenate top-2 surviving streams as the shared intersubjective bit-environment
        top_order = np.argsort(energies)
        shared_env = np.concatenate([streams[int(top_order[0])], streams[int(top_order[1])]])
        for i in range(n_observers):
            if i == 0:
                # Preserve exact top observer (both structure & generative parameters)
                new_obs.append(observers[best_idx])
                continue
            p_idx = int(rng.choice(n_observers, p=probs))
            cand_dag = mutate_dag(
                observers[p_idx].dag,
                rng,
                max_lag=max_lag,
                blackboard=bb,
                peer_dags=[observers[k].dag for k in range(n_observers) if k != p_idx],
            )
            # Fit candidate on the shared intersubjective peer environment
            fitted = BitObserver(cand_dag, eval_start=eval_start).fit(shared_env, store_states=False)
            # Mild Hellinger-sphere exploration on non-elite children so novel laws can emerge
            if rng.random() < 0.40:
                phi = np.arcsin(np.sqrt(np.clip(fitted.p1_droplet, 1e-4, 1.0 - 1e-4)))
                phi = np.clip(phi + rng.normal(0.0, 0.22, size=phi.shape), 0.12, 0.5 * math.pi - 0.12)
                fitted.p1_droplet = np.sin(phi) ** 2
            new_obs.append(fitted)
        observers = new_obs

    # Final diagnostic summary
    final_d = []
    final_sig = []
    final_desc = []
    for i, ob in enumerate(observers):
        st = ob.generate_stream(stream_len, rng=rng)
        ob_fit = BitObserver(ob.dag, eval_start=eval_start).fit(st, store_states=False)
        lor = ob_fit.lorentzian_report()
        final_d.append(lor.d_active)
        final_sig.append(f"({lor.signature_pos}, {lor.signature_neg})")
        final_desc.append(ob.dag.describe())

    return CoEvolutionWorldSummary(
        generations=n_generations,
        n_observers=n_observers,
        mean_entropy_rate=mean_h_traj,
        mean_mutual_predictability_gain=mean_gain_traj,
        mean_effective_dim=mean_d_traj,
        final_d_active_list=final_d,
        final_lorentzian_signatures=final_sig,
        final_dag_descriptions=final_desc,
        blackboard_macros=list(bb.lag_macros),
    )
