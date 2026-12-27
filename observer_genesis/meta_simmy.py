"""Meta-Simmy & Mutual-Observation Observer Genesis Engine (Postulates II-IV).

Implements:
  - Primordial Meta-Droplet sampling (biased cleanly toward M_0 via pi_0 = 2^{-L(G)})
  - Coupled Parallel Tempering with Self-Dual TOI Droplet weights (nu = 0.5)
    vs. Boltzmann-Gibbs ablation (nu -> 0) + Robbins-Monro (1951) horizon adaptation
  - Competing Observers Observing Each Other:
      * Zero-variance Conditional Sufficiency Hellinger Scrutiny F^{cond}_{j -> i}
      * Free-running Generative Turing Test F^{gen}_{j -> i}
      * Peer Disagreement & Residual Horizon-Extinction Curiosity (endogenous lag/motif proposals)
      * Cross-peer horizontal recombination (borrowing taps/gates from falsifying peers)
  - Meta-Simmy Two-Part MDL Blackboard Extraction T_BB + Conjecture 11.3 Fixed-Point check
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .observer import (
    BINARY_OPS,
    BitObserver,
    Blackboard,
    GateNode,
    ObserverDAG,
    OP_AND,
    OP_COPY,
    OP_NOR,
    OP_NOT,
    OP_OR,
    OP_XOR,
    peer_conditional_falsification,
    peer_generative_falsification,
)
from .toi_geometry import hellinger_div_bern


@dataclass
class EvolutionConfig:
    """Configuration for controlled ablations across TOI / Gibbs / Meta-Simmy / Mutual Observation."""

    mode: str = "full_mutual_meta_simmy"  # 'gibbs_isolated', 'droplet_isolated', 'droplet_meta_simmy', 'full_mutual_meta_simmy'
    nu: float = 0.5                       # 0.5 = Self-Dual TOI Droplet; 0.0 = Boltzmann-Gibbs
    use_robbins_monro: bool = True
    use_blackboard: bool = True           # Meta-Simmy shared Two-Part MDL Blackboard T_BB
    use_peer_scrutiny: bool = True        # Competing observers observing & falsifying each other
    use_peer_crossover: bool = True       # Horizontal feature recombination guided by falsifying peers
    use_residual_curiosity: bool = True   # Self-observation of residual stream e_t for lag discovery
    n_islands: int = 4                    # Competing observer lineages observing each other
    n_replicas: int = 4                   # Parallel Tempering ladder per island
    n_epochs: int = 14                    # Macro epochs (peer sync + Meta-Simmy Blackboard update)
    sweeps_per_epoch: int = 18            # PT mutation+swap sweeps per island per epoch
    max_lag: int = 48                     # Unbiased lag search window [1 .. max_lag]
    eval_start: int = 64                  # Fixed prefix excluded from scoring so all lags compare on identical N
    lambda_data: float = 1.0
    lambda_peer: float = 0.35             # Peer Hellinger scrutiny coupling
    lambda_gen: float = 0.15              # Free-running generative roll-out scrutiny weight
    seed: int = 42

    @staticmethod
    def preset(name: str, **overrides) -> "EvolutionConfig":
        if name == "gibbs_isolated":
            cfg = EvolutionConfig(
                mode=name,
                nu=0.0,
                use_robbins_monro=False,
                use_blackboard=False,
                use_peer_scrutiny=False,
                use_peer_crossover=False,
                use_residual_curiosity=False,
            )
        elif name == "droplet_isolated":
            cfg = EvolutionConfig(
                mode=name,
                nu=0.5,
                use_robbins_monro=True,
                use_blackboard=False,
                use_peer_scrutiny=False,
                use_peer_crossover=False,
                use_residual_curiosity=False,
            )
        elif name == "droplet_meta_simmy":
            cfg = EvolutionConfig(
                mode=name,
                nu=0.5,
                use_robbins_monro=True,
                use_blackboard=True,
                use_peer_scrutiny=False,
                use_peer_crossover=False,
                use_residual_curiosity=True,
            )
        elif name == "full_mutual_meta_simmy":
            cfg = EvolutionConfig(
                mode=name,
                nu=0.5,
                use_robbins_monro=True,
                use_blackboard=True,
                use_peer_scrutiny=True,
                use_peer_crossover=True,
                use_residual_curiosity=True,
            )
        else:
            raise ValueError(f"Unknown preset: {name}")
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


@dataclass
class EpochSnapshot:
    epoch: int
    best_base_mdl: float
    best_total_energy: float
    best_dag_str: str
    best_d_active: int
    best_active_taps: Tuple[int, ...]
    best_log_t: float
    best_c_nu: float
    mean_peer_falsification: float
    mean_gen_falsification: float
    blackboard_entries: int
    blackboard_dE: float
    swap_rate: float
    amputated_proposals: int
    total_proposals: int


@dataclass
class GenesisResult:
    config: EvolutionConfig
    best_observer: BitObserver
    island_elites: List[BitObserver]
    blackboard: Blackboard
    history: List[EpochSnapshot]
    fixed_point_reached: bool
    train_bits_per_bit: float
    oos_bits_per_bit: float
    vacuum_oos_bits_per_bit: float
    best_base_mdl: float
    vacuum_mdl: float
    final_gen_falsification: float


def _sample_lag(rng: np.random.Generator, max_lag: int, curious_lags: Sequence[int]) -> int:
    """Sample a candidate lag: mix of uniform unbiased [1..max_lag] and endogenous curiosity lags."""
    if curious_lags and rng.random() < 0.50:
        return int(curious_lags[int(rng.integers(0, len(curious_lags)))])
    # Slightly prefer small lags via mixture of geometric + uniform so large spatial strides stay easy to hit
    if rng.random() < 0.35:
        return int(min(max_lag, max(1, rng.geometric(0.25))))
    return int(rng.integers(1, max_lag + 1))


def sample_primordial_meta_droplet(
    rng: np.random.Generator,
    max_lag: int,
    nu: float = 0.5,
    horizon_bits: float = 18.0,
) -> ObserverDAG:
    """Draw a minimal observer from the primordial Meta-Droplet prior pi_0(G) = 2^{-L(G)}.

    Starts strictly with empty blackboard T_BB = empty; any structure exceeding the
    primordial horizon is amputated to exact zero probability.
    """
    # Rejection sample tiny valid DAGs under [2^{-nu*L} - ...]_+ -> compactly supported near M_0
    for _ in range(12):
        r = rng.random()
        if r < 0.35:
            dag = ObserverDAG.vacuum()
        elif r < 0.72:
            lag = int(rng.integers(1, max_lag + 1))
            dag = ObserverDAG(taps=(lag,), n_state=0, gates=(), obs_wires=(0,), next_state_wires=())
        elif r < 0.88:
            l1 = int(rng.integers(1, max_lag + 1))
            l2 = int(rng.integers(1, max_lag + 1))
            if l1 == l2:
                l2 = (l1 % max_lag) + 1
            taps = tuple(sorted((l1, l2)))
            if rng.random() < 0.5:
                dag = ObserverDAG(taps=taps, n_state=0, gates=(), obs_wires=(0, 1), next_state_wires=())
            else:
                op = int(BINARY_OPS[int(rng.integers(0, len(BINARY_OPS)))])
                dag = ObserverDAG(
                    taps=taps, n_state=0, gates=(GateNode(op, 0, 1),), obs_wires=(2,), next_state_wires=()
                )
        else:
            # Tiny 1-state-bit recurrent observer (primordial memory seed!)
            lag = int(rng.integers(1, min(max_lag, 8) + 1))
            op = int(BINARY_OPS[int(rng.integers(0, len(BINARY_OPS)))])
            dag = ObserverDAG(
                taps=(lag,),
                n_state=1,
                gates=(GateNode(op, 0, 1),),
                obs_wires=(2,),
                next_state_wires=(2,),
            )
        L = dag.description_length_bits()
        if nu > 0.0:
            w = max(0.0, 1.0 - (L - 2.0) / horizon_bits) ** (1.0 / nu)
            if rng.random() < w:
                return dag
        else:
            return dag
    return ObserverDAG.vacuum()


def discover_residual_curiosity_lags(
    leader: BitObserver,
    bits: np.ndarray,
    eval_start: int,
    max_lag: int,
    top_k: int = 6,
) -> List[int]:
    """Endogenous self-observation: find lags where leader's residual error stream e_t
    most strongly triggers Horizon Extinction against the 1-coin vacuum M_0!

    Zero domain hints: simply tests pairwise Hellinger gap between P(b_t=1 | b_{t-l}=0)
    and P(b_t=1 | b_{t-l}=1) on the leader's prediction errors (or raw bits), returning
    lags whose off-model surprise exceeds the TOI noise floor!
    """
    n = len(bits)
    y = bits[eval_start:].astype(np.float64)
    probs = leader.predict_probs(bits, start=eval_start)[eval_start:]
    resid = y - probs  # zero-mean signed residual if leader is calibrated!
    m = len(resid)
    if m < 32:
        return []

    scores: List[Tuple[float, int]] = []
    # Also check raw bits if leader is near vacuum, and squared/signed residuals
    for lag in range(1, min(max_lag, eval_start) + 1):
        x = bits[eval_start - lag : n - lag]
        c1 = int(np.sum(x))
        c0 = m - c1
        if c0 < 10 or c1 < 10:
            continue
        # Residual conditional means when x=1 vs x=0
        r1 = float(np.sum(resid[x == 1])) / c1
        r0 = float(np.sum(resid[x == 0])) / c0
        # Weighted Hellinger-like contrast on residual separation
        eff = (c0 * c1) / m
        contrast = eff * (r1 - r0) ** 2
        # Threshold > 3.5 (~2.6 sigma) to avoid chasing pure coin noise!
        if contrast > 3.5:
            scores.append((contrast, lag))

    scores.sort(reverse=True)
    return [lag for _, lag in scores[:top_k]]


def discover_peer_conditioned_lags(
    peers: Sequence[BitObserver],
    bits: np.ndarray,
    eval_start: int,
    max_lag: int,
    top_k: int = 4,
) -> List[Tuple[Tuple[int, ...], int]]:
    """Mutual Observation across XOR / multi-body barriers!

    Unconditional 1-lag correlation is IDENTICALLY ZERO on pure XOR fields like
    Rule 90 (b_{t-10} ^ b_{t-12}), 2D parity (b_{t-1} ^ b_{t-7}), and 3D XOR3.
    However, when Peer B inspects the residuals of `bits` CONDITIONED ON Peer A's
    observable states s in S_A (e.g. Peer A explores tap {10} or {1, 4}), the
    partner lag (12 or 16) immediately exhibits massive within-state Hellinger
    contrast while staying strictly below threshold on FairCoin / Rule 30 null controls!

    Returns list of (peer_active_taps, partner_lag) pairs sorted by contrast.
    """
    n = len(bits)
    y = bits[eval_start:].astype(np.float64)
    m = len(y)
    if m < 64:
        return []

    findings: List[Tuple[float, Tuple[int, ...], int]] = []
    seen_peers = set()
    for peer in peers:
        ptaps = peer.dag.active_taps()
        if not ptaps or len(ptaps) > 3 or ptaps in seen_peers:
            continue
        seen_peers.add(ptaps)
        if peer.train_states is None:
            continue
        p_states = peer.train_states[eval_start:]
        n_st = peer.dag.n_obs_states
        if n_st < 2 or n_st > 8:
            continue

        # Compute peer-centered residuals y - E[y | s_peer]
        tot_s = np.bincount(p_states, minlength=n_st).astype(np.float64)
        sum_y = np.bincount(p_states, weights=y, minlength=n_st)
        mean_y = np.where(tot_s > 0, sum_y / np.maximum(tot_s, 1.0), 0.5)
        resid = y - mean_y[p_states]
        active_st = [s for s in range(n_st) if tot_s[s] >= 20]
        if not active_st:
            continue

        # Check candidate partner lags NOT already in peer's active taps
        best_for_peer: Tuple[float, int] = (0.0, -1)
        # Threshold scales with active_st degrees of freedom (Bonferroni over max_lag)
        # Null E[sum_s eff_s * (r1_s - r0_s)^2] = 0.25 * len(active_st)
        thresh = max(5.5, 2.2 * len(active_st) + 3.5)
        for lag in range(1, min(max_lag, eval_start) + 1):
            if lag in ptaps:
                continue
            x = bits[eval_start - lag : n - lag]
            score = 0.0
            for s in active_st:
                mask = p_states == s
                xs = x[mask]
                rs = resid[mask]
                c1 = int(np.sum(xs))
                c0 = len(xs) - c1
                if c0 < 8 or c1 < 8:
                    continue
                r1 = float(np.sum(rs[xs == 1])) / c1
                r0 = float(np.sum(rs[xs == 0])) / c0
                eff = (c0 * c1) / len(xs)
                score += eff * (r1 - r0) ** 2
            if score > best_for_peer[0]:
                best_for_peer = (score, lag)

        if best_for_peer[0] > thresh and best_for_peer[1] > 0:
            findings.append((best_for_peer[0], ptaps, best_for_peer[1]))

    findings.sort(reverse=True)
    return [(pt, lg) for _, pt, lg in findings[:top_k]]


def mutate_dag(
    dag: ObserverDAG,
    rng: np.random.Generator,
    max_lag: int,
    blackboard: Optional[Blackboard] = None,
    curious_lags: Sequence[int] = (),
    peer_dags: Sequence[ObserverDAG] = (),
    peer_conditioned_pairs: Sequence[Tuple[Tuple[int, ...], int]] = (),
) -> ObserverDAG:
    """Domain-agnostic structural mutation kernel on G_0 (+ optional peer crossover & BB macros)."""
    taps = list(dag.taps)
    n_state = dag.n_state
    gates = list(dag.gates)
    obs = list(dag.obs_wires)
    ns = list(dag.next_state_wires)

    moves = [
        "add_tap_obs",
        "drop_obs_wire",
        "swap_tap_lag",
        "add_gate_and_obs",
        "replace_obs_with_gate",
        "mutate_gate_op",
        "add_recurrent_state",
        "drop_recurrent_state",
        "mutate_next_state",
        "simplify_prune",
    ]
    if blackboard is not None and (blackboard.lag_macros or blackboard.gate_macros):
        moves.append("apply_blackboard_macro")
    if peer_dags:
        moves.append("peer_crossover")
        moves.append("peer_crossover")
    if peer_conditioned_pairs:
        moves.append("peer_conditioned_synthesis")
        moves.append("peer_conditioned_synthesis")

    move = moves[int(rng.integers(0, len(moves)))]

    def _rebuild(t_l, s_n, g_l, o_l, ns_l) -> ObserverDAG:
        cand = ObserverDAG(
            taps=tuple(t_l),
            n_state=s_n,
            gates=tuple(g_l),
            obs_wires=tuple(o_l[:4]),
            next_state_wires=tuple(ns_l),
        )
        if not cand.is_valid():
            return dag
        return cand.prune_dead_wires()

    if move == "add_tap_obs":
        if len(obs) >= 4 or len(taps) >= 6:
            return dag
        lag = _sample_lag(rng, max_lag, curious_lags)
        if lag in taps:
            w = taps.index(lag)
            if w not in obs:
                obs.append(w)
            return _rebuild(taps, n_state, gates, obs, ns)
        # Insert new tap at end of taps (shift state & gate indices by +1)
        new_idx = len(taps)
        taps.append(lag)
        shift_from = new_idx
        gates = [
            GateNode(
                g.op,
                g.in1 + (1 if g.in1 >= shift_from else 0),
                g.in2 + (1 if g.in2 >= shift_from else 0),
            )
            for g in gates
        ]
        obs = [w + (1 if w >= shift_from else 0) for w in obs] + [new_idx]
        ns = [w + (1 if w >= shift_from else 0) for w in ns]
        return _rebuild(taps, n_state, gates, obs, ns)

    if move == "drop_obs_wire":
        if not obs:
            return dag
        idx = int(rng.integers(0, len(obs)))
        obs.pop(idx)
        return _rebuild(taps, n_state, gates, obs, ns)

    if move == "swap_tap_lag":
        if not taps:
            lag = _sample_lag(rng, max_lag, curious_lags)
            return ObserverDAG(taps=(lag,), n_state=0, gates=(), obs_wires=(0,), next_state_wires=())
        idx = int(rng.integers(0, len(taps)))
        if rng.random() < 0.35 and not curious_lags:
            delta = int(rng.choice([-2, -1, 1, 2]))
            new_lag = min(max_lag, max(1, taps[idx] + delta))
        else:
            new_lag = _sample_lag(rng, max_lag, curious_lags)
        if new_lag in taps:
            return dag
        taps[idx] = new_lag
        return _rebuild(taps, n_state, gates, obs, ns)

    if move in ("add_gate_and_obs", "replace_obs_with_gate"):
        tot = dag.total_wires
        if tot == 0 or len(gates) >= 6:
            return dag
        if tot == 1 or rng.random() < 0.25:
            op = OP_NOT
            in1 = int(rng.integers(0, tot))
            in2 = in1
        else:
            op = int(BINARY_OPS[int(rng.integers(0, len(BINARY_OPS)))])
            in1 = int(rng.integers(0, tot))
            in2 = int(rng.integers(0, tot))
            if in1 == in2:
                in2 = (in1 + 1) % tot
        new_w = tot
        gates.append(GateNode(op, in1, in2))
        if move == "replace_obs_with_gate" and obs:
            # Compress two obs wires into 1 Boolean gate (huge Information-Volume & CIC win!)
            if len(obs) >= 2 and in1 in obs and in2 in obs:
                obs = [w for w in obs if w not in (in1, in2)] + [new_w]
            else:
                obs[int(rng.integers(0, len(obs)))] = new_w
        else:
            if len(obs) < 4:
                obs.append(new_w)
            elif obs:
                obs[int(rng.integers(0, len(obs)))] = new_w
        # Occasionally wire gate into recurrent next_state as well
        if n_state > 0 and rng.random() < 0.45:
            ns[int(rng.integers(0, n_state))] = new_w
        return _rebuild(taps, n_state, gates, obs, ns)

    if move == "mutate_gate_op":
        if not gates:
            return dag
        gi = int(rng.integers(0, len(gates)))
        g = gates[gi]
        avail = len(taps) + n_state + gi
        if rng.random() < 0.5:
            if g.op in (OP_COPY, OP_NOT) and avail >= 2:
                op = int(BINARY_OPS[int(rng.integers(0, len(BINARY_OPS)))])
                in2 = (g.in1 + 1) % avail
                gates[gi] = GateNode(op, g.in1, in2)
            else:
                op = int(rng.integers(1, 6))  # NOT, XOR, AND, NOR, OR
                in2 = g.in1 if op == OP_NOT else g.in2
                gates[gi] = GateNode(op, g.in1, in2)
        else:
            in1 = int(rng.integers(0, avail))
            in2 = in1 if g.op in (OP_COPY, OP_NOT) else int(rng.integers(0, avail))
            gates[gi] = GateNode(g.op, in1, in2)
        return _rebuild(taps, n_state, gates, obs, ns)

    if move == "add_recurrent_state":
        if n_state >= 2 or len(gates) >= 5:
            return dag
        # Ensure at least one lag-1 tap exists so recurrent memory sees incoming bit
        if not taps:
            taps = [1]
        s_wire = len(taps) + n_state
        n_state_new = n_state + 1
        # Shift existing gates, obs, ns indices >= s_wire by +1
        gates_s = [
            GateNode(
                g.op,
                g.in1 + (1 if g.in1 >= s_wire else 0),
                g.in2 + (1 if g.in2 >= s_wire else 0),
            )
            for g in gates
        ]
        obs_s = [w + (1 if w >= s_wire else 0) for w in obs]
        ns_s = [w + (1 if w >= s_wire else 0) for w in ns]

        # Build a minimal recurrent update gate combining a tap and the new state wire
        tap_w = 0
        if rng.random() < 0.5:
            # 2-gate motif like AND(tap, NOT(s)) or NOR(tap, s)
            not_s = len(taps) + n_state_new + len(gates_s)
            gates_s.append(GateNode(OP_NOT, s_wire, s_wire))
            upd_w = not_s + 1
            op = int(rng.choice([OP_AND, OP_XOR, OP_NOR, OP_OR]))
            gates_s.append(GateNode(op, tap_w, not_s))
        else:
            upd_w = len(taps) + n_state_new + len(gates_s)
            op = int(rng.choice([OP_XOR, OP_AND, OP_NOR, OP_OR]))
            gates_s.append(GateNode(op, tap_w, s_wire))

        ns_s.append(upd_w)
        if rng.random() < 0.5 or not obs_s:
            obs_s = [upd_w]
        elif len(obs_s) < 4:
            obs_s.append(upd_w)
        else:
            obs_s[-1] = upd_w
        return _rebuild(taps, n_state_new, gates_s, obs_s, ns_s)

    if move == "drop_recurrent_state":
        if n_state == 0:
            return dag
        # Drop recurrent state cleanly by returning pure-tap sub-observer
        if taps:
            o = tuple(range(min(len(taps), 3)))
            return ObserverDAG(taps=tuple(taps), n_state=0, gates=(), obs_wires=o, next_state_wires=())
        return ObserverDAG.vacuum()

    if move == "mutate_next_state":
        if n_state == 0 or dag.total_wires == 0:
            return dag
        si = int(rng.integers(0, n_state))
        ns[si] = int(rng.integers(0, dag.total_wires))
        if rng.random() < 0.5 and obs:
            obs[int(rng.integers(0, len(obs)))] = ns[si]
        return _rebuild(taps, n_state, gates, obs, ns)

    if move == "apply_blackboard_macro" and blackboard is not None:
        if blackboard.lag_macros:
            macro = blackboard.lag_macros[int(rng.integers(0, len(blackboard.lag_macros)))]
            merged = sorted(set(taps) | set(macro))
            if len(merged) <= 4:
                # Recombine taps into clean observable wires or XOR gate
                if len(merged) == 2 and rng.random() < 0.45:
                    return ObserverDAG(
                        taps=tuple(merged),
                        n_state=0,
                        gates=(GateNode(OP_XOR, 0, 1),),
                        obs_wires=(2,),
                        next_state_wires=(),
                    )
                return ObserverDAG(
                    taps=tuple(merged),
                    n_state=0,
                    gates=(),
                    obs_wires=tuple(range(len(merged))),
                    next_state_wires=(),
                )
        return dag

    if move == "peer_conditioned_synthesis" and peer_conditioned_pairs:
        # Combine a peer's explored taps with the partner lag exposed by state-conditioned scrutiny!
        ptaps, partner_lag = peer_conditioned_pairs[int(rng.integers(0, len(peer_conditioned_pairs)))]
        merged = sorted(set(ptaps) | {partner_lag})
        if len(merged) <= 4:
            if len(merged) == 2 and rng.random() < 0.55:
                return ObserverDAG(
                    taps=tuple(merged),
                    n_state=0,
                    gates=(GateNode(OP_XOR, 0, 1),),
                    obs_wires=(2,),
                    next_state_wires=(),
                )
            if len(merged) == 3 and rng.random() < 0.45:
                # Try 3-way XOR parity chain XOR(XOR(w0, w1), w2) -> compresses 8 states to 2!
                return ObserverDAG(
                    taps=tuple(merged),
                    n_state=0,
                    gates=(GateNode(OP_XOR, 0, 1), GateNode(OP_XOR, 3, 2)),
                    obs_wires=(4,),
                    next_state_wires=(),
                )
            return ObserverDAG(
                taps=tuple(merged),
                n_state=0,
                gates=(),
                obs_wires=tuple(range(len(merged))),
                next_state_wires=(),
            )
        return dag

    if move == "peer_crossover" and peer_dags:
        # Horizontal transfer: graft taps or recurrent motif from a competing peer!
        peer = peer_dags[int(rng.integers(0, len(peer_dags)))]
        if rng.random() < 0.30:
            # Adopt peer's structural motif and mutate it slightly
            return mutate_dag(peer, rng, max_lag, blackboard=blackboard, curious_lags=curious_lags, peer_dags=())
        merged_taps = sorted(set(dag.active_taps()) | set(peer.active_taps()))
        if not merged_taps:
            return peer
        if len(merged_taps) > 4:
            # Keep up to 4 random taps from union
            chosen = rng.choice(merged_taps, size=4, replace=False)
            merged_taps = sorted(int(x) for x in chosen)
        # Either expose merged taps directly as obs wires, or try compressing via XOR/AND
        if len(merged_taps) == 2 and rng.random() < 0.40:
            op = int(BINARY_OPS[int(rng.integers(0, len(BINARY_OPS)))])
            return ObserverDAG(
                taps=tuple(merged_taps),
                n_state=0,
                gates=(GateNode(op, 0, 1),),
                obs_wires=(2,),
                next_state_wires=(),
            )
        return ObserverDAG(
            taps=tuple(merged_taps),
            n_state=0,
            gates=(),
            obs_wires=tuple(range(len(merged_taps))),
            next_state_wires=(),
        )

    # simplify_prune: try collapsing 2 obs wires into a single Boolean gate or pruning
    if len(obs) >= 2:
        i1, i2 = int(obs[0]), int(obs[1])
        op = int(BINARY_OPS[int(rng.integers(0, len(BINARY_OPS)))])
        new_w = dag.total_wires
        gates.append(GateNode(op, i1, i2))
        obs = obs[2:] + [new_w]
        return _rebuild(taps, n_state, gates, obs, ns)
    return dag.prune_dead_wires()


def extract_meta_simmy_blackboard(
    surviving_dags: Sequence[ObserverDAG],
    current_bb: Blackboard,
) -> Tuple[Blackboard, float]:
    """Postulate IV: Meta-Simmy Two-Part MDL Blackboard compression across surviving observers.

    Mints a lag-stencil or gate-motif onto T_BB iff collective Two-Part MDL
        E_BB(T_BB; {G_k}) = L(T_BB) + sum_k L(G_k | T_BB)
    strictly decreases! Returns (new_bb, dE_improvement <= 0).
    """
    if len(surviving_dags) < 2:
        return current_bb.copy(), 0.0

    def _collective_energy(bb: Blackboard) -> float:
        return bb.definition_bits() + sum(g.description_length_bits(bb) for g in surviving_dags)

    best_bb = current_bb.copy()
    base_e = _collective_energy(best_bb)
    best_e = base_e

    # Gather candidate recurring lag stencils (singletons >= 3, pairs, triples)
    lag_counts: Dict[Tuple[int, ...], int] = {}
    gate_counts: Dict[Tuple[Tuple[int, int, int], ...], int] = {}
    for g in surviving_dags:
        ataps = tuple(sorted(g.active_taps()))
        for l in ataps:
            if l >= 3:
                lag_counts[(l,)] = lag_counts.get((l,), 0) + 1
        if len(ataps) >= 2:
            lag_counts[ataps] = lag_counts.get(ataps, 0) + 1
            for i in range(len(ataps)):
                for j in range(i + 1, len(ataps)):
                    pair = (ataps[i], ataps[j])
                    lag_counts[pair] = lag_counts.get(pair, 0) + 1
        if g.gates:
            gsig = tuple((n.op, n.in1, n.in2) for n in g.gates)
            gate_counts[gsig] = gate_counts.get(gsig, 0) + 1

    # Greedy Two-Part MDL addition & pruning
    candidates_lag = [m for m, c in lag_counts.items() if c >= 2 and m not in best_bb.lag_macros]
    candidates_lag.sort(key=lambda m: -lag_counts[m] * len(m))
    for cand in candidates_lag[:8]:
        trial = best_bb.copy()
        trial.lag_macros.append(cand)
        te = _collective_energy(trial)
        if te < best_e - 1e-6:
            best_bb = trial
            best_e = te

    candidates_gate = [m for m, c in gate_counts.items() if c >= 2 and m not in best_bb.gate_macros]
    for cand in candidates_gate[:5]:
        trial = best_bb.copy()
        trial.gate_macros.append(cand)
        te = _collective_energy(trial)
        if te < best_e - 1e-6:
            best_bb = trial
            best_e = te

    # Prune stale blackboard macros that no longer pay their rent!
    for m in list(best_bb.lag_macros):
        trial = best_bb.copy()
        trial.lag_macros.remove(m)
        te = _collective_energy(trial)
        if te <= best_e + 1e-6:
            best_bb = trial
            best_e = te
    for m in list(best_bb.gate_macros):
        trial = best_bb.copy()
        trial.gate_macros.remove(m)
        te = _collective_energy(trial)
        if te <= best_e + 1e-6:
            best_bb = trial
            best_e = te

    return best_bb, float(best_e - base_e)


def _droplet_log_weight(energy: float, e_floor: float, horizon: float, nu: float) -> float:
    """Log unnormalized weight for replica with horizon H_r = 1/(beta_r * nu) (or Gibbs if nu==0)."""
    if nu <= 0.0:
        # Gibbs: beta = 1 / horizon
        beta = 1.0 / max(horizon, 1e-6)
        return -beta * (energy - e_floor)
    margin = 1.0 - (energy - e_floor) / max(horizon, 1e-6)
    if margin <= 0.0:
        return -math.inf
    return (1.0 / nu) * math.log(margin)


def run_observer_genesis(
    train_bits: np.ndarray,
    test_bits: np.ndarray,
    config: EvolutionConfig,
) -> GenesisResult:
    """Run full Observer Genesis evolution from a raw bitstring B = train_bits."""
    rng = np.random.default_rng(config.seed)
    train_u8 = np.ascontiguousarray(train_bits, dtype=np.uint8)
    test_u8 = np.ascontiguousarray(test_bits, dtype=np.uint8)
    eval_start = max(config.eval_start, config.max_lag)

    # Fit exact vacuum coin M_0 baseline
    vac = BitObserver(ObserverDAG.vacuum(), eval_start=eval_start).fit(train_u8)
    vac_mdl = vac.base_mdl_energy(None, lambda_data=config.lambda_data)
    vac_oos = vac.evaluate_oos_bits_per_bit(test_u8, start=eval_start)

    blackboard = Blackboard()

    # Cache fitted observers by DAG key so repeated evaluations are instant
    obs_cache: Dict[ObserverDAG, BitObserver] = {vac.dag: vac}

    def get_observer(dag: ObserverDAG) -> BitObserver:
        obj = obs_cache.get(dag)
        if obj is None:
            obj = BitObserver(dag, eval_start=eval_start).fit(train_u8, store_states=True)
            if len(obs_cache) < 4000:
                obs_cache[dag] = obj
        return obj

    # Initialize K competing islands, each with R parallel tempering replicas drawn from primordial Meta-Droplet
    n_islands = config.n_islands
    n_rep = config.n_replicas
    islands: List[List[ObserverDAG]] = []
    for _ in range(n_islands):
        reps = [ObserverDAG.vacuum()]
        for _r in range(1, n_rep):
            reps.append(sample_primordial_meta_droplet(rng, config.max_lag, nu=config.nu))
        islands.append(reps)

    # Horizon-matched replica ladder H_0 < H_1 < ... < H_{R-1} with Robbins-Monro log-ratios theta_r
    # H_0 = 32.0 bits exceeds a single-tap/single-gate exploration barrier (~18 bits) so Droplet
    # replicas can cross 2-body XOR mountain passes while still amputating high-complexity junk!
    base_horizon = 32.0
    theta_ratios = np.full(max(1, n_rep - 1), math.log(1.85), dtype=np.float64)

    def current_horizons() -> np.ndarray:
        hs = [base_horizon]
        for r in range(n_rep - 1):
            hs.append(hs[-1] * math.exp(float(theta_ratios[r])))
        return np.array(hs, dtype=np.float64)

    # Peer pool: elites from each island, with credibility weights
    peer_elites: List[BitObserver] = [get_observer(islands[i][0]) for i in range(n_islands)]
    peer_weights: np.ndarray = np.full(n_islands, 1.0 / n_islands, dtype=np.float64)
    curious_lags: List[int] = []
    peer_cond_pairs: List[Tuple[Tuple[int, ...], int]] = []

    def eval_total_energy(
        dag: ObserverDAG,
        island_idx: int,
        peers: Sequence[BitObserver],
        p_weights: np.ndarray,
    ) -> Tuple[float, float, float]:
        obs = get_observer(dag)
        base_e = obs.base_mdl_energy(blackboard if config.use_blackboard else None, config.lambda_data)
        peer_pen = 0.0
        if config.use_peer_scrutiny and peers:
            target_probs = obs.predict_probs(train_u8, start=eval_start)
            for j, critic in enumerate(peers):
                if j == island_idx or p_weights[j] <= 1e-6:
                    continue
                if critic.dag == dag:
                    continue
                peer_pen += float(p_weights[j]) * peer_conditional_falsification(
                    critic, target_probs, train_u8, eval_start
                )
        total_e = base_e + config.lambda_peer * peer_pen
        return total_e, base_e, peer_pen

    best_overall_obs = vac
    best_overall_base = vac_mdl
    history: List[EpochSnapshot] = []
    rm_step = 0
    stable_epochs = 0

    for epoch in range(config.n_epochs):
        horizons = current_horizons()
        # Static anchor for this epoch = current best base MDL minus tiny slack so replicas stay strictly inside horizon
        e_floor = min(best_overall_base, min(get_observer(islands[i][0]).base_mdl_energy(blackboard if config.use_blackboard else None, config.lambda_data) for i in range(n_islands))) - 1.0

        # Endogenous self-observation: discover lags where leader's residuals still falsify M_0
        if config.use_residual_curiosity:
            curious_lags = discover_residual_curiosity_lags(
                best_overall_obs, train_u8, eval_start, config.max_lag, top_k=6
            )

        # Mutual observation across XOR / multi-body barriers: inspect within-state residuals of
        # competing peers (including exploratory hot-replica observers across islands!)
        if config.use_peer_scrutiny:
            probe_peers: List[BitObserver] = list(peer_elites)
            for isl in range(n_islands):
                for r in range(1, n_rep):
                    d_r = islands[isl][r]
                    if d_r.active_taps():
                        probe_peers.append(get_observer(d_r))
            peer_cond_pairs = discover_peer_conditioned_lags(
                probe_peers, train_u8, eval_start, config.max_lag, top_k=4
            )
        else:
            peer_cond_pairs = []

        # Evaluate current replica energies
        energies = np.zeros((n_islands, n_rep), dtype=np.float64)
        for isl in range(n_islands):
            for r in range(n_rep):
                te, be, _ = eval_total_energy(islands[isl][r], isl, peer_elites, peer_weights)
                energies[isl, r] = te
                if be < best_overall_base:
                    best_overall_base = be
                    best_overall_obs = get_observer(islands[isl][r])

        swap_accepts = np.zeros(max(1, n_rep - 1), dtype=np.float64)
        swap_trials = np.zeros(max(1, n_rep - 1), dtype=np.float64)
        amputated = 0
        total_props = 0

        # Peer DAGs available for horizontal crossover
        active_peer_dags = [p.dag for p in peer_elites] if config.use_peer_crossover else []

        for _sweep in range(config.sweeps_per_epoch):
            # 1. Local PT mutations inside each island
            for isl in range(n_islands):
                other_peers = [d for j, d in enumerate(active_peer_dags) if j != isl]
                for r in range(n_rep):
                    cur_dag = islands[isl][r]
                    cur_e = energies[isl, r]
                    cand_dag = mutate_dag(
                        cur_dag,
                        rng,
                        config.max_lag,
                        blackboard=blackboard if config.use_blackboard else None,
                        curious_lags=curious_lags if config.use_residual_curiosity else (),
                        peer_dags=other_peers if (config.use_peer_crossover and r > 0) else (),
                        peer_conditioned_pairs=peer_cond_pairs if config.use_peer_scrutiny else (),
                    )
                    total_props += 1
                    cand_e, cand_base, _ = eval_total_energy(cand_dag, isl, peer_elites, peer_weights)

                    lw_cur = _droplet_log_weight(cur_e, e_floor, float(horizons[r]), config.nu)
                    lw_cand = _droplet_log_weight(cand_e, e_floor, float(horizons[r]), config.nu)

                    if math.isinf(lw_cand) and lw_cand < 0:
                        # Hard TOI Droplet compact-horizon amputation!
                        amputated += 1
                        accept = False
                    elif math.isinf(lw_cur) and lw_cur < 0:
                        # Rescue a replica currently outside horizon back inside!
                        accept = cand_e < cur_e
                    else:
                        log_alpha = lw_cand - lw_cur
                        accept = (log_alpha >= 0.0) or (math.log(max(rng.random(), 1e-15)) < log_alpha)

                    if accept:
                        islands[isl][r] = cand_dag
                        energies[isl, r] = cand_e
                        if cand_base < best_overall_base:
                            best_overall_base = cand_base
                            best_overall_obs = get_observer(cand_dag)

                # 2. Adjacent Replica Exchange Swaps
                for r in range(n_rep - 1):
                    e0, e1 = energies[isl, r], energies[isl, r + 1]
                    h0, h1 = float(horizons[r]), float(horizons[r + 1])
                    lw_before = _droplet_log_weight(e0, e_floor, h0, config.nu) + _droplet_log_weight(
                        e1, e_floor, h1, config.nu
                    )
                    lw_after = _droplet_log_weight(e1, e_floor, h0, config.nu) + _droplet_log_weight(
                        e0, e_floor, h1, config.nu
                    )
                    swap_trials[r] += 1.0
                    if not (math.isinf(lw_after) and lw_after < 0):
                        if math.isinf(lw_before) and lw_before < 0:
                            do_swap = e1 < e0
                        else:
                            do_swap = (lw_after - lw_before >= 0.0) or (
                                math.log(max(rng.random(), 1e-15)) < (lw_after - lw_before)
                            )
                        if do_swap:
                            islands[isl][r], islands[isl][r + 1] = islands[isl][r + 1], islands[isl][r]
                            energies[isl, r], energies[isl, r + 1] = energies[isl, r + 1], energies[isl, r]
                            swap_accepts[r] += 1.0

        # Robbins-Monro (1951) horizon adaptation during first half of evolution (locked afterwards!)
        mean_swap = float(np.sum(swap_accepts) / max(np.sum(swap_trials), 1.0))
        if config.use_robbins_monro and epoch < config.n_epochs // 2:
            rm_step += 1
            step_size = 0.85 / (rm_step + 2.0)
            for r in range(n_rep - 1):
                rate_r = float(swap_accepts[r] / max(swap_trials[r], 1.0))
                theta_ratios[r] = float(np.clip(theta_ratios[r] + step_size * (rate_r - 0.30), 0.15, 1.8))

        # Update island elites & Meta-Droplet peer credibility weights
        new_elites: List[BitObserver] = []
        elite_base_e: List[float] = []
        for isl in range(n_islands):
            best_r = int(np.argmin(energies[isl]))
            obs_e = get_observer(islands[isl][best_r])
            new_elites.append(obs_e)
            be = obs_e.base_mdl_energy(blackboard if config.use_blackboard else None, config.lambda_data)
            elite_base_e.append(be)
            if be < best_overall_base:
                best_overall_base = be
                best_overall_obs = obs_e
            # Keep cold replica 0 anchored to island's best discovery for next epoch
            if best_r != 0:
                islands[isl][0] = islands[isl][best_r]

        peer_elites = new_elites
        # Meta-Droplet credibility weights w_j = [1 - (E_j - E_min) / H_peer]_+^2
        e_min_el = min(elite_base_e)
        h_peer = max(25.0, 0.05 * vac_mdl)
        raw_w = np.array(
            [max(0.0, 1.0 - (ej - e_min_el) / h_peer) ** 2 for ej in elite_base_e],
            dtype=np.float64,
        )
        if np.sum(raw_w) > 0:
            peer_weights = raw_w / np.sum(raw_w)
        else:
            peer_weights = np.full(n_islands, 1.0 / n_islands, dtype=np.float64)

        # Compute epoch peer conditional & free-running generative falsification metrics
        cond_fals_list: List[float] = []
        gen_fals_list: List[float] = []
        best_probs = best_overall_obs.predict_probs(train_u8, start=eval_start)
        for j, critic in enumerate(peer_elites):
            if critic.dag != best_overall_obs.dag and peer_weights[j] > 0:
                cond_fals_list.append(
                    peer_conditional_falsification(critic, best_probs, train_u8, eval_start)
                )
            gen_fals_list.append(
                peer_generative_falsification(
                    critic, best_overall_obs, train_u8, eval_start, rng, gen_len=min(1200, len(train_u8))
                )
            )
        mean_cond_f = float(np.mean(cond_fals_list)) if cond_fals_list else 0.0
        mean_gen_f = float(np.mean(gen_fals_list)) if gen_fals_list else 0.0

        # Meta-Simmy Two-Part Blackboard Extraction across surviving society
        bb_dE = 0.0
        if config.use_blackboard:
            surviving_dags = [
                peer_elites[j].dag for j in range(n_islands) if peer_weights[j] > 0.0
            ]
            # Also include replica-1 unique surviving structures
            for isl in range(n_islands):
                if n_rep > 1 and islands[isl][1] not in surviving_dags:
                    surviving_dags.append(islands[isl][1])
            new_bb, bb_dE = extract_meta_simmy_blackboard(surviving_dags, blackboard)
            blackboard = new_bb
            # Re-score best_overall_base under updated blackboard
            best_overall_base = best_overall_obs.base_mdl_energy(blackboard, config.lambda_data)

        lor = best_overall_obs.lorentzian_report()
        snap = EpochSnapshot(
            epoch=epoch,
            best_base_mdl=float(best_overall_base),
            best_total_energy=float(best_overall_base + config.lambda_peer * mean_cond_f + config.lambda_gen * mean_gen_f),
            best_dag_str=best_overall_obs.dag.describe(),
            best_d_active=lor.d_active,
            best_active_taps=best_overall_obs.dag.active_taps(),
            best_log_t=lor.log_surviving_mass_t,
            best_c_nu=lor.causal_speed_c,
            mean_peer_falsification=mean_cond_f,
            mean_gen_falsification=mean_gen_f,
            blackboard_entries=blackboard.num_entries(),
            blackboard_dE=bb_dE,
            swap_rate=mean_swap,
            amputated_proposals=amputated,
            total_proposals=total_props,
        )
        history.append(snap)

        if abs(bb_dE) < 1e-6 and mean_cond_f < 1e-6 and epoch > 0 and history[-1].best_dag_str == history[-2].best_dag_str:
            stable_epochs += 1
        else:
            stable_epochs = 0

    train_bpb = best_overall_obs.evaluate_oos_bits_per_bit(train_u8, start=eval_start)
    oos_bpb = best_overall_obs.evaluate_oos_bits_per_bit(test_u8, start=eval_start)
    final_gen_f = history[-1].mean_gen_falsification if history else 0.0

    return GenesisResult(
        config=config,
        best_observer=best_overall_obs,
        island_elites=peer_elites,
        blackboard=blackboard,
        history=history,
        fixed_point_reached=(stable_epochs >= 2),
        train_bits_per_bit=train_bpb,
        oos_bits_per_bit=oos_bpb,
        vacuum_oos_bits_per_bit=vac_oos,
        best_base_mdl=best_overall_obs.base_mdl_energy(None, config.lambda_data),
        vacuum_mdl=vac_mdl,
        final_gen_falsification=final_gen_f,
    )
