"""Minimal Self-Delimiting Bit-Observer DAG (Postulate I).

An Observer O = (G, theta) combines:
  - G: finite structural DAG of lag-taps, recurrent state bits, and minimal Boolean gates
       mapping past bits b_{<t} to an observable state index c_t in {0, ..., 2^q - 1}.
  - theta: continuous Hellinger angles phi_s in (0, pi/2) on M_G = prod_s S^1_+(2),
           fitted analytically via the self-dual (nu = 1/2) Unnormalized Droplet.

Tri-Role Unity:
  1. Sequential predictor: p_O(b_t = 1 | b_{<t})
  2. Generative simulator: B_tilde ~ O (free-running roll-out)
  3. Measuring instrument: C_G maps any bitstream X to empirical state-emission counts
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .toi_geometry import (
    LorentzianConeReport,
    droplet_1d_mass_and_barycenter,
    hellinger_div_bern,
    kt_code_length_array_bits,
    lorentzian_cone_diagnostics,
)

# Minimal functionally complete Boolean gate set (COPY=0, NOT=1, XOR=2, AND=3, NOR=4, OR=5)
GATE_NAMES = ("COPY", "NOT", "XOR", "AND", "NOR", "OR")
OP_COPY, OP_NOT, OP_XOR, OP_AND, OP_NOR, OP_OR = 0, 1, 2, 3, 4, 5
BINARY_OPS = (OP_XOR, OP_AND, OP_NOR, OP_OR)
UNARY_OPS = (OP_NOT,)

_KERNEL_LIB: Optional[ctypes.CDLL] = None
_KERNEL_TRIED = False


def _load_fast_kernel() -> Optional[ctypes.CDLL]:
    """Compile (once) and load libfast_kernel.so via gcc -O3 if available."""
    global _KERNEL_LIB, _KERNEL_TRIED
    if _KERNEL_TRIED:
        return _KERNEL_LIB
    _KERNEL_TRIED = True
    pkg_dir = Path(__file__).resolve().parent
    c_src = pkg_dir / "fast_kernel.c"
    so_path = pkg_dir / "libfast_kernel.so"
    if not so_path.exists() or so_path.stat().st_mtime < c_src.stat().st_mtime:
        try:
            subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", str(c_src), "-o", str(so_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            _KERNEL_LIB = None
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        i32_p = ctypes.POINTER(ctypes.c_int)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        f64_p = ctypes.POINTER(ctypes.c_double)
        lib.run_observer_stream.argtypes = [
            u8_p, ctypes.c_int, ctypes.c_int,
            i32_p, ctypes.c_int, ctypes.c_int,
            i32_p, i32_p, i32_p, ctypes.c_int,
            i32_p, ctypes.c_int, i32_p,
            i32_p, i32_p, i32_p,
        ]
        lib.run_observer_stream.restype = None

        lib.generate_observer_stream.argtypes = [
            ctypes.c_int, ctypes.c_int, u8_p,
            i32_p, ctypes.c_int, ctypes.c_int,
            i32_p, i32_p, i32_p, ctypes.c_int,
            i32_p, ctypes.c_int, i32_p,
            f64_p, f64_p, u8_p,
        ]
        lib.generate_observer_stream.restype = None
        _KERNEL_LIB = lib
    except Exception:
        _KERNEL_LIB = None
    return _KERNEL_LIB


def elias_omega_approx_bits(n: int) -> float:
    """Rissanen universal code length l*(n) for positive integer n >= 1 (in bits)."""
    if n <= 1:
        return 1.5
    lg = math.log2(float(n))
    return 1.5 + lg + 2.0 * math.log2(max(lg, 1.0) + 1.0)


@dataclass(frozen=True)
class GateNode:
    op: int      # 0..5
    in1: int     # wire index < current wire index
    in2: int     # wire index < current wire index (equals in1 for unary ops)

    def label(self) -> str:
        name = GATE_NAMES[self.op]
        if self.op in (OP_COPY, OP_NOT):
            return f"{name}(w{self.in1})"
        return f"{name}(w{self.in1},w{self.in2})"


@dataclass
class Blackboard:
    """Shared Meta-Simmy Two-Part MDL Library T_BB across competing observers.

    Stores recurring discovered primitives:
      - lag_macros: reusable lag tuples (e.g. spatial stride (1, 7) or (1, 4, 16))
      - gate_macros: reusable canonical Boolean gate motifs (e.g. parity update)
    A macro enters T_BB iff the bits saved across the surviving observer society
    strictly exceed its blackboard declaration length L(macro).
    """

    lag_macros: List[Tuple[int, ...]] = field(default_factory=list)
    gate_macros: List[Tuple[Tuple[int, int, int], ...]] = field(default_factory=list)

    def definition_bits(self) -> float:
        bits = 0.0
        for lm in self.lag_macros:
            bits += 2.0 + sum(elias_omega_approx_bits(l) for l in lm)
        for gm in self.gate_macros:
            bits += 2.0 + len(gm) * 5.0
        return bits

    def num_entries(self) -> int:
        return len(self.lag_macros) + len(self.gate_macros)

    def ref_bits(self) -> float:
        return 1.0 + math.log2(max(self.num_entries(), 1) + 1.0)

    def copy(self) -> "Blackboard":
        return Blackboard(
            lag_macros=list(self.lag_macros),
            gate_macros=list(self.gate_macros),
        )

    def signature(self) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[Tuple[int, int, int], ...], ...]]:
        return (tuple(sorted(self.lag_macros)), tuple(sorted(self.gate_macros)))


@dataclass(frozen=True)
class ObserverDAG:
    """Immutable self-delimiting bit-observer DAG G in G_0."""

    taps: Tuple[int, ...]               # positive lags (sorted deduplicated)
    n_state: int                        # recurrent state bits m in {0, 1, 2}
    gates: Tuple[GateNode, ...]         # topological Boolean gate DAG
    obs_wires: Tuple[int, ...]          # wires defining observable state c_t (len q -> 2^q states)
    next_state_wires: Tuple[int, ...]   # length == n_state

    @staticmethod
    def vacuum() -> "ObserverDAG":
        """Zero-assumption vacuum seed M_0 = S^1_+(2): 1 biased coin, 0 taps, 0 states."""
        return ObserverDAG(taps=(), n_state=0, gates=(), obs_wires=(), next_state_wires=())

    @property
    def n_taps(self) -> int:
        return len(self.taps)

    @property
    def n_gates(self) -> int:
        return len(self.gates)

    @property
    def n_obs_bits(self) -> int:
        return len(self.obs_wires)

    @property
    def n_obs_states(self) -> int:
        return 1 << len(self.obs_wires)

    @property
    def total_wires(self) -> int:
        return len(self.taps) + self.n_state + len(self.gates)

    @property
    def max_lag(self) -> int:
        return max(self.taps) if self.taps else 0

    def is_valid(self) -> bool:
        if self.n_state < 0 or self.n_state > 2:
            return False
        if len(self.next_state_wires) != self.n_state:
            return False
        if len(self.obs_wires) > 4:
            return False
        if any(l <= 0 for l in self.taps):
            return False
        n_base = len(self.taps) + self.n_state
        for idx, g in enumerate(self.gates):
            avail = n_base + idx
            if g.op < 0 or g.op >= len(GATE_NAMES):
                return False
            if g.in1 < 0 or g.in1 >= avail or g.in2 < 0 or g.in2 >= avail:
                return False
        tot = self.total_wires
        if any(w < 0 or w >= tot for w in self.obs_wires):
            return False
        if any(w < 0 or w >= tot for w in self.next_state_wires):
            return False
        return True

    def active_taps(self) -> Tuple[int, ...]:
        """Return subset of taps actually reachable from obs_wires or next_state_wires."""
        needed = set(self.obs_wires) | set(self.next_state_wires)
        n_base = len(self.taps) + self.n_state
        changed = True
        while changed:
            changed = False
            for idx in range(len(self.gates) - 1, -1, -1):
                w = n_base + idx
                if w in needed:
                    g = self.gates[idx]
                    if g.in1 not in needed:
                        needed.add(g.in1)
                        changed = True
                    if g.op not in (OP_COPY, OP_NOT) and g.in2 not in needed:
                        needed.add(g.in2)
                        changed = True
        return tuple(self.taps[i] for i in range(len(self.taps)) if i in needed)

    def prune_dead_wires(self) -> "ObserverDAG":
        """Canonicalize DAG by removing unreachable gates and unused taps."""
        n_taps = len(self.taps)
        n_base = n_taps + self.n_state
        needed = set(self.obs_wires) | set(self.next_state_wires)
        changed = True
        while changed:
            changed = False
            for idx in range(len(self.gates) - 1, -1, -1):
                w = n_base + idx
                if w in needed:
                    g = self.gates[idx]
                    if g.in1 not in needed:
                        needed.add(g.in1)
                        changed = True
                    if g.op not in (OP_COPY, OP_NOT) and g.in2 not in needed:
                        needed.add(g.in2)
                        changed = True

        kept_taps_idx = [i for i in range(n_taps) if i in needed]
        # Keep state bits only if referenced in obs_wires or gates or non-trivial loop
        kept_state_idx = [i for i in range(self.n_state) if (n_taps + i) in needed]
        kept_gates_idx = [i for i in range(len(self.gates)) if (n_base + i) in needed]

        # Re-index wires cleanly
        old_to_new: Dict[int, int] = {}
        new_taps = []
        for new_i, old_i in enumerate(kept_taps_idx):
            old_to_new[old_i] = new_i
            new_taps.append(self.taps[old_i])
        offset = len(new_taps)
        for new_i, old_s in enumerate(kept_state_idx):
            old_to_new[n_taps + old_s] = offset + new_i
        offset += len(kept_state_idx)

        new_gates: List[GateNode] = []
        for new_g_i, old_g_i in enumerate(kept_gates_idx):
            g = self.gates[old_g_i]
            in1 = old_to_new[g.in1]
            in2 = in1 if g.op in (OP_COPY, OP_NOT) else old_to_new[g.in2]
            if g.op in (OP_XOR, OP_AND, OP_NOR, OP_OR) and in2 < in1:
                in1, in2 = in2, in1
            new_gates.append(GateNode(g.op, in1, in2))
            old_to_new[n_base + old_g_i] = offset + new_g_i

        # Deduplicate obs_wires preserving order
        new_obs: List[int] = []
        for w in self.obs_wires:
            nw = old_to_new[w]
            if nw not in new_obs:
                new_obs.append(nw)
        new_next_state = tuple(old_to_new[self.next_state_wires[old_s]] for old_s in kept_state_idx)

        return ObserverDAG(
            taps=tuple(new_taps),
            n_state=len(kept_state_idx),
            gates=tuple(new_gates),
            obs_wires=tuple(new_obs),
            next_state_wires=new_next_state,
        )

    def description_length_bits(self, blackboard: Optional[Blackboard] = None) -> float:
        """Exact self-delimiting Two-Part MDL structural length L(G | T_BB) in bits."""
        # Header: (n_taps, n_state, n_gates, n_obs_bits)
        bits = 2.0
        # 1. Taps cost (with Meta-Simmy Blackboard macro matching)
        remaining_taps = list(self.taps)
        if blackboard is not None and blackboard.lag_macros and remaining_taps:
            # Greedy longest-match cover of taps by blackboard lag stencils
            rem_set = set(remaining_taps)
            ref_cost = blackboard.ref_bits()
            for macro in sorted(blackboard.lag_macros, key=len, reverse=True):
                mset = set(macro)
                if mset.issubset(rem_set):
                    raw_cost = sum(elias_omega_approx_bits(l) for l in macro)
                    if ref_cost < raw_cost:
                        bits += ref_cost
                        rem_set -= mset
            remaining_taps = sorted(rem_set)
        for lag in remaining_taps:
            bits += elias_omega_approx_bits(lag)

        # 2. Recurrent state bit declarations
        if self.n_state > 0:
            bits += 2.0 * self.n_state

        # 3. Boolean gates (with Blackboard motif matching)
        n_base = len(self.taps) + self.n_state
        op_bits = math.log2(len(GATE_NAMES))
        gate_sig = tuple((g.op, g.in1, g.in2) for g in self.gates)
        used_gate_macro = False
        if blackboard is not None and blackboard.gate_macros and gate_sig:
            for gm in blackboard.gate_macros:
                if gm == gate_sig:
                    raw_g = sum(
                        op_bits + (1.0 if g.op in (OP_COPY, OP_NOT) else 2.0) * math.log2(max(n_base + i, 2))
                        for i, g in enumerate(self.gates)
                    )
                    if blackboard.ref_bits() < raw_g:
                        bits += blackboard.ref_bits()
                        used_gate_macro = True
                        break
        if not used_gate_macro:
            for i, g in enumerate(self.gates):
                avail = max(n_base + i, 2)
                w_bits = math.log2(avail)
                arity = 1 if g.op in (OP_COPY, OP_NOT) else 2
                bits += op_bits + arity * w_bits

        # 4. Observable context wire selection & next-state wire selection
        tot = max(self.total_wires, 2)
        if self.obs_wires:
            bits += len(self.obs_wires) * (1.0 + math.log2(tot))
        if self.next_state_wires:
            bits += len(self.next_state_wires) * math.log2(tot)

        return float(bits)

    def describe(self) -> str:
        if not self.taps and self.n_state == 0 and not self.gates and not self.obs_wires:
            return "M0_VacuumCoin(d=1)"
        parts = []
        if self.taps:
            parts.append(f"taps={list(self.taps)}")
        if self.n_state:
            parts.append(f"state={self.n_state}->w{list(self.next_state_wires)}")
        if self.gates:
            g_str = ",".join(
                f"w{len(self.taps)+self.n_state+i}={g.label()}" for i, g in enumerate(self.gates)
            )
            parts.append(f"gates=[{g_str}]")
        parts.append(f"obs=w{list(self.obs_wires)}(|S|={self.n_obs_states})")
        return "Observer(" + "; ".join(parts) + ")"


class BitObserver:
    """Fitted Epistemic Observer O = (G, theta) with Tri-Role TOI operations."""

    def __init__(self, dag: ObserverDAG, eval_start: int = 64):
        self.dag = dag
        self.eval_start = eval_start
        self.n0: np.ndarray = np.zeros(dag.n_obs_states, dtype=np.int32)
        self.n1: np.ndarray = np.zeros(dag.n_obs_states, dtype=np.int32)
        self.p1_droplet: np.ndarray = np.full(dag.n_obs_states, 0.5, dtype=np.float64)
        self.state_masses: np.ndarray = np.full(dag.n_obs_states, math.pi, dtype=np.float64)
        self.horizon_angles: np.ndarray = np.full(dag.n_obs_states, math.pi / 2.0, dtype=np.float64)
        self.train_states: Optional[np.ndarray] = None
        self.kt_bits: float = 0.0
        self.fitted: bool = False

    def _run_dag(self, bits: np.ndarray, start: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(bits)
        n_states = self.dag.n_obs_states
        # Ultra-fast path for vacuum coin (0 obs wires)
        if self.dag.n_obs_bits == 0:
            states = np.zeros(n, dtype=np.int32)
            sl = bits[start:]
            c1 = int(np.sum(sl))
            c0 = int(len(sl) - c1)
            return states, np.array([c0], dtype=np.int32), np.array([c1], dtype=np.int32)

        # Ultra-fast NumPy vectorized path when n_state == 0 (pure feed-forward lag+gate DAG)
        if self.dag.n_state == 0:
            n_eval = max(0, n - start)
            if n_eval == 0:
                return (
                    np.zeros(n, dtype=np.int32),
                    np.zeros(n_states, dtype=np.int32),
                    np.zeros(n_states, dtype=np.int32),
                )
            wires: List[np.ndarray] = []
            for lag in self.dag.taps:
                if start >= lag:
                    wires.append(bits[start - lag : n - lag])
                else:
                    arr = np.zeros(n_eval, dtype=np.uint8)
                    valid = n_eval - (lag - start)
                    if valid > 0:
                        arr[lag - start :] = bits[:valid]
                    wires.append(arr)
            for g in self.dag.gates:
                a = wires[g.in1]
                if g.op == OP_COPY:
                    wires.append(a)
                elif g.op == OP_NOT:
                    wires.append(a ^ 1)
                elif g.op == OP_XOR:
                    wires.append(a ^ wires[g.in2])
                elif g.op == OP_AND:
                    wires.append(a & wires[g.in2])
                elif g.op == OP_NOR:
                    wires.append((a | wires[g.in2]) ^ 1)
                elif g.op == OP_OR:
                    wires.append(a | wires[g.in2])

            obs_slice = np.zeros(n_eval, dtype=np.int32)
            for w in self.dag.obs_wires:
                obs_slice = (obs_slice << 1) | wires[w].astype(np.int32)

            states = np.zeros(n, dtype=np.int32)
            states[start:] = obs_slice
            y = bits[start:].astype(np.int32)
            n1 = np.bincount(obs_slice, weights=y, minlength=n_states).astype(np.int32)
            tot = np.bincount(obs_slice, minlength=n_states).astype(np.int32)
            n0 = tot - n1
            return states, n0, n1

        # Recurrent path (n_state > 0): use compiled C kernel if available!
        lib = _load_fast_kernel()
        bits_u8 = np.ascontiguousarray(bits, dtype=np.uint8)
        states = np.zeros(n, dtype=np.int32)
        n0 = np.zeros(n_states, dtype=np.int32)
        n1 = np.zeros(n_states, dtype=np.int32)

        if lib is not None:
            taps_arr = np.ascontiguousarray(self.dag.taps, dtype=np.int32)
            ops_arr = np.ascontiguousarray([g.op for g in self.dag.gates], dtype=np.int32)
            in1_arr = np.ascontiguousarray([g.in1 for g in self.dag.gates], dtype=np.int32)
            in2_arr = np.ascontiguousarray([g.in2 for g in self.dag.gates], dtype=np.int32)
            obs_arr = np.ascontiguousarray(self.dag.obs_wires, dtype=np.int32)
            ns_arr = np.ascontiguousarray(self.dag.next_state_wires, dtype=np.int32)

            def _ptr(arr: np.ndarray):
                return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if arr.size > 0 else ctypes.POINTER(ctypes.c_int)()

            lib.run_observer_stream(
                bits_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int(n),
                ctypes.c_int(start),
                _ptr(taps_arr),
                ctypes.c_int(len(taps_arr)),
                ctypes.c_int(self.dag.n_state),
                _ptr(ops_arr),
                _ptr(in1_arr),
                _ptr(in2_arr),
                ctypes.c_int(len(ops_arr)),
                _ptr(obs_arr),
                ctypes.c_int(len(obs_arr)),
                _ptr(ns_arr),
                states.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                n0.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                n1.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            )
            return states, n0, n1

        # Pure Python fallback for recurrent DAG
        n_taps = len(self.dag.taps)
        state = [0] * self.dag.n_state
        wires_py = [0] * self.dag.total_wires
        for t in range(start, n):
            w = 0
            for lag in self.dag.taps:
                idx = t - lag
                wires_py[w] = int(bits_u8[idx]) if idx >= 0 else 0
                w += 1
            for k in range(self.dag.n_state):
                wires_py[w] = state[k]
                w += 1
            for g in self.dag.gates:
                a = wires_py[g.in1]
                b = wires_py[g.in2]
                if g.op == OP_COPY:
                    wires_py[w] = a
                elif g.op == OP_NOT:
                    wires_py[w] = a ^ 1
                elif g.op == OP_XOR:
                    wires_py[w] = a ^ b
                elif g.op == OP_AND:
                    wires_py[w] = a & b
                elif g.op == OP_NOR:
                    wires_py[w] = (a | b) ^ 1
                else:
                    wires_py[w] = a | b
                w += 1
            obs_idx = 0
            for ow in self.dag.obs_wires:
                obs_idx = (obs_idx << 1) | wires_py[ow]
            states[t] = obs_idx
            if bits_u8[t]:
                n1[obs_idx] += 1
            else:
                n0[obs_idx] += 1
            state = [wires_py[nw] for nw in self.dag.next_state_wires]
        return states, n0, n1

    def fit(self, bits: np.ndarray, store_states: bool = True) -> "BitObserver":
        """Fit continuous Hellinger Droplet parameters theta on M_G from bits."""
        start = max(self.eval_start, self.dag.max_lag)
        states, n0, n1 = self._run_dag(bits, start)
        self.n0 = n0
        self.n1 = n1
        self.kt_bits = kt_code_length_array_bits(n0, n1)
        for s in range(self.dag.n_obs_states):
            mass, p1, dphi, _ = droplet_1d_mass_and_barycenter(int(n0[s]), int(n1[s]))
            self.state_masses[s] = mass
            self.p1_droplet[s] = p1
            self.horizon_angles[s] = dphi
        self.train_states = states if store_states else None
        self.fitted = True
        return self

    def predict_probs(self, bits: np.ndarray, start: Optional[int] = None) -> np.ndarray:
        """Role 1: Sequential predictive probabilities p_O(b_t = 1 | b_{<t}) for t >= start."""
        st = self.eval_start if start is None else start
        states, _, _ = self._run_dag(bits, st)
        probs = self.p1_droplet[states]
        return probs

    def evaluate_oos_bits_per_bit(self, test_bits: np.ndarray, start: Optional[int] = None) -> float:
        """Strict out-of-sample cross-entropy (bits per bit) on unseen test_bits."""
        st = max(self.eval_start, self.dag.max_lag) if start is None else start
        probs = self.predict_probs(test_bits, start=st)[st:]
        y = test_bits[st:].astype(np.float64)
        p = np.clip(probs, 1e-9, 1.0 - 1e-9)
        nll = -(y * np.log2(p) + (1.0 - y) * np.log2(1.0 - p))
        return float(np.mean(nll))

    def generate_stream(
        self,
        length: int,
        seed_prefix: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Role 2: Free-running generative roll-out B_tilde ~ O."""
        if rng is None:
            rng = np.random.default_rng(0)
        start = max(self.eval_start, self.dag.max_lag)
        if seed_prefix is None or len(seed_prefix) < start:
            prefix = rng.integers(0, 2, size=start, dtype=np.uint8)
        else:
            prefix = np.ascontiguousarray(seed_prefix[:start], dtype=np.uint8)
        u_rand = np.ascontiguousarray(rng.random(length), dtype=np.float64)

        if self.dag.n_obs_bits == 0:
            out = (u_rand < self.p1_droplet[0]).astype(np.uint8)
            out[:start] = prefix[: min(start, length)]
            return out

        lib = _load_fast_kernel()
        out = np.zeros(length, dtype=np.uint8)
        if lib is not None:
            taps_arr = np.ascontiguousarray(self.dag.taps, dtype=np.int32)
            ops_arr = np.ascontiguousarray([g.op for g in self.dag.gates], dtype=np.int32)
            in1_arr = np.ascontiguousarray([g.in1 for g in self.dag.gates], dtype=np.int32)
            in2_arr = np.ascontiguousarray([g.in2 for g in self.dag.gates], dtype=np.int32)
            obs_arr = np.ascontiguousarray(self.dag.obs_wires, dtype=np.int32)
            ns_arr = np.ascontiguousarray(self.dag.next_state_wires, dtype=np.int32)
            p1_arr = np.ascontiguousarray(self.p1_droplet, dtype=np.float64)

            def _ptr(arr: np.ndarray):
                return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if arr.size > 0 else ctypes.POINTER(ctypes.c_int)()

            lib.generate_observer_stream(
                ctypes.c_int(length),
                ctypes.c_int(start),
                prefix.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                _ptr(taps_arr),
                ctypes.c_int(len(taps_arr)),
                ctypes.c_int(self.dag.n_state),
                _ptr(ops_arr),
                _ptr(in1_arr),
                _ptr(in2_arr),
                ctypes.c_int(len(ops_arr)),
                _ptr(obs_arr),
                ctypes.c_int(len(obs_arr)),
                _ptr(ns_arr),
                p1_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                u_rand.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            return out

        # Pure Python fallback
        out[: min(start, length)] = prefix[: min(start, length)]
        state = [0] * self.dag.n_state
        wires_py = [0] * self.dag.total_wires
        for t in range(start, length):
            w = 0
            for lag in self.dag.taps:
                wires_py[w] = int(out[t - lag]) if t >= lag else 0
                w += 1
            for k in range(self.dag.n_state):
                wires_py[w] = state[k]
                w += 1
            for g in self.dag.gates:
                a = wires_py[g.in1]
                b = wires_py[g.in2]
                if g.op == OP_COPY:
                    wires_py[w] = a
                elif g.op == OP_NOT:
                    wires_py[w] = a ^ 1
                elif g.op == OP_XOR:
                    wires_py[w] = a ^ b
                elif g.op == OP_AND:
                    wires_py[w] = a & b
                elif g.op == OP_NOR:
                    wires_py[w] = (a | b) ^ 1
                else:
                    wires_py[w] = a | b
                w += 1
            obs_idx = 0
            for ow in self.dag.obs_wires:
                obs_idx = (obs_idx << 1) | wires_py[ow]
            out[t] = 1 if u_rand[t] < self.p1_droplet[obs_idx] else 0
            state = [wires_py[nw] for nw in self.dag.next_state_wires]
        return out

    def observe_empirical(self, bits: np.ndarray, start: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Role 3: Measuring instrument C_G extracting empirical counts (n0, n1) on any bitstream."""
        st = self.eval_start if start is None else start
        return self._run_dag(bits, st)

    def lorentzian_report(self) -> LorentzianConeReport:
        """Exact TOI (1, d) Lorentzian spacetime diagnostics on M_G."""
        counts = [(int(self.n0[s]), int(self.n1[s])) for s in range(self.dag.n_obs_states)]
        return lorentzian_cone_diagnostics(counts, nu=0.5)

    def base_mdl_energy(self, blackboard: Optional[Blackboard] = None, lambda_data: float = 1.0) -> float:
        """Two-part Rissanen MDL + exact KT/CIC Information-Volume energy on B (bits)."""
        l_struct = self.dag.description_length_bits(blackboard)
        # Penalize empty/unreachable allocated states mildly by their log2(pi) volume
        empty_states = int(np.sum((self.n0 + self.n1) == 0))
        empty_vol_bits = empty_states * math.log2(math.pi)
        return float(l_struct + empty_vol_bits + lambda_data * self.kt_bits)


def peer_conditional_falsification(
    critic: BitObserver,
    target_probs: np.ndarray,
    bits: np.ndarray,
    eval_start: int,
) -> float:
    """Zero-variance Conditional Sufficiency Hellinger scrutiny F^{cond}_{critic -> target}(B).

    Measures whether `critic`'s observable states s in S_critic expose systematic residual
    misspecification in `target`'s predictions on B:
        raw = sum_s |T_critic(s)| * I_{1/2}(Bern(mean p_target | s) : Bern(emp q_B | s))
    Subtracts the exact null chi-square/Hellinger degrees-of-freedom bias (active_states)
    and clamps at 0 so true models incur ZERO spurious penalty on finite noise!
    """
    if critic.train_states is None:
        states, n0, n1 = critic.observe_empirical(bits, start=eval_start)
    else:
        states = critic.train_states
        n0 = critic.n0
        n1 = critic.n1

    s_slice = states[eval_start:]
    p_slice = target_probs[eval_start:]
    n_states = critic.dag.n_obs_states

    tot = (n0 + n1).astype(np.float64)
    active = tot > 0
    if not np.any(active):
        return 0.0

    sum_p = np.bincount(s_slice, weights=p_slice, minlength=n_states)
    raw = 0.0
    n_active = 0
    for s in range(n_states):
        ns = tot[s]
        if ns > 0:
            n_active += 1
            q_emp = float(n1[s]) / ns
            q_pred = float(sum_p[s]) / ns
            raw += ns * hellinger_div_bern(q_pred, q_emp)

    # Under true null: E[n_s * I_{1/2}(p_true : q_hat)] = 1/2 per state (since I_{1/2} ~ 0.5 * chi^2_1 / n_s)
    # Subtract conservative 1.0 * n_active null floor so only genuine (>2 sigma) falsifications fire!
    return float(max(0.0, raw - 1.0 * n_active))


def peer_generative_falsification(
    critic: BitObserver,
    target: BitObserver,
    bits: np.ndarray,
    eval_start: int,
    rng: np.random.Generator,
    gen_len: int = 1200,
) -> float:
    """Role 2 vs Role 3: Free-running Generative Turing Test F^{gen}_{critic -> target}.

    Target generates a synthetic bitstring B_tilde ~ target; critic applies its own
    measuring partition C_critic to both B and B_tilde and measures the self-dual
    Hellinger divergence between their joint (state, next-bit) distributions.
    """
    synth = target.generate_stream(gen_len, seed_prefix=bits[:eval_start], rng=rng)
    _, sn0, sn1 = critic.observe_empirical(synth, start=eval_start)
    # Compare joint 2*|S| empirical distributions on B vs synth
    real_counts = np.concatenate([critic.n0, critic.n1]).astype(np.float64)
    synth_counts = np.concatenate([sn0, sn1]).astype(np.float64)
    n_r = float(np.sum(real_counts))
    n_s = float(np.sum(synth_counts))
    if n_r <= 0 or n_s <= 0:
        return 0.0
    p_r = real_counts / n_r
    p_s = synth_counts / n_s
    diff = np.sqrt(p_r) - np.sqrt(p_s)
    hell_sq = float(2.0 * np.dot(diff, diff))  # in [0, 4]
    # Effective sample size for two-sample test
    n_eff = (n_r * n_s) / (n_r + n_s)
    dof = max(1, int(np.sum((real_counts + synth_counts) > 0)) - 1)
    # Null expectation of n_eff * I_{1/2} is ~0.5 * dof; clamp at 1.0 * dof
    return float(max(0.0, n_eff * hell_sq - 1.0 * dof))
