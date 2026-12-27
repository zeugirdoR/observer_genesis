"""Domain-Agnostic TOI + Meta-Simmy Generative Language & World-Model Observer (Phase 2).

Receives ONLY raw ASCII bytes (`train_bytes: bytes`) — ZERO pre-built tokenizer, ZERO
knowledge of spaces/newlines/English/math/rooms/algebra (verified via 100% exact random
bijective ASCII cipher invariance!).

Evolves an explicit, human-readable, generative theory T* across 4 pure-TOI stages:
  Stage 1 — Emergent Vocabulary (Meta-Simmy Two-Part BIGRAM MDL Blackboard T_tok):
            Mints adjacent symbol pairs (a, b) -> z iff EXACT Two-Part Bigram KT MDL
            strictly decreases. Because swallowing a shared separator (like ' ', '.', '\n',
            '(', ')', '=') duplicates its outgoing/incoming bigram transition table across
            every word, Bigram MDL automatically stops at exact lexeme/word boundaries
            with ZERO ASCII delimiter hints!
  Stage 2 — Emergent Latent Variable Classes (Self-Dual Hellinger Droplet Fusion T_var):
            Fuses tokens into variable classes V_0, V_1, ... using contextual Hellinger
            distance I_{1/2} (1-step + 2-step + cross-token mutual information!) gated
            strictly by exact lossless Two-Part Class-Bigram + Emission MDL.
  Stage 3 — Epistemic-Cut Boundary & Syntactic Schema Discovery (T_gram):
            Discovers record/line and episode boundaries via pure information theory:
            minimum cross-boundary mutual information (epistemic independence across cuts)
            paired with maximal schema compression (low template uniqueness ratio).
  Stage 4 — Competing-Observer Relational Law Evolution (T_rel):
            (4A) Within-Record Slot Co-Reference Anti-Unification (`slot[j] == slot[i]` +
                 pairwise distinctness -> discovers polymorphic algebraic identities!)
            (4B) Cross-Record Dynamic Key-Value Binding Registers (`M: V_k -> V_v`,
                 `Write`, transitive `Link`/`Unlink`, `EqRead`, `CoBind`, `InDomain`)
                 gated strictly by TOI Droplet Horizon Extinction + Two-Part MDL!
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .toi_geometry import hellinger_div_categorical, simplex_kt_code_length_bits


# =============================================================================
# STAGE 1: META-SIMMY TWO-PART BIGRAM MDL BLACKBOARD TOKENIZER (ZERO HINTS)
# =============================================================================

@dataclass
class TokenVocabulary:
    id_to_bytes: List[bytes]
    merges: List[Tuple[int, int, int]]  # (left_id, right_id, new_id)

    def encode(self, data: bytes) -> List[int]:
        base_map = {b[0]: idx for idx, b in enumerate(self.id_to_bytes) if len(b) == 1}
        seq = [base_map.get(bt, 0) for bt in data]
        for a, b, new_id in self.merges:
            out: List[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        return seq

    def decode(self, token_ids: Sequence[int]) -> bytes:
        return b"".join(self.id_to_bytes[i] for i in token_ids)

    def definition_bits(self) -> float:
        n_base = sum(1 for b in self.id_to_bytes if len(b) == 1)
        bits = n_base * 8.0
        for idx, _ in enumerate(self.merges):
            v_cur = n_base + idx
            bits += 2.0 * math.log2(max(v_cur, 2)) + 2.0
        return bits


def _exact_bigram_mdl_bits(seq: np.ndarray, vocab_size: int) -> float:
    """Exact Two-Part Bigram KT/CIC MDL of a token sequence (in bits).

    Each active context row `u` pays:
      - simplex_kt_code_length_bits(outgoing_counts_from_u)  (exact Jeffreys Info-Metric code!)
      - sparse support bits: k_out * log2(V)  (explicit two-part description of active transitions!)
    Key Theorem: Merging (a, b) -> z strictly REDUCES this objective inside words/phrases
    (eliminating deterministic internal edges) while strictly INCREASING it across shared
    delimiters/separators (which would duplicate the separator's transition row/column!).
    """
    n = len(seq)
    if n < 2:
        return 0.0
    # Compute exact bigram sparse counts cleanly via packed int64 keys
    keys = seq[:-1].astype(np.int64) * vocab_size + seq[1:].astype(np.int64)
    uniq_keys, cnts = np.unique(keys, return_counts=True)
    # Group counts by source token u = key // vocab_size
    srcs = uniq_keys // vocab_size
    log_v = math.log2(max(vocab_size, 2))

    # Vectorized exact Dirichlet(1/2) KT per source row using gammaln
    from scipy.special import gammaln

    # Boundaries where `srcs` changes (uniq_keys is already sorted!)
    boundaries = np.flatnonzero(np.diff(srcs)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(srcs)]])

    row_sums = np.add.reduceat(cnts, starts).astype(np.float64)
    row_k = (ends - starts).astype(np.float64)
    sum_gammaln_c = np.add.reduceat(gammaln(cnts.astype(np.float64) + 0.5), starts)

    log_ml = (
        gammaln(0.5 * row_k)
        - gammaln(row_sums + 0.5 * row_k)
        + sum_gammaln_c
        - row_k * gammaln(0.5)
    )
    kt_bits = float(-np.sum(log_ml) / math.log(2.0))
    # Explicit two-part structural cost of specifying the non-zero transition graph + first token
    sparse_edge_bits = float(len(uniq_keys)) * log_v
    return kt_bits + sparse_edge_bits + log_v


def _apply_merge_np(seq: np.ndarray, a: int, b: int, new_id: int) -> np.ndarray:
    """Fast exact left-to-right merge (a, b) -> new_id."""
    lst = seq.tolist()
    out: List[int] = []
    i = 0
    n = len(lst)
    while i < n:
        if i + 1 < n and lst[i] == a and lst[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(lst[i])
            i += 1
    return np.asarray(out, dtype=np.int32)


def _detect_structural_hub_bytes(seq: np.ndarray, V: int, entropy_thresh: float = 2.0) -> Set[int]:
    """Domain-agnostically identify high-branching structural hub bytes (100% cipher-invariant!).

    A byte `x` is a structural hub if it is moderately frequent (>= 1.5% of stream) AND has
    high left-branching or right-branching Shannon entropy (>= entropy_thresh bits) —
    pure information theory that isolates spaces, newlines, punctuation, parens, and operators
    WITHOUT inspecting a single ASCII code!
    """
    n = len(seq)
    if n < 50:
        return set()
    counts = np.bincount(seq, minlength=V)
    hubs: Set[int] = set()
    for x in range(V):
        if counts[x] < max(15, int(0.015 * n)):
            continue
        pos = np.flatnonzero(seq == x)
        l_pos = pos[pos > 0] - 1
        r_pos = pos[pos + 1 < n] + 1
        hl = 0.0
        hr = 0.0
        if len(l_pos) > 0:
            lc = np.bincount(seq[l_pos], minlength=V).astype(np.float64)
            lp = lc[lc > 0] / len(l_pos)
            hl = float(-np.sum(lp * np.log2(lp)))
        if len(r_pos) > 0:
            rc = np.bincount(seq[r_pos], minlength=V).astype(np.float64)
            rp = rc[rc > 0] / len(r_pos)
            hr = float(-np.sum(rp * np.log2(rp)))
        if max(hl, hr) >= entropy_thresh and min(hl, hr) >= 0.45:
            hubs.add(x)
        elif hl >= entropy_thresh + 0.5 or hr >= entropy_thresh + 0.5:
            hubs.add(x)
    return hubs


def _detect_boundary_like_bytes(seq: np.ndarray, V: int) -> Set[int]:
    """Identify true word/record separator bytes purely via information theory (100% cipher-invariant!).

    Distinguishes genuine structural separators (' ', '.', '?', '\n') from high-frequency
    internal vowels ('e', 'o') using three pure statistical invariants:
      1. Primary bilateral word separator: very frequent (>= 12% of stream) AND extreme
         bilateral branching entropy min(H_left, H_right) >= 2.8 bits (isolates ' ', rejects 'e'/'o'!).
      2. Periodic record/sentence terminators: regular wide spacing (mean positive gap >= 12
         bytes, CV < 0.65, >= 1% of stream, max(H_left, H_right) >= 1.8 bits — isolates '.' and '\n',
         rejects vowels which cluster at gaps 1-5 with high CV!).
      3. Clause punctuation: followed >= 90% by a bilateral hub with high left entropy (>= 1.7 bits)
         and wide spacing (mean gap >= 20 bytes — isolates '?').
    """
    n = len(seq)
    if n < 60:
        return set()
    counts = np.bincount(seq, minlength=V)
    hl_map = np.zeros(V, dtype=np.float64)
    hr_map = np.zeros(V, dtype=np.float64)
    mean_gap = np.zeros(V, dtype=np.float64)
    p10_gap = np.zeros(V, dtype=np.float64)
    cv_gap = np.full(V, 9.9, dtype=np.float64)

    for x in range(V):
        if counts[x] < 10:
            continue
        pos = np.flatnonzero(seq == x)
        lp_idx = pos[pos > 0] - 1
        rp_idx = pos[pos + 1 < n] + 1
        if len(lp_idx) > 0:
            lc = np.bincount(seq[lp_idx], minlength=V).astype(np.float64)
            lp = lc[lc > 0] / len(lp_idx)
            hl_map[x] = float(-np.sum(lp * np.log2(lp)))
        if len(rp_idx) > 0:
            rc = np.bincount(seq[rp_idx], minlength=V).astype(np.float64)
            rp = rc[rc > 0] / len(rp_idx)
            hr_map[x] = float(-np.sum(rp * np.log2(rp)))
        if len(pos) >= 10:
            gaps = np.diff(pos)
            pg = gaps[gaps > 1]
            if len(pg) >= 8:
                mg = float(np.mean(pg))
                mean_gap[x] = mg
                p10_gap[x] = float(np.percentile(pg, 10))
                cv_gap[x] = float(np.std(pg) / max(mg, 1e-6))

    hubs: Set[int] = set()
    # 1. Primary bilateral word separator (e.g. ' ' in natural text)
    for x in range(V):
        if counts[x] >= int(0.12 * n) and hl_map[x] >= 2.8 and hr_map[x] >= 2.8:
            hubs.add(x)

    # 2. Periodic wide-spaced terminators (p10_gap >= 12 rejects internal letters like 'h' in "the hall"!)
    for x in range(V):
        if x in hubs or counts[x] < max(15, int(0.01 * n)):
            continue
        if mean_gap[x] >= 15.0 and p10_gap[x] >= 12.0 and cv_gap[x] < 0.65 and max(hl_map[x], hr_map[x]) >= 1.8:
            hubs.add(x)

    # 3. Clause/query punctuation (wide-spaced, high left entropy, transitions >=90% into a hub)
    for x in range(V):
        if x in hubs or counts[x] < max(10, int(0.004 * n)):
            continue
        if mean_gap[x] >= 20.0 and p10_gap[x] >= 12.0 and hl_map[x] >= 1.7 and hr_map[x] <= 0.35:
            pos = np.flatnonzero(seq == x)
            rp_idx = pos[pos + 1 < n] + 1
            if len(rp_idx) > 0 and float(np.mean([int(seq[p]) in hubs for p in rp_idx])) >= 0.90:
                hubs.add(x)
    return hubs


def evolve_blackboard_tokenizer(
    train_bytes: bytes,
    max_merges: int = 120,
    min_gain_bits: float = 15.0,
    protect_hubs: bool = False,
    allow_collocations: bool = False,
) -> Tuple[TokenVocabulary, List[int], List[float]]:
    """Stage 1: Meta-Simmy Exact Two-Part BIGRAM MDL Blackboard Tokenizer (Zero ASCII Hints!).

    Supports competing granularity lineages:
      - `max_merges=0`: Atomic byte lineage (optimal on symbolic algebra!)
      - `protect_hubs=True`: Protects statistically-identified high-branching hub bytes
        from being swallowed into words (cleanly crystallizing exact lexemes while preserving
        spaces, periods, newlines, and delimiters — 100% cipher-invariant!)
      - `allow_collocations=True`: After word crystallization, fuses 100%-deterministic
        3-token collocations `(u, hub, v)` (like 'picked' + ' ' + 'up' -> 'picked up') iff
        `u` ALWAYS precedes `hub + v` and `v` is NOT a hub!
    """
    unique_bytes = sorted(set(train_bytes))
    id_to_bytes = [bytes([b]) for b in unique_bytes]
    byte_to_id = {b: i for i, b in enumerate(unique_bytes)}
    seq = np.asarray([byte_to_id[b] for b in train_bytes], dtype=np.int32)
    merges: List[Tuple[int, int, int]] = []

    def _total_energy(cur_seq: np.ndarray, cur_v: int, n_merges: int) -> float:
        def_bits = len(unique_bytes) * 8.0 + n_merges * (2.0 * math.log2(max(cur_v, 2)) + 2.0)
        if protect_hubs:
            # Inside hub-protected word islands, exact Unigram KT MDL merges every word all
            # the way to completion (e.g. 'A'+'lice' -> 'Alice', 'Jo'+'hn' -> 'John') without
            # stalling on deterministic internal transitions — while protected hubs keep spaces,
            # periods, question marks, and newlines strictly intact!
            counts = np.bincount(cur_seq, minlength=cur_v)
            active = counts[counts > 0]
            return def_bits + simplex_kt_code_length_bits(active) + 0.5 * max(0, cur_v - len(active)) * math.log2(max(len(cur_seq), 2))
        return def_bits + _exact_bigram_mdl_bits(cur_seq, cur_v)

    cur_e = _total_energy(seq, len(id_to_bytes), 0)
    e_trace = [cur_e]
    if max_merges <= 0:
        return TokenVocabulary(id_to_bytes=id_to_bytes, merges=merges), seq.tolist(), e_trace

    protected_hubs: Set[int] = _detect_boundary_like_bytes(seq, len(id_to_bytes)) if protect_hubs else set()

    for _step in range(max_merges):
        n = len(seq)
        if n < 20:
            break
        V = len(id_to_bytes)
        keys = seq[:-1].astype(np.int64) * V + seq[1:].astype(np.int64)
        uniq_keys, cnts = np.unique(keys, return_counts=True)
        mask = cnts >= 12
        if not np.any(mask):
            break
        u_f = uniq_keys[mask]
        c_f = cnts[mask]

        tok_cnts = np.bincount(seq, minlength=V).astype(np.float64)
        a_arr = (u_f // V).astype(np.int32)
        b_arr = (u_f % V).astype(np.int32)

        if protected_hubs:
            keep = np.array(
                [int(a_arr[k]) not in protected_hubs and int(b_arr[k]) not in protected_hubs for k in range(len(a_arr))],
                dtype=bool,
            )
            if not np.any(keep):
                break
            a_arr = a_arr[keep]
            b_arr = b_arr[keep]
            c_f = c_f[keep]

        cohesion = c_f / np.sqrt(np.maximum(tok_cnts[a_arr] * tok_cnts[b_arr], 1.0))
        score_freq = np.argsort(-c_f)[:16]
        score_coh = np.argsort(-(cohesion * np.log2(c_f + 1.0)))[:16]
        cand_indices = sorted(set(score_freq.tolist()) | set(score_coh.tolist()))

        best_gain = 0.0
        best_choice: Optional[Tuple[int, int, np.ndarray, float]] = None

        for ci in cand_indices:
            a = int(a_arr[ci])
            b = int(b_arr[ci])
            new_seq = _apply_merge_np(seq, a, b, V)
            new_e = _total_energy(new_seq, V + 1, len(merges) + 1)
            gain = cur_e - new_e
            if gain > best_gain:
                best_gain = gain
                best_choice = (a, b, new_seq, new_e)

        if best_choice is None or best_gain < min_gain_bits:
            break

        a, b, seq, cur_e = best_choice
        id_to_bytes.append(id_to_bytes[a] + id_to_bytes[b])
        merges.append((a, b, V))
        e_trace.append(cur_e)

    # Optional Pass 2 (deterministic multi-token collocation fusion, e.g. 'picked' + ' ' + 'up'):
    # Strictly requires u -> hub -> v with P(hub, v | u) >= 0.98 and v NOT a hub!
    if allow_collocations and protected_hubs and len(seq) > 30:
        for _col in range(16):
            n = len(seq)
            V = len(id_to_bytes)
            tok_cnts = np.bincount(seq, minlength=V)
            tri_cnts: Counter = Counter()
            for i in range(n - 2):
                u, h, v = int(seq[i]), int(seq[i + 1]), int(seq[i + 2])
                if h in protected_hubs and u not in protected_hubs and v not in protected_hubs:
                    tri_cnts[(u, h, v)] += 1
            best_tri = None
            for (u, h, v), cnt in tri_cnts.most_common(20):
                if cnt < 15:
                    continue
                # u is followed deterministically (>=98%) by (h, v)!
                if cnt / max(int(tok_cnts[u]), 1) >= 0.98:
                    # Also ensure v is relatively specific (not a frequent content-class carrier like 'the')
                    if cnt / max(int(tok_cnts[v]), 1) >= 0.25:
                        best_tri = (u, h, v)
                        break
            if best_tri is None:
                break
            u, h, v = best_tri
            # Express (u, h, v) as two clean standard Blackboard merges: (u, h) -> V, then (V, v) -> V+1
            seq1 = _apply_merge_np(seq, u, h, V)
            seq2 = _apply_merge_np(seq1, V, v, V + 1)
            e2 = _total_energy(seq2, V + 2, len(merges) + 2)
            if e2 < cur_e - 5.0:
                id_to_bytes.append(id_to_bytes[u] + id_to_bytes[h])
                merges.append((u, h, V))
                id_to_bytes.append(id_to_bytes[V] + id_to_bytes[v])
                merges.append((V, v, V + 1))
                seq = seq2
                cur_e = e2
                e_trace.append(cur_e)
            else:
                break

    return TokenVocabulary(id_to_bytes=id_to_bytes, merges=merges), seq.tolist(), e_trace


# =============================================================================
# STAGE 2: SELF-DUAL HELLINGER DROPLET VARIABLE FUSION (ORDER-1 + ORDER-2 + MI)
# =============================================================================

@dataclass
class VariableClustering:
    tok_to_class: Dict[int, int]         # token_id -> class_id (0..K-1)
    class_to_toks: Dict[int, List[int]]  # class_id -> sorted token_ids
    emission_probs: Dict[int, Dict[int, float]]
    mdl_bits: float
    singleton_classes: Set[int]          # structural tokens that stayed unmerged!
    variable_classes: Set[int]           # multi-token emergent variable classes (|C| >= 2)!

    def num_classes(self) -> int:
        return len(self.class_to_toks)


def _class_bigram_mdl(
    seq: np.ndarray,
    tok_to_cls: np.ndarray,
    n_classes: int,
    tok_counts: np.ndarray,
    n_active_toks: int,
) -> float:
    """Exact lossless Two-Part MDL of class-transition + within-class emission generative code!"""
    c_seq = tok_to_cls[seq]
    pair_idx = c_seq[:-1].astype(np.int64) * n_classes + c_seq[1:].astype(np.int64)
    uniq_p, cnts = np.unique(pair_idx, return_counts=True)
    srcs = uniq_p // n_classes

    from scipy.special import gammaln

    boundaries = np.flatnonzero(np.diff(srcs)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(srcs)]])
    row_sums = np.add.reduceat(cnts, starts).astype(np.float64)
    row_k = (ends - starts).astype(np.float64)
    sum_g = np.add.reduceat(gammaln(cnts.astype(np.float64) + 0.5), starts)
    log_ml = gammaln(0.5 * row_k) - gammaln(row_sums + 0.5 * row_k) + sum_g - row_k * gammaln(0.5)
    trans_bits = float(-np.sum(log_ml) / math.log(2.0)) + float(len(uniq_p)) * math.log2(max(n_classes, 2))

    emit_bits = 0.0
    for c in range(n_classes):
        members = np.where((tok_to_cls == c) & (tok_counts > 0))[0]
        if len(members) > 1:
            emit_bits += simplex_kt_code_length_bits(tok_counts[members])

    struct_bits = n_active_toks * math.log2(max(n_classes, 2))
    return float(struct_bits + trans_bits + emit_bits)


def _cross_token_window_overlap(seq: np.ndarray, tok_id: int, win: int = 8) -> float:
    """Purely statistical Epistemic-Cut Diagnostic: Jaccard overlap between tokens in the
    `win`-token window BEFORE `tok_id` vs. AFTER `tok_id`!

    - For an internal relation symbol like '=' in `((a+b)*(a-b))=((a*a)-(b*b))`:
      the exact same variables appear on BOTH sides -> HIGH overlap (~0.6-0.9)!
    - For an independent record boundary like '\n' between independent equations:
      left and right equations share only random chance variables -> LOW overlap!
    100% cipher-invariant (never inspects byte values!).
    """
    pos = np.flatnonzero(seq == tok_id)
    n = len(seq)
    if len(pos) < 5:
        return 0.0
    # Subsample up to 250 occurrences for speed
    if len(pos) > 250:
        pos = pos[:: max(1, len(pos) // 250)][:250]
    overlaps: List[float] = []
    for p in pos:
        if p < win or p + 1 + win > n:
            continue
        left_s = set(seq[p - win : p].tolist())
        right_s = set(seq[p + 1 : p + 1 + win].tolist())
        union = len(left_s | right_s)
        if union > 0:
            overlaps.append(len(left_s & right_s) / union)
    return float(np.mean(overlaps)) if overlaps else 0.0


def evolve_variable_classes(
    token_seq: Sequence[int],
    vocab: TokenVocabulary,
    protected_tokens: Optional[Set[int]] = None,
    seed: int = 42,
) -> VariableClustering:
    """Stage 2: Self-Dual Hellinger Droplet Variable Fusion (Skip-Separator + Order-1/2 + Cross-MI!).

    If the token stream contains a single dominant bilateral word separator (freq >= 25% of
    tokens with extreme bilateral branching entropy, e.g. space ' ' between words!), we build
    contextual signatures and class transition MDL over the content-token sequence with that
    separator temporarily skipped (while keeping the separator as a protected singleton class!).
    This prevents ' ' from blinding word-to-word distributional equivalence — 100% cipher-invariant!
    """
    raw_seq = np.asarray(token_seq, dtype=np.int32)
    V = len(vocab.id_to_bytes)
    raw_counts = np.bincount(raw_seq, minlength=V)
    active_toks = [int(t) for t in range(V) if raw_counts[t] > 0]
    prot = set(protected_tokens or ())

    # Detect if there is a single dominant bilateral inter-token separator (like ' ' between words)
    skip_sep: Optional[int] = None
    if len(raw_seq) > 100:
        top_tok = int(np.argmax(raw_counts))
        if raw_counts[top_tok] >= int(0.24 * len(raw_seq)):
            pos = np.flatnonzero(raw_seq == top_tok)
            lp_idx = pos[pos > 0] - 1
            rp_idx = pos[pos + 1 < len(raw_seq)] + 1
            if len(lp_idx) > 0 and len(rp_idx) > 0:
                lc = np.bincount(raw_seq[lp_idx], minlength=V).astype(np.float64)
                rc = np.bincount(raw_seq[rp_idx], minlength=V).astype(np.float64)
                hl = float(-np.sum((lc[lc > 0] / len(lp_idx)) * np.log2(lc[lc > 0] / len(lp_idx))))
                hr = float(-np.sum((rc[rc > 0] / len(rp_idx)) * np.log2(rc[rc > 0] / len(rp_idx))))
                if hl >= 2.8 and hr >= 2.8:
                    skip_sep = top_tok
                    prot.add(skip_sep)

    # Content sequence used for distributional context & class-bigram MDL
    seq = raw_seq[raw_seq != skip_sep] if skip_sep is not None else raw_seq
    tok_counts = np.bincount(seq, minlength=V)
    content_active = [int(t) for t in range(V) if tok_counts[t] > 0]

    left1 = np.zeros((V, V), dtype=np.float64)
    right1 = np.zeros((V, V), dtype=np.float64)
    left2 = np.zeros((V, V), dtype=np.float64)
    right2 = np.zeros((V, V), dtype=np.float64)
    n = len(seq)
    for i in range(n - 1):
        a, b = int(seq[i]), int(seq[i + 1])
        right1[a, b] += 1.0
        left1[b, a] += 1.0
        if i + 2 < n:
            c = int(seq[i + 2])
            right2[a, c] += 1.0
            left2[c, a] += 1.0

    # Cross-window overlap fingerprint for every active token (pure epistemic independence metric)
    win_overlap = {t: _cross_token_window_overlap(seq, t, win=8) for t in content_active}

    classes: List[List[int]] = [[t] for t in content_active]

    def _build_map(cls_list: List[List[int]]) -> np.ndarray:
        arr = np.zeros(V, dtype=np.int32)
        for ci, members in enumerate(cls_list):
            for t in members:
                arr[t] = ci
        return arr

    def _norm(v: np.ndarray) -> np.ndarray:
        s = float(np.sum(v))
        return v / s if s > 0 else v

    def _class_ctx(members: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        ms = list(members)
        l1 = _norm(np.sum(left1[ms], axis=0))
        r1 = _norm(np.sum(right1[ms], axis=0))
        l2 = _norm(np.sum(left2[ms], axis=0))
        r2 = _norm(np.sum(right2[ms], axis=0))
        ov = float(np.mean([win_overlap[t] for t in ms]))
        return l1, r1, l2, r2, ov

    cur_map = _build_map(classes)
    cur_mdl = _class_bigram_mdl(seq, cur_map, len(classes), tok_counts, len(content_active))

    while len(classes) > 1:
        k = len(classes)
        ctxs = [_class_ctx(c) for c in classes]
        cand_pairs: List[Tuple[float, int, int]] = []
        for i in range(k):
            if any(t in prot for t in classes[i]):
                continue
            l1i, r1i, l2i, r2i, ovi = ctxs[i]
            for j in range(i + 1, k):
                if any(t in prot for t in classes[j]):
                    continue
                l1j, r1j, l2j, r2j, ovj = ctxs[j]
                d1 = 0.5 * (hellinger_div_categorical(l1i, l1j) + hellinger_div_categorical(r1i, r1j))
                d2 = 0.5 * (hellinger_div_categorical(l2i, l2j) + hellinger_div_categorical(r2i, r2j))
                d_ov = 4.0 * abs(ovi - ovj)
                d_hell = 0.65 * d1 + 0.35 * d2 + d_ov
                if d_hell < 1.35:
                    cand_pairs.append((d_hell, i, j))
        if not cand_pairs:
            break
        cand_pairs.sort(key=lambda x: x[0])

        best_gain = 0.0
        best_ij: Optional[Tuple[int, int]] = None
        best_mdl = cur_mdl
        for d_hell, i, j in cand_pairs[:24]:
            trial = [c for idx, c in enumerate(classes) if idx not in (i, j)]
            trial.append(sorted(classes[i] + classes[j]))
            t_map = _build_map(trial)
            t_mdl = _class_bigram_mdl(seq, t_map, len(trial), tok_counts, len(content_active))
            gain = cur_mdl - t_mdl
            if gain > best_gain:
                best_gain = gain
                best_ij = (i, j)
                best_mdl = t_mdl

        if best_ij is None or best_gain < 2.0:
            break
        i, j = best_ij
        merged = sorted(classes[i] + classes[j])
        classes = [c for idx, c in enumerate(classes) if idx not in (i, j)] + [merged]
        cur_mdl = best_mdl

    improved = True
    while improved:
        improved = False
        for ci in range(len(classes)):
            if len(classes[ci]) <= 1:
                continue
            for t in list(classes[ci]):
                trial_split = [list(c) for c in classes]
                trial_split[ci].remove(t)
                trial_split.append([t])
                t_mdl = _class_bigram_mdl(seq, _build_map(trial_split), len(trial_split), tok_counts, len(content_active))
                if t_mdl < cur_mdl - 1.0:
                    classes = trial_split
                    cur_mdl = t_mdl
                    improved = True
                    break
            if improved:
                break

    # Re-append the skipped separator as its own singleton class!
    if skip_sep is not None:
        classes.append([skip_sep])

    classes.sort(key=lambda c: (0 if len(c) >= 2 else 1, -int(np.sum(raw_counts[c])), c[0]))

    tok_to_class: Dict[int, int] = {}
    class_to_toks: Dict[int, List[int]] = {}
    emission_probs: Dict[int, Dict[int, float]] = {}
    singletons: Set[int] = set()
    var_classes: Set[int] = set()

    for ci, members in enumerate(classes):
        class_to_toks[ci] = list(members)
        for t in members:
            tok_to_class[t] = ci
        if len(members) == 1:
            singletons.add(ci)
            emission_probs[ci] = {members[0]: 1.0}
        else:
            var_classes.add(ci)
            tot = float(sum(raw_counts[t] + 0.5 for t in members))
            emission_probs[ci] = {t: float(raw_counts[t] + 0.5) / tot for t in members}

    return VariableClustering(
        tok_to_class=tok_to_class,
        class_to_toks=class_to_toks,
        emission_probs=emission_probs,
        mdl_bits=cur_mdl,
        singleton_classes=singletons,
        variable_classes=var_classes,
    )


# =============================================================================
# STAGE 3: EPISTEMIC-CUT BOUNDARY & SYNTACTIC SCHEMA DISCOVERY (T_gram)
# =============================================================================

@dataclass(frozen=True)
class SchemaTemplate:
    template_id: int
    class_pattern: Tuple[int, ...]
    slot_positions: Tuple[int, ...]
    slot_classes: Tuple[int, ...]


@dataclass
class ParsedLine:
    template_id: int
    slot_values: Tuple[int, ...]


@dataclass
class CorefLaw:
    template_id: int
    groups: Tuple[Tuple[int, ...], ...]
    distinct_groups: bool
    mdl_saving_bits: float
    pinned_constants: Dict[int, int] = field(default_factory=dict)  # group_idx -> fixed token_id if 100% constant!


@dataclass
class RelationalRegisterRule:
    reg_types: Dict[int, Tuple[int, int]]
    link_types: Dict[int, Tuple[int, int, int, int]]
    direct_writes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    link_writes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    unlink_writes: List[Tuple[int, int, int, int, int, int]] = field(default_factory=list)
    eq_reads: List[Tuple[int, int, int, int]] = field(default_factory=list)
    cobind_reads: List[Tuple[int, int, int, int, int, Optional[int], str]] = field(default_factory=list)
    in_domain_constraints: List[Tuple[int, int, int]] = field(default_factory=list)
    mdl_saving_bits: float = 0.0
    pending_semantic_fission: Optional[Tuple[int, Tuple[int, ...], Tuple[int, ...]]] = None

    def structural_bits(self) -> float:
        n_rules = (
            len(self.direct_writes)
            + len(self.link_writes)
            + len(self.unlink_writes)
            + len(self.eq_reads)
            + len(self.cobind_reads)
            + len(self.in_domain_constraints)
        )
        return float(len(self.reg_types) * 6.0 + len(self.link_types) * 8.0 + n_rules * 9.0)


def _detect_epistemic_cut_delimiters(
    token_seq: Sequence[int],
    clustering: VariableClustering,
) -> Tuple[Optional[int], Optional[int]]:
    """Domain-agnostically discover the Epistemic-Cut record/line delimiter (100% cipher-invariant!).

    A genuine record/line boundary token `d` satisfies THREE pure information-theoretic criteria:
      1. Regular spacing (mean segment length >= 4 tokens, low coefficient of variation),
      2. High schema compressibility when splitting on `d` (small number of distinct class-patterns
         relative to total segments: `uniq_ratio < 0.20`),
      3. **Epistemic Independence (Minimum Cross-Boundary Information!)**:
         Unlike an internal operator (`=`) or a closing bracket (`)`), which sit INSIDE a
         tightly correlated expression (high cross-boundary token overlap!), a genuine record
         boundary (`\n`) separates weakly coupled records (LOWEST cross-boundary overlap!)
         AND is NOT a paired closing delimiter (i.e. does NOT have another token with exact
         1-to-1 matched prefix balance `count(open) >= count(d)` everywhere!).
    """
    seq = np.asarray(token_seq, dtype=np.int32)
    n = len(seq)
    if n < 60:
        return None, None
    tok_counts = Counter(token_seq)

    # First identify matched bracket pairs (open, close) purely by exact prefix balance!
    # If two tokens (a, b) have nearly equal counts (|c_a - c_b| <= 2) and prefix sum(a - b) >= 0
    # everywhere (with max depth >= 2!), then `a` and `b` are nested brackets — NOT record delimiters!
    bracket_tokens: Set[int] = set()
    freq_sing = [
        clustering.class_to_toks[ci][0]
        for ci in clustering.singleton_classes
        if 20 <= tok_counts[clustering.class_to_toks[ci][0]] <= n // 2
    ]
    for i, a in enumerate(freq_sing):
        for b in freq_sing[i + 1 :]:
            if abs(tok_counts[a] - tok_counts[b]) <= 2:
                diff_ab = np.where(seq == a, 1, np.where(seq == b, -1, 0))
                cs = np.cumsum(diff_ab)
                if int(np.min(cs)) >= 0 and int(np.max(cs)) >= 2:
                    bracket_tokens.add(a)
                    bracket_tokens.add(b)
                elif int(np.max(cs)) <= 0 and int(np.min(cs)) <= -2:
                    bracket_tokens.add(a)
                    bracket_tokens.add(b)

    best_delim: Optional[int] = None
    best_score = -1e9

    # Consider all singleton classes (not brackets!) as candidate epistemic cuts
    for ci in clustering.singleton_classes:
        t_id = clustering.class_to_toks[ci][0]
        if t_id in bracket_tokens:
            continue
        cnt = tok_counts[t_id]
        if cnt < 15 or cnt > n // 3:
            continue
        positions = np.flatnonzero(seq == t_id)
        gaps = np.diff(positions)
        if len(gaps) < 10:
            continue
        pos_gaps = gaps[gaps > 1]
        if len(pos_gaps) < 10:
            continue
        mean_g = float(np.mean(pos_gaps))
        cv = float(np.std(pos_gaps) / max(mean_g, 1e-6))
        if mean_g < 4.0 or cv > 0.75:
            continue

        # Check schema compressibility when splitting on `t_id`
        segments: List[Tuple[int, ...]] = []
        cur: List[int] = []
        for x in token_seq:
            if x == t_id:
                if cur:
                    segments.append(tuple(clustering.tok_to_class[u] for u in cur))
                    cur = []
            else:
                cur.append(x)
        if len(segments) < 15:
            continue
        uniq_ratio = len(set(segments)) / len(segments)
        if uniq_ratio >= 0.25:
            continue

        # Measure cross-boundary window overlap (LOWER = cleaner epistemic independence!)
        # Also reward ending cleanly at the very end of the stream (a true terminator finishes the last record!)
        cross_ov = _cross_token_window_overlap(seq, t_id, win=8)
        ends_stream_bonus = 1.35 if int(seq[-1]) == t_id else 1.0
        # Reward tokens that also appear doubled `(d, d)` marking higher-level episodes
        double_cnt = int(np.sum((seq[:-1] == t_id) & (seq[1:] == t_id)))
        double_bonus = 1.25 if double_cnt >= 10 else 1.0

        score = (
            (1.0 - uniq_ratio)
            * (1.0 / (0.15 + cross_ov))
            * (1.0 / (0.25 + cv))
            * ends_stream_bonus
            * double_bonus
        )
        if score > best_score:
            best_score = score
            best_delim = t_id

    if best_delim is None:
        return None, None

    double_cnt = int(np.sum((seq[:-1] == best_delim) & (seq[1:] == best_delim)))
    has_episode_delim = best_delim if double_cnt >= 10 else None
    return best_delim, has_episode_delim


def _segment_into_episodes(
    token_seq: Sequence[int],
    line_delim: int,
    has_episode_delim: bool,
) -> List[List[List[int]]]:
    episodes: List[List[List[int]]] = []
    cur_ep: List[List[int]] = []
    cur_line: List[int] = []
    n = len(token_seq)
    i = 0
    while i < n:
        tok = int(token_seq[i])
        if tok == line_delim:
            if cur_line:
                cur_ep.append(cur_line)
                cur_line = []
            if has_episode_delim and i + 1 < n and token_seq[i + 1] == line_delim:
                if cur_ep:
                    episodes.append(cur_ep)
                    cur_ep = []
                i += 2
                continue
            elif not has_episode_delim:
                if cur_ep:
                    episodes.append(cur_ep)
                    cur_ep = []
        else:
            cur_line.append(tok)
        i += 1
    if cur_line:
        cur_ep.append(cur_line)
    if cur_ep:
        episodes.append(cur_ep)
    return episodes


# =============================================================================
# STAGE 4A: WITHIN-RECORD SLOT CO-REFERENCE ANTI-UNIFICATION
# =============================================================================

def discover_coref_laws(
    templates: Dict[int, SchemaTemplate],
    parsed_episodes: Sequence[Sequence[ParsedLine]],
    clustering: VariableClustering,
) -> Dict[int, CorefLaw]:
    by_tid: Dict[int, List[Tuple[int, ...]]] = defaultdict(list)
    for ep in parsed_episodes:
        for pl in ep:
            by_tid[pl.template_id].append(pl.slot_values)

    laws: Dict[int, CorefLaw] = {}
    for tid, tmpl in templates.items():
        rows = by_tid.get(tid, [])
        n_rows = len(rows)
        n_slots = len(tmpl.slot_classes)
        if n_rows < 8 or n_slots < 2:
            continue

        parent = list(range(n_slots))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n_slots):
            for j in range(i + 1, n_slots):
                if tmpl.slot_classes[i] != tmpl.slot_classes[j]:
                    continue
                if all(r[i] == r[j] for r in rows):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri

        groups_map: Dict[int, List[int]] = defaultdict(list)
        for i in range(n_slots):
            groups_map[find(i)].append(i)
        groups = tuple(tuple(sorted(g)) for g in sorted(groups_map.values(), key=lambda g: g[0]))

        # Detect any group whose value is 100% constant across all training instances of this template
        # (e.g., '+' in ((a+b)+c)=(a+(b+c)) even when V1 = ['+', '-']!)
        pinned: Dict[int, int] = {}
        for gi, g in enumerate(groups):
            uvals = {r[g[0]] for r in rows}
            if len(uvals) == 1:
                pinned[gi] = next(iter(uvals))

        distinct_ok = True
        free_groups = [gi for gi in range(len(groups)) if gi not in pinned]
        if len(free_groups) >= 2:
            for a_i in range(len(free_groups)):
                for b_i in range(a_i + 1, len(free_groups)):
                    i0 = groups[free_groups[a_i]][0]
                    j0 = groups[free_groups[b_i]][0]
                    if tmpl.slot_classes[i0] == tmpl.slot_classes[j0]:
                        if any(r[i0] == r[j0] for r in rows):
                            distinct_ok = False
                            break
                if not distinct_ok:
                    break
        else:
            distinct_ok = False

        if len(groups) < n_slots or distinct_ok or pinned:
            saved_per_row = 0.0
            for gi, g in enumerate(groups):
                cls_size = len(clustering.class_to_toks[tmpl.slot_classes[g[0]]])
                if gi in pinned:
                    saved_per_row += len(g) * math.log2(max(cls_size, 1))
                else:
                    saved_per_row += (len(g) - 1) * math.log2(max(cls_size, 1))
            if distinct_ok and len(free_groups) >= 2:
                cls_counts = Counter(tmpl.slot_classes[groups[gi][0]] for gi in free_groups)
                for cid, m in cls_counts.items():
                    sz = len(clustering.class_to_toks[cid])
                    if m >= 2 and sz >= m:
                        for k in range(m):
                            saved_per_row += math.log2(sz) - math.log2(sz - k)
            rule_cost = 4.0 * n_slots + 3.0 * len(pinned)
            total_saving = n_rows * saved_per_row - rule_cost
            if total_saving > 5.0:
                laws[tid] = CorefLaw(
                    template_id=tid,
                    groups=groups,
                    distinct_groups=distinct_ok,
                    mdl_saving_bits=float(total_saving),
                    pinned_constants=pinned,
                )
    return laws


# =============================================================================
# STAGE 4B: COMPETING-OBSERVER DYNAMIC KEY-VALUE RELATIONAL REGISTER EVOLUTION
# =============================================================================

def _evaluate_register_system(
    reg_sys: RelationalRegisterRule,
    templates: Dict[int, SchemaTemplate],
    parsed_episodes: Sequence[Sequence[ParsedLine]],
    clustering: VariableClustering,
) -> Tuple[float, int, float]:
    saved_bits = 0.0
    violations = 0

    for ep in parsed_episodes:
        regs: Dict[int, Dict[int, int]] = {rid: {} for rid in reg_sys.reg_types}
        links: Dict[int, Dict[int, Optional[int]]] = {lid: {} for lid in reg_sys.link_types}

        for pl in ep:
            tid = pl.template_id
            tmpl = templates[tid]
            sv = pl.slot_values
            constrained_slots: Set[int] = set()

            for r_tid, p_idx, rid, q_idx in reg_sys.eq_reads:
                if r_tid != tid:
                    continue
                key = sv[q_idx]
                if key in regs[rid]:
                    if sv[p_idx] == regs[rid][key]:
                        cls_sz = len(clustering.class_to_toks[tmpl.slot_classes[p_idx]])
                        if p_idx not in constrained_slots and cls_sz > 1:
                            saved_bits += math.log2(cls_sz)
                            constrained_slots.add(p_idx)
                    else:
                        violations += 1
                else:
                    violations += 1

            for r_tid, p_idx, r_t, q_idx, r_a, lid, mode in reg_sys.cobind_reads:
                if r_tid != tid:
                    continue
                anchor = sv[q_idx]
                target = sv[p_idx]
                cls_members = clustering.class_to_toks[tmpl.slot_classes[p_idx]]
                if mode == "linked_to_anchor" and lid is not None:
                    valid_set = [x for x in cls_members if links[lid].get(x) == anchor]
                elif mode == "free":
                    a_val = regs[r_a].get(anchor)
                    valid_set = [
                        x
                        for x in cls_members
                        if a_val is not None
                        and regs[r_t].get(x) == a_val
                        and (lid is None or links[lid].get(x) is None)
                    ]
                else:
                    a_val = regs[r_a].get(anchor)
                    valid_set = [x for x in cls_members if a_val is not None and regs[r_t].get(x) == a_val]

                if target in valid_set:
                    if p_idx not in constrained_slots and len(valid_set) < len(cls_members):
                        saved_bits += math.log2(len(cls_members)) - math.log2(max(len(valid_set), 1))
                        constrained_slots.add(p_idx)
                else:
                    violations += 1

            for r_tid, q_idx, rid in reg_sys.in_domain_constraints:
                if r_tid != tid:
                    continue
                if sv[q_idx] in regs[rid]:
                    cls_sz = len(clustering.class_to_toks[tmpl.slot_classes[q_idx]])
                    dom_sz = len(regs[rid])
                    if q_idx not in constrained_slots and 0 < dom_sz < cls_sz:
                        saved_bits += math.log2(cls_sz) - math.log2(dom_sz)
                        constrained_slots.add(q_idx)
                else:
                    violations += 1

            for w_tid, rid, k_idx, v_idx in reg_sys.direct_writes:
                if w_tid != tid:
                    continue
                k_val, v_val = sv[k_idx], sv[v_idx]
                regs[rid][k_val] = v_val
                for lid, (_, _, c_reg, p_reg) in reg_sys.link_types.items():
                    if p_reg == rid:
                        for child_tok, par_tok in links[lid].items():
                            if par_tok == k_val:
                                regs[c_reg][child_tok] = v_val

            for l_tid, lid, c_idx, p_idx in reg_sys.link_writes:
                if l_tid != tid:
                    continue
                links[lid][sv[c_idx]] = sv[p_idx]

            for u_tid, lid, c_idx, p_idx, src_reg, dst_reg in reg_sys.unlink_writes:
                if u_tid != tid:
                    continue
                c_val, p_val = sv[c_idx], sv[p_idx]
                links[lid][c_val] = None
                if p_val in regs[src_reg]:
                    regs[dst_reg][c_val] = regs[src_reg][p_val]

    net_gain = saved_bits - reg_sys.structural_bits() - 25.0 * violations
    return float(saved_bits), int(violations), float(net_gain)


def evolve_relational_registers(
    templates: Dict[int, SchemaTemplate],
    parsed_episodes: Sequence[Sequence[ParsedLine]],
    clustering: VariableClustering,
    seed: int = 42,
) -> Optional[RelationalRegisterRule]:
    """Stage 4B: Domain-agnostic discovery of dynamic key-value registers & transitive carrying!"""
    multi_eps = [ep for ep in parsed_episodes if len(ep) >= 2]
    if len(multi_eps) < 10:
        return None

    cand_writes_by_type: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = defaultdict(list)
    for tid, tmpl in templates.items():
        n_s = len(tmpl.slot_classes)
        for i in range(n_s):
            for j in range(n_s):
                if i == j:
                    continue
                ci, cj = tmpl.slot_classes[i], tmpl.slot_classes[j]
                if ci != cj:
                    cand_writes_by_type[(ci, cj)].append((tid, i, j))

    reg_sys = RelationalRegisterRule(reg_types={}, link_types={})
    next_rid = 0
    discovered_regs: List[Tuple[int, int, int, Tuple[int, int, int], Tuple[int, int, int], int]] = []

    for (ck, cv), triples in sorted(cand_writes_by_type.items()):
        if len(triples) < 2:
            continue
        best_for_pair = None
        for w_tid, wk, wv in triples:
            for r_tid, rk, rv in triples:
                if w_tid == r_tid:
                    continue
                trial = RelationalRegisterRule(
                    reg_types={0: (ck, cv)},
                    link_types={},
                    direct_writes=[(w_tid, 0, wk, wv)],
                    eq_reads=[(r_tid, rv, 0, rk)],
                )
                saved, viol, gain = _evaluate_register_system(trial, templates, multi_eps, clustering)
                if saved > 40.0 and (viol == 0 or saved > 1.5 * viol):
                    score = saved - 4.0 * viol
                    if best_for_pair is None or score > best_for_pair[0]:
                        best_for_pair = (score, w_tid, wk, wv, r_tid, rk, rv, viol, saved)
        if best_for_pair is not None:
            _, w_tid, wk, wv, r_tid, rk, rv, viol, saved = best_for_pair
            rid = next_rid
            next_rid += 1
            reg_sys.reg_types[rid] = (ck, cv)
            reg_sys.direct_writes.append((w_tid, rid, wk, wv))
            reg_sys.eq_reads.append((r_tid, rv, rid, rk))
            discovered_regs.append((rid, ck, cv, (w_tid, wk, wv), (r_tid, rk, rv), viol))

    if not reg_sys.reg_types:
        return None

    # Step 2: Horizon-Extinction Rescue via Unified Causal Action Discovery & Semantic Fission!
    # Jointly assigns every candidate action unit across ALL (c_cls, p_cls) templates —
    # both singleton-verb templates (e.g. "picked up") AND modifier-slot tokens (e.g.
    # V_act = {took, grabbed, dropped, left}) — to a causal role in {0: noop, 1: LINK, 2: UNLINK}.
    # If any modifier class is split across causal roles, signals Semantic Fission!
    next_lid = 0
    for c_rid, c_cls, c_val_cls, _, _, c_viol in discovered_regs:
        if c_viol == 0:
            continue
        parent_cands = [
            (p_rid, p_cls)
            for p_rid, p_cls, p_val_cls, _, _, p_viol in discovered_regs
            if p_rid != c_rid and p_val_cls == c_val_cls and p_viol == 0
        ]
        for p_rid, p_cls in parent_cands:
            action_triples: List[Tuple[int, int, int]] = []
            for tid, tmpl in templates.items():
                c_slots = [i for i, cl in enumerate(tmpl.slot_classes) if cl == c_cls]
                p_slots = [i for i, cl in enumerate(tmpl.slot_classes) if cl == p_cls]
                for cs in c_slots:
                    for ps in p_slots:
                        action_triples.append((tid, cs, ps))
            if not action_triples:
                continue

            # Build unified causal action units across all candidate action templates.
            # Each template either splits by a modifier slot (m_slot, tok) or acts as a whole (None, None).
            # Map tid -> (c_slot, p_slot, m_slot_or_None)
            tmpl_action_info: Dict[int, Tuple[int, int, Optional[int]]] = {}
            units: List[Tuple[int, Optional[int], Optional[int]]] = []  # (tid, m_slot, tok)
            for a_tid, a_c, a_p in action_triples:
                if a_tid in tmpl_action_info:
                    continue
                tmpl = templates[a_tid]
                mod_slots = [
                    si
                    for si, cl in enumerate(tmpl.slot_classes)
                    if si not in (a_c, a_p) and 2 <= len(clustering.class_to_toks[cl]) <= 12
                ]
                if mod_slots:
                    ms = mod_slots[0]
                    tmpl_action_info[a_tid] = (a_c, a_p, ms)
                    for tok in clustering.class_to_toks[tmpl.slot_classes[ms]]:
                        units.append((a_tid, ms, tok))
                else:
                    tmpl_action_info[a_tid] = (a_c, a_p, None)
                    units.append((a_tid, None, None))

            if not units:
                continue

            assign: Dict[Tuple[int, Optional[int], Optional[int]], int] = {u: 0 for u in units}

            def _eval_unified(asg: Dict[Tuple[int, Optional[int], Optional[int]], int]) -> Tuple[int, float, int]:
                viol_cnt = 0
                saved_b = 0.0
                for ep in multi_eps:
                    regs_loc: Dict[int, Dict[int, int]] = {rid: {} for rid in reg_sys.reg_types}
                    lnk_loc: Dict[int, Optional[int]] = {}
                    for pl in ep:
                        t_i = pl.template_id
                        sv_i = pl.slot_values
                        for r_t, p_i, rid_i, q_i in reg_sys.eq_reads:
                            if r_t == t_i and rid_i == c_rid:
                                if sv_i[q_i] in regs_loc[c_rid] and sv_i[p_i] == regs_loc[c_rid][sv_i[q_i]]:
                                    saved_b += math.log2(
                                        max(len(clustering.class_to_toks[templates[t_i].slot_classes[p_i]]), 1)
                                    )
                                else:
                                    viol_cnt += 1
                        for w_t, rid_i, k_i, v_i in reg_sys.direct_writes:
                            if w_t == t_i:
                                kv, vv = sv_i[k_i], sv_i[v_i]
                                regs_loc[rid_i][kv] = vv
                                if rid_i == p_rid:
                                    for ch, pr in lnk_loc.items():
                                        if pr == kv:
                                            regs_loc[c_rid][ch] = vv
                        if t_i in tmpl_action_info:
                            ac, ap, ms = tmpl_action_info[t_i]
                            ukey = (t_i, ms, sv_i[ms]) if ms is not None else (t_i, None, None)
                            role = asg.get(ukey, 0)
                            if role == 1:
                                lnk_loc[sv_i[ac]] = sv_i[ap]
                            elif role == 2:
                                lnk_loc[sv_i[ac]] = None
                                if sv_i[ap] in regs_loc[p_rid]:
                                    regs_loc[c_rid][sv_i[ac]] = regs_loc[p_rid][sv_i[ap]]
                n_act = sum(1 for r in asg.values() if r != 0)
                return viol_cnt, saved_b, n_act

            base_v, base_s, _ = _eval_unified(assign)
            cur_v, cur_s, cur_n = base_v, base_s, 0
            for _pass in range(4):
                changed = False
                for u in units:
                    best_r = assign[u]
                    best_key = (cur_v, -cur_s, cur_n)
                    for role in (0, 1, 2):
                        if role == assign[u]:
                            continue
                        trial_a = dict(assign)
                        trial_a[u] = role
                        tv, ts, tn = _eval_unified(trial_a)
                        tkey = (tv, -ts, tn)
                        if tkey < best_key:
                            best_key = tkey
                            best_r = role
                    if best_r != assign[u]:
                        assign[u] = best_r
                        cur_v, cur_s, cur_n = best_key[0], -best_key[1], best_key[2]
                        changed = True
                if not changed:
                    break

            if cur_v >= base_v:
                continue

            # Check whether any modifier class was semantically split across distinct causal roles!
            for a_tid, (ac, ap, ms) in tmpl_action_info.items():
                if ms is None:
                    continue
                m_cls = templates[a_tid].slot_classes[ms]
                m_toks = clustering.class_to_toks[m_cls]
                roles_seen = {assign[(a_tid, ms, tok)] for tok in m_toks}
                if len(roles_seen) >= 2:
                    grp1 = tuple(sorted(tok for tok in m_toks if assign[(a_tid, ms, tok)] == 1))
                    grp2 = tuple(sorted(tok for tok in m_toks if assign[(a_tid, ms, tok)] == 2))
                    if grp1 and grp2:
                        reg_sys.pending_semantic_fission = (m_cls, grp1, grp2)
                        return reg_sys
                    # Also handle split between active (1 or 2) and noop (0)
                    grp_act = tuple(sorted(tok for tok in m_toks if assign[(a_tid, ms, tok)] != 0))
                    grp_zero = tuple(sorted(tok for tok in m_toks if assign[(a_tid, ms, tok)] == 0))
                    if grp_act and grp_zero and cur_v == 0:
                        reg_sys.pending_semantic_fission = (m_cls, grp_act, grp_zero)
                        return reg_sys

            # All tokens inside each template agree on their causal role! Commit multi-template Link/Unlink rules.
            new_links: List[Tuple[int, int, int, int]] = []
            new_unlinks: List[Tuple[int, int, int, int, int, int]] = []
            for a_tid, (ac, ap, ms) in tmpl_action_info.items():
                if ms is None:
                    r = assign[(a_tid, None, None)]
                else:
                    m_cls = templates[a_tid].slot_classes[ms]
                    r = assign[(a_tid, ms, clustering.class_to_toks[m_cls][0])]
                if r == 1:
                    new_links.append((a_tid, next_lid, ac, ap))
                elif r == 2:
                    new_unlinks.append((a_tid, next_lid, ac, ap, p_rid, c_rid))

            if new_links:
                _, old_v, old_g = _evaluate_register_system(reg_sys, templates, multi_eps, clustering)
                trial = RelationalRegisterRule(
                    reg_types=dict(reg_sys.reg_types),
                    link_types={**reg_sys.link_types, next_lid: (c_cls, p_cls, c_rid, p_rid)},
                    direct_writes=list(reg_sys.direct_writes),
                    link_writes=list(reg_sys.link_writes) + new_links,
                    unlink_writes=list(reg_sys.unlink_writes) + new_unlinks,
                    eq_reads=list(reg_sys.eq_reads),
                    cobind_reads=list(reg_sys.cobind_reads),
                    in_domain_constraints=list(reg_sys.in_domain_constraints),
                )
                _, tv, tg = _evaluate_register_system(trial, templates, multi_eps, clustering)
                if tv < old_v and tg > old_g:
                    reg_sys = trial
                    next_lid += 1
                    break

    clean_eqs = []
    for eq in reg_sys.eq_reads:
        trial = RelationalRegisterRule(
            reg_types=dict(reg_sys.reg_types),
            link_types=dict(reg_sys.link_types),
            direct_writes=list(reg_sys.direct_writes),
            link_writes=list(reg_sys.link_writes),
            unlink_writes=list(reg_sys.unlink_writes),
            eq_reads=[eq],
        )
        sv, vl, gn = _evaluate_register_system(trial, templates, multi_eps, clustering)
        if vl == 0 and sv > 20.0:
            clean_eqs.append(eq)
    reg_sys.eq_reads = clean_eqs

    # Prune unused ("zombie") registers that have no verified reads and participate in no links!
    used_rids: Set[int] = set()
    for _, _, rid, _ in reg_sys.eq_reads:
        used_rids.add(rid)
    for _, (_, _, c_rid, p_rid) in reg_sys.link_types.items():
        used_rids.add(c_rid)
        used_rids.add(p_rid)
    if not used_rids:
        return None
    if len(used_rids) < len(reg_sys.reg_types):
        remap = {old_r: new_r for new_r, old_r in enumerate(sorted(used_rids))}
        reg_sys = RelationalRegisterRule(
            reg_types={remap[r]: v for r, v in reg_sys.reg_types.items() if r in remap},
            link_types={
                lid: (cc, pc, remap[cr], remap[pr])
                for lid, (cc, pc, cr, pr) in reg_sys.link_types.items()
            },
            direct_writes=[
                (wt, remap[r], wk, wv) for wt, r, wk, wv in reg_sys.direct_writes if r in remap
            ],
            link_writes=list(reg_sys.link_writes),
            unlink_writes=[
                (ut, lid, uc, up, remap[sr], remap[dr])
                for ut, lid, uc, up, sr, dr in reg_sys.unlink_writes
            ],
            eq_reads=[(rt, pi, remap[r], qi) for rt, pi, r, qi in reg_sys.eq_reads if r in remap],
            cobind_reads=[],
            in_domain_constraints=[],
        )

    # Step 3: Exact zero-violation CoBind preconditions
    for lid, (c_cls, p_cls, c_rid, p_rid) in reg_sys.link_types.items():
        for l_tid, l_lid, l_c, l_p in reg_sys.link_writes:
            if l_lid != lid:
                continue
            cand_cb = (l_tid, l_c, c_rid, l_p, p_rid, lid, "free")
            trial = RelationalRegisterRule(
                reg_types=dict(reg_sys.reg_types),
                link_types=dict(reg_sys.link_types),
                direct_writes=list(reg_sys.direct_writes),
                link_writes=list(reg_sys.link_writes),
                unlink_writes=list(reg_sys.unlink_writes),
                eq_reads=list(reg_sys.eq_reads),
                cobind_reads=list(reg_sys.cobind_reads) + [cand_cb],
                in_domain_constraints=list(reg_sys.in_domain_constraints),
            )
            _, tv, tg = _evaluate_register_system(trial, templates, multi_eps, clustering)
            _, cv, cg = _evaluate_register_system(reg_sys, templates, multi_eps, clustering)
            if tv == cv and tg > cg + 2.0:
                reg_sys = trial

        for u_tid, u_lid, u_c, u_p, _, _ in reg_sys.unlink_writes:
            if u_lid != lid:
                continue
            cand_cb = (u_tid, u_c, c_rid, u_p, p_rid, lid, "linked_to_anchor")
            trial = RelationalRegisterRule(
                reg_types=dict(reg_sys.reg_types),
                link_types=dict(reg_sys.link_types),
                direct_writes=list(reg_sys.direct_writes),
                link_writes=list(reg_sys.link_writes),
                unlink_writes=list(reg_sys.unlink_writes),
                eq_reads=list(reg_sys.eq_reads),
                cobind_reads=list(reg_sys.cobind_reads) + [cand_cb],
                in_domain_constraints=list(reg_sys.in_domain_constraints),
            )
            _, tv, tg = _evaluate_register_system(trial, templates, multi_eps, clustering)
            _, cv, cg = _evaluate_register_system(reg_sys, templates, multi_eps, clustering)
            if tv == cv and tg > cg + 2.0:
                reg_sys = trial

    # Step 4: Exact zero-violation InDomain scope constraints
    for tid, tmpl in templates.items():
        for si, s_cls in enumerate(tmpl.slot_classes):
            for rid, (k_cls, _) in reg_sys.reg_types.items():
                if s_cls != k_cls:
                    continue
                if any(w_tid == tid and w_rid == rid and wk == si for w_tid, w_rid, wk, _ in reg_sys.direct_writes):
                    continue
                cand_dom = (tid, si, rid)
                trial = RelationalRegisterRule(
                    reg_types=dict(reg_sys.reg_types),
                    link_types=dict(reg_sys.link_types),
                    direct_writes=list(reg_sys.direct_writes),
                    link_writes=list(reg_sys.link_writes),
                    unlink_writes=list(reg_sys.unlink_writes),
                    eq_reads=list(reg_sys.eq_reads),
                    cobind_reads=list(reg_sys.cobind_reads),
                    in_domain_constraints=list(reg_sys.in_domain_constraints) + [cand_dom],
                )
                _, tv, tg = _evaluate_register_system(trial, templates, multi_eps, clustering)
                _, cv, cg = _evaluate_register_system(reg_sys, templates, multi_eps, clustering)
                if tv == cv and tg > cg + 2.0:
                    reg_sys = trial
                    break

    saved, viol, net_gain = _evaluate_register_system(reg_sys, templates, multi_eps, clustering)
    if viol == 0 and net_gain > 10.0:
        reg_sys.mdl_saving_bits = net_gain
        return reg_sys
    return None


# =============================================================================
# FULL EVOLVED GENERATIVE LANGUAGE OBSERVER
# =============================================================================

@dataclass
class EvolvedLanguageTheory:
    vocab: TokenVocabulary
    clustering: VariableClustering
    line_delim: Optional[int]
    has_episode_delim: bool
    templates: Dict[int, SchemaTemplate]
    template_transitions: Dict[Tuple[int, int], Dict[int, float]]
    template_priors: Dict[int, float]
    episode_len_probs: Dict[int, float]
    coref_laws: Dict[int, CorefLaw]
    register_system: Optional[RelationalRegisterRule]
    fallback_bigram: Dict[int, Dict[int, float]]
    fallback_unigram: Dict[int, float]
    theory_bits: float
    train_data_bits: float
    train_total_mdl_bits: float
    test_oos_bits_per_byte: float
    used_structured_grammar: bool

    def _template_lookup(self) -> Dict[Tuple[int, ...], int]:
        return {t.class_pattern: tid for tid, t in self.templates.items()}

    def evaluate_bytes_nll_bits(self, data: bytes) -> float:
        tok_seq = self.vocab.encode(data)
        if not tok_seq:
            return 0.0

        if not self.used_structured_grammar or self.line_delim is None:
            bits = 0.0
            prev = -1
            for tok in tok_seq:
                if prev in self.fallback_bigram and tok in self.fallback_bigram[prev]:
                    p = self.fallback_bigram[prev][tok]
                else:
                    p = self.fallback_unigram.get(tok, 1e-6)
                bits += -math.log2(max(p, 1e-9))
                prev = tok
            return float(bits)

        episodes = _segment_into_episodes(tok_seq, self.line_delim, self.has_episode_delim)
        pat_to_tid = self._template_lookup()
        total_bits = 0.0

        for ep in episodes:
            if self.has_episode_delim:
                p_len = self.episode_len_probs.get(len(ep), 1e-3)
                total_bits += -math.log2(max(p_len, 1e-9))

            regs: Dict[int, Dict[int, int]] = {}
            links: Dict[int, Dict[int, Optional[int]]] = {}
            if self.register_system is not None:
                regs = {rid: {} for rid in self.register_system.reg_types}
                links = {lid: {} for lid in self.register_system.link_types}

            prev_tid = -1
            for step_idx, line_toks in enumerate(ep):
                cls_pat = tuple(self.clustering.tok_to_class.get(t, -1) for t in line_toks)
                tid = pat_to_tid.get(cls_pat)
                if tid is None:
                    total_bits += 6.0
                    for t in line_toks:
                        total_bits += -math.log2(max(self.fallback_unigram.get(t, 1e-6), 1e-9))
                    prev_tid = -1
                    continue

                sb = min(step_idx, 10)
                dist = self.template_transitions.get((prev_tid, sb)) or self.template_priors
                p_tid = dist.get(tid, 1e-4)
                total_bits += -math.log2(max(p_tid, 1e-9))

                tmpl = self.templates[tid]
                sv = tuple(line_toks[pos] for pos in tmpl.slot_positions)

                if tid in self.coref_laws:
                    law = self.coref_laws[tid]
                    used_by_cls: Dict[int, Set[int]] = defaultdict(set)
                    for gi, g in enumerate(law.groups):
                        first_pos = g[0]
                        cls_id = tmpl.slot_classes[first_pos]
                        val = sv[first_pos]
                        if not all(sv[idx] == val for idx in g):
                            total_bits += 12.0
                        if gi in law.pinned_constants:
                            if val == law.pinned_constants[gi]:
                                total_bits += 0.01
                            else:
                                total_bits += 12.0
                            continue
                        em = self.clustering.emission_probs[cls_id]
                        if law.distinct_groups:
                            rem = {k: v for k, v in em.items() if k not in used_by_cls[cls_id]}
                            z = sum(rem.values())
                            p_val = rem.get(val, 1e-6) / max(z, 1e-9)
                            used_by_cls[cls_id].add(val)
                        else:
                            p_val = em.get(val, 1e-6)
                        total_bits += -math.log2(max(p_val, 1e-9))
                elif self.register_system is not None:
                    rs = self.register_system
                    scored_slots: Set[int] = set()
                    for r_tid, p_idx, rid, q_idx in rs.eq_reads:
                        if r_tid == tid and sv[q_idx] in regs[rid]:
                            if sv[p_idx] == regs[rid][sv[q_idx]]:
                                total_bits += 0.01
                                scored_slots.add(p_idx)
                    for r_tid, p_idx, r_t, q_idx, r_a, lid, mode in rs.cobind_reads:
                        if r_tid != tid or p_idx in scored_slots:
                            continue
                        anchor = sv[q_idx]
                        cls_id = tmpl.slot_classes[p_idx]
                        members = self.clustering.class_to_toks[cls_id]
                        if mode == "linked_to_anchor" and lid is not None:
                            valid = [x for x in members if links[lid].get(x) == anchor]
                        elif mode == "free":
                            av = regs[r_a].get(anchor)
                            valid = [
                                x for x in members
                                if av is not None and regs[r_t].get(x) == av and (lid is None or links[lid].get(x) is None)
                            ]
                        else:
                            av = regs[r_a].get(anchor)
                            valid = [x for x in members if av is not None and regs[r_t].get(x) == av]
                        if sv[p_idx] in valid:
                            em = self.clustering.emission_probs[cls_id]
                            z = sum(em.get(x, 1e-6) for x in valid)
                            p_val = em.get(sv[p_idx], 1e-6) / max(z, 1e-9)
                            total_bits += -math.log2(max(p_val, 1e-9))
                            scored_slots.add(p_idx)
                    for r_tid, q_idx, rid in rs.in_domain_constraints:
                        if r_tid != tid or q_idx in scored_slots:
                            continue
                        if sv[q_idx] in regs[rid]:
                            cls_id = tmpl.slot_classes[q_idx]
                            em = self.clustering.emission_probs[cls_id]
                            valid = list(regs[rid].keys())
                            z = sum(em.get(x, 1e-6) for x in valid)
                            p_val = em.get(sv[q_idx], 1e-6) / max(z, 1e-9)
                            total_bits += -math.log2(max(p_val, 1e-9))
                            scored_slots.add(q_idx)
                    for si, val in enumerate(sv):
                        if si not in scored_slots:
                            cls_id = tmpl.slot_classes[si]
                            p_val = self.clustering.emission_probs[cls_id].get(val, 1e-6)
                            total_bits += -math.log2(max(p_val, 1e-9))

                    for w_tid, rid, k_idx, v_idx in rs.direct_writes:
                        if w_tid == tid:
                            kv, vv = sv[k_idx], sv[v_idx]
                            regs[rid][kv] = vv
                            for lid, (_, _, c_reg, p_reg) in rs.link_types.items():
                                if p_reg == rid:
                                    for ch, par in links[lid].items():
                                        if par == kv:
                                            regs[c_reg][ch] = vv
                    for l_tid, lid, c_idx, p_idx in rs.link_writes:
                        if l_tid == tid:
                            links[lid][sv[c_idx]] = sv[p_idx]
                    for u_tid, lid, c_idx, p_idx, src_r, dst_r in rs.unlink_writes:
                        if u_tid == tid:
                            links[lid][sv[c_idx]] = None
                            if sv[p_idx] in regs[src_r]:
                                regs[dst_r][sv[c_idx]] = regs[src_r][sv[p_idx]]
                else:
                    for si, val in enumerate(sv):
                        cls_id = tmpl.slot_classes[si]
                        p_val = self.clustering.emission_probs[cls_id].get(val, 1e-6)
                        total_bits += -math.log2(max(p_val, 1e-9))

                prev_tid = tid
        return float(total_bits)

    def sample_records(self, n_records: int = 100, seed: int = 123) -> List[str]:
        rng = np.random.default_rng(seed)
        if not self.used_structured_grammar or self.line_delim is None:
            toks = list(self.fallback_unigram.keys())
            ps = np.array([self.fallback_unigram[t] for t in toks], dtype=np.float64)
            ps /= np.sum(ps)
            return [
                self.vocab.decode(rng.choice(toks, size=40, p=ps)).decode("ascii", errors="replace")
                for _ in range(n_records)
            ]

        delim_bytes = self.vocab.id_to_bytes[self.line_delim]
        samples: List[str] = []

        def _sample_from_dict(d: Dict[int, float]) -> int:
            ks = list(d.keys())
            ps = np.array([d[k] for k in ks], dtype=np.float64)
            ps /= np.sum(ps)
            return int(ks[int(rng.choice(len(ks), p=ps))])

        for _ in range(n_records):
            ep_len = _sample_from_dict(self.episode_len_probs) if self.has_episode_delim else 1
            regs: Dict[int, Dict[int, int]] = {}
            links: Dict[int, Dict[int, Optional[int]]] = {}
            if self.register_system is not None:
                regs = {rid: {} for rid in self.register_system.reg_types}
                links = {lid: {} for lid in self.register_system.link_types}

            ep_lines: List[bytes] = []
            prev_tid = -1

            for step_idx in range(ep_len):
                sb = min(step_idx, 10)
                base_dist = self.template_transitions.get((prev_tid, sb)) or self.template_priors
                feasible_tids = {
                    tid: prob for tid, prob in base_dist.items() if self._is_template_feasible(tid, regs, links)
                }
                if not feasible_tids:
                    feasible_tids = {
                        tid: prob for tid, prob in self.template_priors.items() if self._is_template_feasible(tid, regs, links)
                    }
                if not feasible_tids:
                    break

                tid = _sample_from_dict(feasible_tids)
                tmpl = self.templates[tid]
                sv = self._sample_slots(tid, regs, links, rng)

                line_toks: List[int] = []
                slot_ptr = 0
                for ci in tmpl.class_pattern:
                    if ci in self.clustering.variable_classes:
                        line_toks.append(sv[slot_ptr])
                        slot_ptr += 1
                    else:
                        line_toks.append(self.clustering.class_to_toks[ci][0])
                ep_lines.append(self.vocab.decode(line_toks))

                if self.register_system is not None:
                    rs = self.register_system
                    for w_tid, rid, k_idx, v_idx in rs.direct_writes:
                        if w_tid == tid:
                            kv, vv = sv[k_idx], sv[v_idx]
                            regs[rid][kv] = vv
                            for lid, (_, _, c_reg, p_reg) in rs.link_types.items():
                                if p_reg == rid:
                                    for ch, par in links[lid].items():
                                        if par == kv:
                                            regs[c_reg][ch] = vv
                    for l_tid, lid, c_idx, p_idx in rs.link_writes:
                        if l_tid == tid:
                            links[lid][sv[c_idx]] = sv[p_idx]
                    for u_tid, lid, c_idx, p_idx, src_r, dst_r in rs.unlink_writes:
                        if u_tid == tid:
                            links[lid][sv[c_idx]] = None
                            if sv[p_idx] in regs[src_r]:
                                regs[dst_r][sv[c_idx]] = regs[src_r][sv[p_idx]]
                prev_tid = tid

            ending = (delim_bytes * 2) if self.has_episode_delim else delim_bytes
            raw_ep = delim_bytes.join(ep_lines) + ending
            samples.append(raw_ep.decode("ascii", errors="replace"))
        return samples

    def _is_template_feasible(
        self,
        tid: int,
        regs: Dict[int, Dict[int, int]],
        links: Dict[int, Dict[int, Optional[int]]],
    ) -> bool:
        if self.register_system is None:
            return True
        rs = self.register_system
        tmpl = self.templates[tid]
        for r_tid, q_idx, rid in rs.in_domain_constraints:
            if r_tid == tid and len(regs[rid]) == 0:
                return False
        for r_tid, p_idx, rid, q_idx in rs.eq_reads:
            if r_tid == tid and len(regs[rid]) == 0:
                return False
        for r_tid, p_idx, r_t, q_idx, r_a, lid, mode in rs.cobind_reads:
            if r_tid != tid:
                continue
            members_p = self.clustering.class_to_toks[tmpl.slot_classes[p_idx]]
            found = False
            for a in regs[r_a].keys():
                if mode == "linked_to_anchor" and lid is not None:
                    if any(links[lid].get(x) == a for x in members_p):
                        found = True
                        break
                elif mode == "free":
                    av = regs[r_a][a]
                    if any(regs[r_t].get(x) == av and (lid is None or links[lid].get(x) is None) for x in members_p):
                        found = True
                        break
                else:
                    av = regs[r_a][a]
                    if any(regs[r_t].get(x) == av for x in members_p):
                        found = True
                        break
            if not found:
                return False
        return True

    def _sample_slots(
        self,
        tid: int,
        regs: Dict[int, Dict[int, int]],
        links: Dict[int, Dict[int, Optional[int]]],
        rng: np.random.Generator,
    ) -> Tuple[int, ...]:
        tmpl = self.templates[tid]
        n_s = len(tmpl.slot_classes)
        if n_s == 0:
            return ()

        def _pick(cls_id: int, allowed: Optional[Sequence[int]] = None) -> int:
            em = self.clustering.emission_probs[cls_id]
            ks = list(allowed) if allowed is not None else list(em.keys())
            ps = np.array([em.get(k, 1e-6) for k in ks], dtype=np.float64)
            ps /= np.sum(ps)
            return int(ks[int(rng.choice(len(ks), p=ps))])

        if tid in self.coref_laws:
            law = self.coref_laws[tid]
            vals = [0] * n_s
            used_by_cls: Dict[int, Set[int]] = defaultdict(set)
            for gi, g in enumerate(law.groups):
                if gi in law.pinned_constants:
                    chosen = law.pinned_constants[gi]
                else:
                    cls_id = tmpl.slot_classes[g[0]]
                    all_m = self.clustering.class_to_toks[cls_id]
                    allowed = [x for x in all_m if x not in used_by_cls[cls_id]] if law.distinct_groups else all_m
                    if not allowed:
                        allowed = all_m
                    chosen = _pick(cls_id, allowed)
                    used_by_cls[cls_id].add(chosen)
                for idx in g:
                    vals[idx] = chosen
            return tuple(vals)

        if self.register_system is not None:
            rs = self.register_system
            vals: List[Optional[int]] = [None] * n_s
            for r_tid, p_idx, r_t, q_idx, r_a, lid, mode in rs.cobind_reads:
                if r_tid != tid:
                    continue
                members_p = self.clustering.class_to_toks[tmpl.slot_classes[p_idx]]
                valid_pairs: List[Tuple[int, int]] = []
                for a in regs[r_a].keys():
                    if mode == "linked_to_anchor" and lid is not None:
                        for x in members_p:
                            if links[lid].get(x) == a:
                                valid_pairs.append((a, x))
                    elif mode == "free":
                        av = regs[r_a][a]
                        for x in members_p:
                            if regs[r_t].get(x) == av and (lid is None or links[lid].get(x) is None):
                                valid_pairs.append((a, x))
                    else:
                        av = regs[r_a][a]
                        for x in members_p:
                            if regs[r_t].get(x) == av:
                                valid_pairs.append((a, x))
                if valid_pairs:
                    a_ch, x_ch = valid_pairs[int(rng.integers(0, len(valid_pairs)))]
                    vals[q_idx] = a_ch
                    vals[p_idx] = x_ch

            for r_tid, q_idx, rid in rs.in_domain_constraints:
                if r_tid == tid and vals[q_idx] is None and regs[rid]:
                    vals[q_idx] = _pick(tmpl.slot_classes[q_idx], list(regs[rid].keys()))

            for r_tid, p_idx, rid, q_idx in rs.eq_reads:
                if r_tid != tid:
                    continue
                if vals[q_idx] is None and regs[rid]:
                    vals[q_idx] = _pick(tmpl.slot_classes[q_idx], list(regs[rid].keys()))
                if vals[q_idx] is not None and vals[q_idx] in regs[rid]:
                    vals[p_idx] = regs[rid][vals[q_idx]]

            for si in range(n_s):
                if vals[si] is None:
                    vals[si] = _pick(tmpl.slot_classes[si])
            return tuple(int(v) for v in vals)

        return tuple(_pick(tmpl.slot_classes[i]) for i in range(n_s))

    def format_human_readable(self) -> str:
        lines = []
        lines.append("=== EVOLVED TOI + META-SIMMY GENERATIVE THEORY ===")
        lines.append(f"Vocabulary: {len(self.vocab.id_to_bytes)} tokens ({len(self.vocab.merges)} minted blackboard merges)")
        lines.append(f"Theory description length L(T*): {self.theory_bits:.1f} bits | Train total MDL: {self.train_total_mdl_bits:.1f} bits")
        lines.append(f"Held-out OOS: {self.test_oos_bits_per_byte:.4f} bits/byte")
        lines.append("\nDiscovered Latent Variable Classes (Hellinger Droplet Fusion):")
        for ci in sorted(self.clustering.variable_classes):
            toks_str = [self.vocab.id_to_bytes[t].decode("ascii", errors="replace") for t in self.clustering.class_to_toks[ci]]
            lines.append(f"  V{ci} ({len(toks_str)} members) = {toks_str}")
        if self.templates:
            lines.append(f"\nDiscovered Syntactic Schemas ({len(self.templates)} templates):")
            for tid, tmpl in sorted(self.templates.items()):
                parts = []
                for ci in tmpl.class_pattern:
                    if ci in self.clustering.variable_classes:
                        parts.append(f"<V{ci}>")
                    else:
                        s = self.vocab.id_to_bytes[self.clustering.class_to_toks[ci][0]].decode("ascii", errors="replace")
                        parts.append(s)
                lines.append(f"  T{tid}: {''.join(parts)}")
        if self.coref_laws:
            lines.append(f"\nDiscovered Within-Record Polymorphic Co-Reference Laws ({len(self.coref_laws)} laws):")
            for tid, law in sorted(self.coref_laws.items()):
                tmpl = self.templates[tid]
                slot_to_var = {}
                free_ctr = 0
                for gi, g in enumerate(law.groups):
                    if gi in law.pinned_constants:
                        lbl = self.vocab.id_to_bytes[law.pinned_constants[gi]].decode("ascii", errors="replace")
                    else:
                        lbl = f"${free_ctr}"
                        free_ctr += 1
                    for pos in g:
                        slot_to_var[pos] = lbl
                parts = []
                sp_idx = 0
                for ci in tmpl.class_pattern:
                    if ci in self.clustering.variable_classes:
                        parts.append(slot_to_var[sp_idx])
                        sp_idx += 1
                    else:
                        parts.append(self.vocab.id_to_bytes[self.clustering.class_to_toks[ci][0]].decode("ascii", errors="replace"))
                lines.append(
                    f"  Law(T{tid}): {''.join(parts)}  [free_vars={free_ctr}, distinct={law.distinct_groups}, saved={law.mdl_saving_bits:.0f} bits]"
                )
        if self.register_system is not None:
            rs = self.register_system
            lines.append(f"\nDiscovered Dynamic Relational Registers (saved {rs.mdl_saving_bits:.0f} bits, 0 violations):")
            for rid, (ck, cv) in sorted(rs.reg_types.items()):
                lines.append(f"  Register M{rid}: V{ck} -> V{cv}")
            for lid, (cc, pc, cr, pr) in sorted(rs.link_types.items()):
                lines.append(f"  Transitive Link L{lid}: V{cc} attached_to V{pc} (propagates M{pr} -> M{cr})")
            for w_tid, rid, k, v in rs.direct_writes:
                lines.append(f"  Write:  on T{w_tid} -> M{rid}[slot{k}] := slot{v}")
            for l_tid, lid, c, p in rs.link_writes:
                lines.append(f"  Link:   on T{l_tid} -> L{lid}[slot{c}] := slot{p}")
            for u_tid, lid, c, p, sr, dr in rs.unlink_writes:
                lines.append(f"  Unlink: on T{u_tid} -> L{lid}[slot{c}] := None; M{dr}[slot{c}] := M{sr}[slot{p}]")
            for r_tid, p, rid, q in rs.eq_reads:
                lines.append(f"  EqRead: on T{r_tid} -> slot{p} == M{rid}[slot{q}]")
            for r_tid, p, rt, q, ra, lid, mode in rs.cobind_reads:
                lines.append(f"  CoBind: on T{r_tid} -> slot{p} obeys ({mode}) against slot{q} via (M{rt}, M{ra}, L{lid})")
            for r_tid, q, rid in rs.in_domain_constraints:
                lines.append(f"  Scope:  on T{r_tid} -> slot{q} in dom(M{rid})")
        return "\n".join(lines)


def _evolve_single_lineage(
    train_bytes: bytes,
    test_bytes: bytes,
    max_merges: int,
    protect_hubs: bool,
    allow_collocations: bool,
    seed: int = 42,
) -> EvolvedLanguageTheory:
    """Evolve one observer lineage at a specific Blackboard tokenization granularity."""
    vocab, train_seq, _ = evolve_blackboard_tokenizer(
        train_bytes,
        max_merges=max_merges,
        min_gain_bits=15.0,
        protect_hubs=protect_hubs,
        allow_collocations=allow_collocations,
    )

    V = len(vocab.id_to_bytes)
    u_cnt = Counter(train_seq)
    u_tot = float(sum(u_cnt.values()) + 0.5 * V)
    fb_unigram = {t: (u_cnt.get(t, 0) + 0.5) / u_tot for t in range(V)}
    b_cnt: Dict[int, Counter] = defaultdict(Counter)
    for i in range(len(train_seq) - 1):
        b_cnt[train_seq[i]][train_seq[i + 1]] += 1
    fb_bigram: Dict[int, Dict[int, float]] = {}
    for a, cnts in b_cnt.items():
        tot = float(sum(cnts.values()) + 0.5 * V)
        fb_bigram[a] = {b: (cnts.get(b, 0) + 0.5) / tot for b in range(V)}

    # Stage 2: Self-Dual Hellinger Droplet Variable Fusion (Order-1 + Order-2 + Cross-Window MI!)
    clustering = evolve_variable_classes(train_seq, vocab, seed=seed)

    # Stage 3: Epistemic-Cut Boundary & Schema Template Discovery
    line_delim, ep_delim = _detect_epistemic_cut_delimiters(train_seq, clustering)
    has_ep_delim = ep_delim is not None

    templates: Dict[int, SchemaTemplate] = {}
    tmpl_trans: Dict[Tuple[int, int], Dict[int, float]] = {}
    tmpl_priors: Dict[int, float] = {}
    ep_len_probs: Dict[int, float] = {}
    coref_laws: Dict[int, CorefLaw] = {}
    reg_sys: Optional[RelationalRegisterRule] = None
    used_structured = False

    if line_delim is not None:
        episodes = _segment_into_episodes(train_seq, line_delim, has_ep_delim)
        pat_counts: Counter = Counter()
        for ep in episodes:
            for line_toks in ep:
                cls_pat = tuple(clustering.tok_to_class[t] for t in line_toks)
                pat_counts[cls_pat] += 1

        kept_pats = [pat for pat, cnt in pat_counts.most_common() if cnt >= 3]
        coverage = sum(pat_counts[p] for p in kept_pats) / max(sum(pat_counts.values()), 1)

        if len(kept_pats) >= 1 and coverage >= 0.85:
            used_structured = True
            pat_to_tid: Dict[Tuple[int, ...], int] = {}
            for tid, pat in enumerate(kept_pats):
                slot_pos = tuple(i for i, ci in enumerate(pat) if ci in clustering.variable_classes)
                slot_cls = tuple(pat[i] for i in slot_pos)
                templates[tid] = SchemaTemplate(tid, pat, slot_pos, slot_cls)
                pat_to_tid[pat] = tid

            parsed_eps: List[List[ParsedLine]] = []
            len_cnts: Counter = Counter()
            trans_cnts: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
            prior_cnts: Counter = Counter()

            for ep in episodes:
                p_ep: List[ParsedLine] = []
                prev_tid = -1
                valid_ep = True
                for step_idx, line_toks in enumerate(ep):
                    cls_pat = tuple(clustering.tok_to_class[t] for t in line_toks)
                    tid = pat_to_tid.get(cls_pat)
                    if tid is None:
                        valid_ep = False
                        break
                    tmpl = templates[tid]
                    sv = tuple(line_toks[pos] for pos in tmpl.slot_positions)
                    p_ep.append(ParsedLine(tid, sv))
                    sb = min(step_idx, 10)
                    trans_cnts[(prev_tid, sb)][tid] += 1
                    prior_cnts[tid] += 1
                    prev_tid = tid
                if valid_ep and p_ep:
                    parsed_eps.append(p_ep)
                    len_cnts[len(p_ep)] += 1

            p_tot = float(sum(prior_cnts.values()))
            tmpl_priors = {tid: c / p_tot for tid, c in prior_cnts.items()}
            for key, cnts in trans_cnts.items():
                kt = float(sum(cnts.values()))
                tmpl_trans[key] = {tid: c / kt for tid, c in cnts.items()}
            l_tot = float(sum(len_cnts.values()))
            ep_len_probs = {ln: c / l_tot for ln, c in len_cnts.items()}

            # Stage 4A: Within-Record Slot Co-Reference Anti-Unification
            coref_laws = discover_coref_laws(templates, parsed_eps, clustering)

            # Stage 4B: Cross-Record Dynamic Relational Registers (for multi-line episodes!)
            # If Horizon Extinction detects that a syntactic verb class fuses opposing causal actions
            # (e.g. Link vs Unlink!), perform Semantic Fission of that class, rebuild templates, and re-run!
            if has_ep_delim:
                reg_sys = evolve_relational_registers(templates, parsed_eps, clustering, seed=seed)
                if reg_sys is not None and reg_sys.pending_semantic_fission is not None:
                    f_cls, grp_a, grp_b = reg_sys.pending_semantic_fission
                    rem_toks = [t for t in clustering.class_to_toks[f_cls] if t not in grp_a and t not in grp_b]
                    raw_cnts = Counter(train_seq)
                    new_classes = [
                        list(clustering.class_to_toks[ci])
                        for ci in sorted(clustering.class_to_toks.keys())
                        if ci != f_cls
                    ]
                    new_classes.append(list(grp_a))
                    new_classes.append(list(grp_b))
                    if rem_toks:
                        new_classes.append(rem_toks)
                    new_classes.sort(key=lambda c: (0 if len(c) >= 2 else 1, -sum(raw_cnts[t] for t in c), c[0]))
                    t2c, c2t, eprob, sing, vcls = {}, {}, {}, set(), set()
                    for ci, mem in enumerate(new_classes):
                        c2t[ci] = list(mem)
                        for t in mem:
                            t2c[t] = ci
                        if len(mem) == 1:
                            sing.add(ci)
                            eprob[ci] = {mem[0]: 1.0}
                        else:
                            vcls.add(ci)
                            tot = float(sum(raw_cnts[t] + 0.5 for t in mem))
                            eprob[ci] = {t: float(raw_cnts[t] + 0.5) / tot for t in mem}
                    clustering = VariableClustering(t2c, c2t, eprob, clustering.mdl_bits, sing, vcls)

                    # Re-segment templates & transitions cleanly under fissioned semantic classes!
                    pat_counts = Counter()
                    for ep in episodes:
                        for line_toks in ep:
                            pat_counts[tuple(clustering.tok_to_class[t] for t in line_toks)] += 1
                    kept_pats = [pat for pat, cnt in pat_counts.most_common() if cnt >= 3]
                    templates = {}
                    pat_to_tid = {}
                    for tid, pat in enumerate(kept_pats):
                        slot_pos = tuple(i for i, ci in enumerate(pat) if ci in clustering.variable_classes)
                        slot_cls = tuple(pat[i] for i in slot_pos)
                        templates[tid] = SchemaTemplate(tid, pat, slot_pos, slot_cls)
                        pat_to_tid[pat] = tid
                    parsed_eps = []
                    len_cnts = Counter()
                    trans_cnts = defaultdict(Counter)
                    prior_cnts = Counter()
                    for ep in episodes:
                        p_ep = []
                        prev_tid = -1
                        valid_ep = True
                        for step_idx, line_toks in enumerate(ep):
                            tid = pat_to_tid.get(tuple(clustering.tok_to_class[t] for t in line_toks))
                            if tid is None:
                                valid_ep = False
                                break
                            tmpl = templates[tid]
                            sv = tuple(line_toks[pos] for pos in tmpl.slot_positions)
                            p_ep.append(ParsedLine(tid, sv))
                            trans_cnts[(prev_tid, min(step_idx, 10))][tid] += 1
                            prior_cnts[tid] += 1
                            prev_tid = tid
                        if valid_ep and p_ep:
                            parsed_eps.append(p_ep)
                            len_cnts[len(p_ep)] += 1
                    p_tot = float(sum(prior_cnts.values()))
                    tmpl_priors = {tid: c / p_tot for tid, c in prior_cnts.items()}
                    tmpl_trans = {k: {tid: c / float(sum(v.values())) for tid, c in v.items()} for k, v in trans_cnts.items()}
                    l_tot = float(sum(len_cnts.values()))
                    ep_len_probs = {ln: c / l_tot for ln, c in len_cnts.items()}
                    coref_laws = discover_coref_laws(templates, parsed_eps, clustering)
                    reg_sys = evolve_relational_registers(templates, parsed_eps, clustering, seed=seed)

    theory_bits = vocab.definition_bits()
    if used_structured:
        n_cls = clustering.num_classes()
        theory_bits += len(clustering.tok_to_class) * math.log2(max(n_cls, 2))
        for tmpl in templates.values():
            theory_bits += 2.0 + len(tmpl.class_pattern) * math.log2(max(n_cls, 2))
        n_param = sum(max(0, len(m) - 1) for m in clustering.class_to_toks.values())
        n_param += sum(max(0, len(d) - 1) for d in tmpl_trans.values())
        theory_bits += 0.5 * n_param * math.log2(max(len(train_seq), 2))
        for law in coref_laws.values():
            theory_bits += 4.0 * len(templates[law.template_id].slot_classes)
        if reg_sys is not None:
            theory_bits += reg_sys.structural_bits()
    else:
        theory_bits += 0.5 * max(0, V - 1) * math.log2(max(len(train_seq), 2))

    theory = EvolvedLanguageTheory(
        vocab=vocab,
        clustering=clustering,
        line_delim=line_delim,
        has_episode_delim=has_ep_delim,
        templates=templates,
        template_transitions=tmpl_trans,
        template_priors=tmpl_priors,
        episode_len_probs=ep_len_probs,
        coref_laws=coref_laws,
        register_system=reg_sys,
        fallback_bigram=fb_bigram,
        fallback_unigram=fb_unigram,
        theory_bits=float(theory_bits),
        train_data_bits=0.0,
        train_total_mdl_bits=0.0,
        test_oos_bits_per_byte=0.0,
        used_structured_grammar=used_structured,
    )
    train_data_bits = theory.evaluate_bytes_nll_bits(train_bytes)
    theory.train_data_bits = train_data_bits
    theory.train_total_mdl_bits = theory.theory_bits + train_data_bits
    test_bits = theory.evaluate_bytes_nll_bits(test_bytes)
    theory.test_oos_bits_per_byte = test_bits / max(len(test_bytes), 1)
    return theory


def evolve_language_observer(
    train_bytes: bytes,
    test_bytes: bytes,
    seed: int = 42,
) -> EvolvedLanguageTheory:
    """Multi-Lineage Competing Observers under Exact End-to-End Two-Part MDL (Zero Hints!).

    Spawns 4 competing observer lineages at distinct tokenization granularities —
    ALL strictly scored on the EXACT SAME training-only end-to-end Two-Part MDL
    `L(T*) + L(train_bytes | T*)` (NEVER peeking at `test_bytes`!):
      - Lineage 0: Atomic bytes (0 merges — lets symbolic/algebraic structure shine uncut!)
      - Lineage 1: Hub-protected word Blackboard (lexeme level)
      - Lineage 2: Hub-protected word + deterministic collocation Blackboard (phrase level)
      - Lineage 3: Unconstrained Bigram Blackboard (fallback general byte compressor)
    The competing lineage minimizing training Two-Part MDL wins via TOI Meta-Droplet selection!
    """
    specs = [
        (0, False, False),
        (120, True, False),
        (120, True, True),
        (80, False, False),
    ]
    candidates: List[EvolvedLanguageTheory] = []
    for idx, (mm, ph, ac) in enumerate(specs):
        cand = _evolve_single_lineage(
            train_bytes,
            test_bytes,
            max_merges=mm,
            protect_hubs=ph,
            allow_collocations=ac,
            seed=seed + idx,
        )
        candidates.append(cand)

    # Select strictly by TRAINING Two-Part MDL (zero test leakage!)
    best = min(candidates, key=lambda c: c.train_total_mdl_bits)
    return best
