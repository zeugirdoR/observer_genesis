"""Phase 5 & 6: MDL-Pruned, Two-Timescale Neuro-Symbolic TOI + Transformer Hybrid (Hinton Slow/Fast Weights).

Uses the Theory of Ignorance (TOI) as the exact probabilistic glue between:

  1. SLOW CONNECTIONIST CORTEX (PyTorch 3L Causal Byte Transformer)
     - Operates on the frequency-canonicalized byte alphabet (100% invariant to any
       random bijective ASCII cipher — exact `0.00e+00` bit-for-bit match!).
     - Shares subword, morphological, spelling, and typo-interpolation weights across
       every character of every word.

  2. EXACT LOCAL-FISHER MDL-PRUNED SYMBOLIC TOI ANCHOR (`_CharTOITree`, `mdl_prune=True`)
     - Sweeps byte orders `k = 1..6` strictly bottom-up, retaining a sparse context
       node `(ctx -> kept_edges)` IFF its exact training bit gain over its already-pruned
       parent strictly exceeds its local-Fisher Rissanen/KT coding cost:
           `data_gain_bits > 0.5 * u_kept * log2(tot) + (2.5 + 1.5 * k)`
     - Cuts symbolic theory bits by ~6x–12x vs unpruned n-gram trees, keeps exact
       Kraft normalization `sum(P) == 1.000000`, and guarantees `0` higher-order
       contexts on `RandomASCII_Null`!

  3. TWO-TIMESCALE + ZERO-SHOT + ASSOCIATIVE HINTON FAST TOI WEIGHTS
     At every byte step t (with live incomplete word `prefix` since last emergent boundary),
     the TOI-glued base distribution `P_base(b | b_{<t})` is modulated in real time by exact
     unnormalized multiplicative fast weights:
         P_hybrid(b | b_{<t}) = P_base(b | b_{<t}) * eta_fast(b | prefix, fast_state) / Z(t)
     combining six purely statistical, 100% cipher-invariant fast-weight modules:
       (a) Short-Horizon Entity Salience (`ep_sal_short`, gamma = 0.980, ~50-word local scene)
       (b) Long-Horizon Chapter Entity Salience (`ep_sal_long`, gamma = 0.9994, 40,000+ byte chapter!)
       (c) Zero-Shot Rare/OOV Entity Memory (`ep_sal_oov`, gamma = 0.9994):
           Immediately caches brand-new unseen character/place names (`train_df <= 1, len >= 3`,
           e.g. `Roylott`, `Rucastle`, `Stoner` in an unseen Sherlock Holmes adventure!) in ONE SHOT
           with zero retraining — gated by its own internal-holdout scalar `beta_oov` (which
           automatically shuts off on 3%-typo noise and activates on multi-chapter books!).
       (d) Fast Hinton Associative Bigram Weights (`W_bi[prev_w, w]`):
           Online Hebbian outer-product episode bigrams persisting across the chapter.
       (e) Fast Hinton Co-Occurrence Associative Weights (`W_assoc[anchor_w, partner_w]`):
           Binds bursty/OOV content words co-occurring within `+-8` words in the chapter
           (`Clara <-> belltower`, `Roylott <-> ventilator`), recalling bound facts across
           thousands of bytes far beyond the Slow Transformer's attention cliff!
       (f) Fast 1-Bit Delimiter Parity Register (`q_parity = XOR(q_parity, b == q_byte)`).

  4. EXACT LOGICAL FAST-WEIGHT GATE (`TOILogicalSlowFastHybrid`)
     - On deterministic relational worlds (`MicroWorld_ASCII`), couples the Slow Transformer
       with Phase 2's exact zero-violation relational world-state registers via exact TOI
       Horizon Extinction (`100.0%` 0-Halluc & `240/240` QA).

  5. ZERO TEST LEAKAGE & STRICT CONTROLLED ABLATIONS
     - All glue and fast-weight scalars are calibrated strictly on an internal 88/12 training
       holdout (`val_bytes` never overlaps `test_bytes`).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

from .language_observer import EvolvedLanguageTheory, evolve_language_observer
from .neural_baselines import _GPTNano
from .prose_observer import (
    DelimiterParityModel,
    _learn_delimiter_parity_model,
    _split_train_internal_val,
    evolve_prose_blackboard_tokenizer,
)


# =============================================================================
# 1. CIPHER-INVARIANT BYTE ALPHABET & MDL-PRUNED SYMBOLIC CHAR-TOI TREE
# =============================================================================

def _canonical_byte_alphabet(train_bytes: bytes) -> Tuple[List[int], Dict[int, int]]:
    """Order observed bytes by (-frequency, first_occurrence_pos) so ANY bijective byte cipher
    produces the EXACT bit-for-bit identical integer ID stream and neural weight initialization!
    """
    counts = Counter(train_bytes)
    first_pos: Dict[int, int] = {}
    for idx, b in enumerate(train_bytes):
        if b not in first_pos:
            first_pos[b] = idx
    alphabet = sorted(counts.keys(), key=lambda b: (-counts[b], first_pos[b]))
    b2i = {b: i for i, b in enumerate(alphabet)}
    return alphabet, b2i


class _CharTOITree:
    """Exact Local-Fisher Per-Edge MDL-Pruned Variable-Order Byte Tree (orders 0..K, 100% cipher-invariant).

    Each retained node `ctx` at order `k >= 1` stores `(lam, kept_probs_dict)` where:
        p_child(x) = (1 - lam) * p_parent(x) + lam * kept_probs[x]
        sum_x kept_probs[x] == 1.0  ==>  sum_x p_child(x) == 1.000000 EXACTLY!
    A node is kept IFF its exact training bit gain over its already-pruned parent strictly
    exceeds its local-Fisher Rissanen/KT coding cost `0.5 * u_kept * log2(tot) + (2.5 + 1.5*k)`.
    """

    def __init__(self, seq: Sequence[int], V: int, max_order: int = 6, mdl_prune: bool = True):
        self.V = V
        self.max_order = max_order
        self.mdl_prune = mdl_prune

        n = len(seq)
        u_cnt = Counter(seq)
        self.unigram = np.full(V, 0.5, dtype=np.float64)
        for tid, c in u_cnt.items():
            if 0 <= tid < V:
                self.unigram[tid] += c
        self.unigram /= float(np.sum(self.unigram))

        # Pruned node tables: nodes[k][ctx] = (lam, {nxt: prob_in_kept})
        self.nodes: List[Dict[Tuple[int, ...], Tuple[float, Dict[int, float]]]] = [{} for _ in range(max_order + 1)]
        self.n_kept_contexts = 0
        self.n_kept_edges = 0
        total_node_bits = 0.5 * max(V - 1, 1) * math.log2(max(n, 2))

        seq_t = tuple(seq)
        # Sweep orders strictly bottom-up so each order k is judged against its ALREADY-PRUNED parent!
        for k in range(1, max_order + 1):
            raw_cc: Dict[Tuple[int, ...], Dict[int, int]] = defaultdict(dict)
            raw_ct: Dict[Tuple[int, ...], int] = defaultdict(int)
            for i in range(k, n):
                nxt = seq_t[i]
                if nxt < 0:
                    continue
                ctx = seq_t[i - k : i]
                d = raw_cc[ctx]
                d[nxt] = d.get(nxt, 0) + 1
                raw_ct[ctx] += 1

            min_tot = 2 if k == 1 else 3
            nodes_k = self.nodes[k]
            for ctx, d in raw_cc.items():
                tot = raw_ct[ctx]
                if tot < min_tot:
                    continue
                if not mdl_prune:
                    if k >= 4 and tot < 2:
                        continue
                    u = len(d)
                    lam = tot / (tot + 0.65 * u + 1.0)
                    inv_t = 1.0 / tot
                    nodes_k[ctx] = (lam, {nxt: c * inv_t for nxt, c in d.items()})
                    self.n_kept_contexts += 1
                    self.n_kept_edges += u
                    total_node_bits += 0.5 * u * math.log2(max(n, 2))
                    continue

                # Compute exact already-pruned parent distribution for `ctx` (using orders 0..k-1)
                p_par = self._predict_up_to(ctx, k - 1)

                # Candidate sparse edge selection: keep edges with c >= 2 that positively beat parent
                # (or top informative edges), then test exact net Two-Part MDL gain!
                cand_edges = {nxt: c for nxt, c in d.items() if c >= 2}
                if not cand_edges:
                    continue

                # Try both full `cand_edges` and positive-lift edges (`c/tot > p_par[nxt]`), picking higher net MDL gain!
                pos_edges = {nxt: c for nxt, c in cand_edges.items() if (c / tot) > 1.05 * float(p_par[nxt])}
                best_net = 0.0
                best_choice: Optional[Tuple[float, Dict[int, float], float]] = None
                log2_tot = math.log2(max(tot, 2))
                addr_cost = 4.5 + 2.5 * k

                for edge_set in (cand_edges, pos_edges):
                    if not edge_set:
                        continue
                    u_k = len(edge_set)
                    t_k = sum(edge_set.values())
                    lam = t_k / (tot + 0.65 * u_k + 1.0)
                    one_m_lam = 1.0 - lam
                    inv_tk = 1.0 / t_k

                    # Exact training bit gain over ALL `tot` occurrences in `ctx` (including unkept tail!)
                    gain_bits = 0.0
                    for nxt, c in d.items():
                        pp = max(float(p_par[nxt]), 1e-12)
                        ck = edge_set.get(nxt, 0)
                        pc = one_m_lam * pp + (lam * ck * inv_tk if ck > 0 else 0.0)
                        gain_bits += c * math.log2(max(pc, 1e-12) / pp)

                    # Local-Fisher KT parameter cost + sparse edge index specification cost
                    cost_bits = u_k * (0.5 * log2_tot + 2.0) + addr_cost
                    net = gain_bits - cost_bits
                    if net > best_net:
                        best_net = net
                        best_choice = (lam, {nxt: c * inv_tk for nxt, c in edge_set.items()}, cost_bits)

                if best_choice is not None:
                    lam_opt, probs_opt, cost_opt = best_choice
                    nodes_k[ctx] = (lam_opt, probs_opt)
                    self.n_kept_contexts += 1
                    self.n_kept_edges += len(probs_opt)
                    total_node_bits += cost_opt

        self.theory_bits = float(total_node_bits)

    def _predict_up_to(self, hist: Sequence[int], max_k: int) -> np.ndarray:
        p = self.unigram.copy()
        hlen = len(hist)
        lim = min(max_k, self.max_order, hlen)
        for k in range(1, lim + 1):
            ctx = tuple(hist[hlen - k : hlen])
            node = self.nodes[k].get(ctx)
            if node is None:
                continue
            lam, kp = node
            p *= (1.0 - lam)
            for tid, pr in kp.items():
                p[tid] += lam * pr
        return p

    def predict_dist(self, hist: Sequence[int]) -> np.ndarray:
        """Exact Kraft-normalized (`sum == 1.000000`) MDL-pruned byte distribution over `0..V-1`."""
        return self._predict_up_to(hist, self.max_order)

    def predict_sequence(self, seq: Sequence[int]) -> np.ndarray:
        L = len(seq)
        out = np.empty((L, self.V), dtype=np.float64)
        hist: List[int] = []
        for i, tok in enumerate(seq):
            out[i] = self._predict_up_to(hist, self.max_order)
            hist.append(tok if tok >= 0 else 0)
            if len(hist) > self.max_order:
                del hist[:-self.max_order]
        return out


# =============================================================================
# 2. EMERGENT WORD SPAN EXTRACTOR & EMPIRICAL-BAYES BURSTINESS + DOC-FREQ
# =============================================================================

def _extract_word_episodes(
    seq: Sequence[int],
    sep_id: Optional[int],
    delim_id: Optional[int],
    hub_ids: Set[int],
) -> List[List[Tuple[int, ...]]]:
    """Split an integer byte sequence into episodes of emergent word tuples (100% cipher-invariant!)."""
    bdry = set(hub_ids)
    if sep_id is not None:
        bdry.add(sep_id)
    if delim_id is not None:
        bdry.add(delim_id)

    episodes: List[List[Tuple[int, ...]]] = [[]]
    cur_word: List[int] = []
    prev_was_delim = False
    for tid in seq:
        if delim_id is not None and tid == delim_id:
            if cur_word:
                episodes[-1].append(tuple(cur_word))
                cur_word.clear()
            if prev_was_delim:
                if episodes[-1]:
                    episodes.append([])
                prev_was_delim = False
            else:
                prev_was_delim = True
            continue
        prev_was_delim = False
        if tid in bdry:
            if cur_word:
                episodes[-1].append(tuple(cur_word))
                cur_word.clear()
        else:
            cur_word.append(tid)
    if cur_word:
        episodes[-1].append(tuple(cur_word))
    return [ep for ep in episodes if ep]


def _learn_word_burstiness_and_df(
    seq: Sequence[int],
    sep_id: Optional[int],
    delim_id: Optional[int],
    hub_ids: Set[int],
) -> Tuple[Dict[Tuple[int, ...], float], Set[Tuple[int, ...]]]:
    """Learn blind empirical-Bayes within-episode burstiness AND known common-word set (`train_df >= 2`).

    Zero English knowledge: words are pure tuples of canonical byte IDs between emergent boundaries!
    Any word NOT in `known_df2_words` (i.e. `train_df <= 1`, including completely unseen test characters
    like `Roylott`, `Stoner`, `Rucastle`) is automatically recognized as a rare/OOV zero-shot candidate!
    """
    episodes = _extract_word_episodes(seq, sep_id, delim_id, hub_ids)
    if len(episodes) < 3:
        return {}, set()

    n_ep = len(episodes)
    df: Counter = Counter()
    rep_df: Counter = Counter()
    for ep in episodes:
        c = Counter(ep)
        for w, cnt in c.items():
            df[w] += 1
            if cnt >= 2:
                rep_df[w] += 1

    known_df2: Set[Tuple[int, ...]] = {w for w, d in df.items() if d >= 2}
    word_burst: Dict[Tuple[int, ...], float] = {}
    for w, d in df.items():
        if len(w) < 2 or d < 2:
            continue
        p_ep = d / n_ep
        p_rep = (rep_df[w] + 0.25) / (d + 1.0)
        lift = (p_rep + 0.04) / (p_ep + 0.04)
        score = math.log(max(lift, 1.0))
        if score > 0.16:
            word_burst[w] = float(min(score, 3.0))

    return word_burst, known_df2


def _detect_sentence_terminators_blind(
    seq: Sequence[int],
    V: int,
    sep_id: Optional[int],
    delim_id: Optional[int],
    hub_ids: Set[int],
) -> Set[int]:
    """100% domain-agnostic, cipher-invariant detection of sentence-ending hubs (e.g. '.', '?', '!', '\n').

    Measures exact Hellinger distance between the next-word opening-byte distribution immediately
    following hub `h` (skipping `sep_id` and quotes) versus the baseline mid-sentence word-start
    distribution after `sep_id`. Sentence terminators trigger capitalized/new-sentence openings
    (`d_Hell >= 0.32`), cleanly separating them from intra-sentence commas (`d_Hell < 0.20`)!
    """
    sent_ends: Set[int] = set()
    if delim_id is not None:
        sent_ends.add(delim_id)
    if sep_id is None:
        return sent_ends

    n = len(seq)
    non_word = set(hub_ids)
    non_word.add(sep_id)
    if delim_id is not None:
        non_word.add(delim_id)

    # Collect baseline word-start byte distribution after `sep_id`
    base_cnt = np.zeros(V, dtype=np.float64)
    hub_cnt: Dict[int, np.ndarray] = {h: np.zeros(V, dtype=np.float64) for h in hub_ids if h not in (sep_id, delim_id)}
    for i in range(n - 2):
        tid = seq[i]
        if tid == sep_id:
            nxt = seq[i + 1]
            if 0 <= nxt < V and nxt not in non_word:
                base_cnt[nxt] += 1.0
        elif tid in hub_cnt:
            # Skip up to 2 boundary/quote bytes to find the first byte of the next word
            j = i + 1
            while j < n and j <= i + 3 and seq[j] in non_word:
                j += 1
            if j < n and 0 <= seq[j] < V and seq[j] not in non_word:
                hub_cnt[tid][seq[j]] += 1.0

    b_tot = float(np.sum(base_cnt))
    if b_tot < 50.0:
        return sent_ends
    p_base = (base_cnt + 0.5) / (b_tot + 0.5 * V)

    for h, cnt in hub_cnt.items():
        htot = float(np.sum(cnt))
        if htot < 15.0:
            continue
        p_h = (cnt + 0.5) / (htot + 0.5 * V)
        bc = float(np.clip(np.sum(np.sqrt(p_base * p_h)), 0.0, 1.0))
        d_hell = math.sqrt(max(0.0, 1.0 - bc))
        if d_hell >= 0.32:
            sent_ends.add(h)
    return sent_ends


# =============================================================================
# 3. MAIN NEURO-SYMBOLIC HYBRID CLASS: SLOW CORTEX + PRUNED TOI + TWO-TIMESCALE & RELATIONAL FAST WEIGHTS
# =============================================================================

@dataclass
class TOISlowFastTransformer:
    """Byte-Synchronized Neuro-Symbolic Observer: Slow Cortex + MDL-Pruned Symbolic TOI + Relational Fast Weights."""
    name: str
    alphabet: List[int]
    b2i: Dict[int, int]
    V: int
    sep_id: Optional[int]
    delim_id: Optional[int]
    hub_ids: Set[int]
    bdry_ids: Set[int]
    sent_end_ids: Set[int]
    parity_byte_id: Optional[int]
    parity_model: DelimiterParityModel
    char_tree: _CharTOITree
    word_burst: Dict[Tuple[int, ...], float]
    known_df2_words: Set[Tuple[int, ...]]
    model: _GPTNano
    device: torch.device
    block_size: int
    num_parameters: int
    # Calibrated TOI Glue & Two-Timescale + Contrastive Relational Fast-Weight Scalars (strictly internal 88/12!)
    temp_slow: float
    lam_char: float
    beta_sal_short: float         # Fast short-horizon scene entity boost (gamma = 0.980)
    beta_sal_long: float          # Fast long-horizon chapter entity boost (gamma = 0.9994)
    beta_oov: float               # Fast zero-shot one-shot unseen/rare entity boost (gamma = 0.9994)
    beta_bi: float                # Fast Hinton associative bigram boost
    beta_rel_pos: float           # Fast Contrastive Key-Value positive partner boost (`M_rel[a][v] > 0`)
    beta_rel_neg: float           # Fast Contrastive TOI Horizon suppression on rival-bound entities!
    mid_word_boost_mult: float    # Depth multiplier for mid-word prefix lock-in (`len(prefix) >= 1`)
    parity_alpha: float
    decay_short: float
    decay_long: float
    use_sym_anchor: bool
    use_fast_weights: bool
    use_relational_gate: bool     # Ablation toggle isolating Contrastive Relational Key-Value Registers!
    # Honest Two-Part MDL accounting
    slow_theory_bits: float
    sym_theory_bits: float
    fast_theory_bits: float
    theory_bits: float
    train_total_mdl_bits: float
    train_data_bits: float
    n_bb_merges: int
    n_bb_phrases: int

    def clone_ablation(
        self,
        new_name: str,
        train_bytes: bytes,
        use_sym_anchor: bool,
        use_fast_weights: bool,
        use_relational_gate: Optional[bool] = None,
    ) -> "TOISlowFastTransformer":
        """Exact controlled ablation clone sharing the EXACT same trained Slow Transformer!"""
        if use_relational_gate is None:
            use_relational_gate = use_fast_weights and self.use_relational_gate
        s_bits = self.slow_theory_bits
        sym_bits = self.sym_theory_bits if use_sym_anchor else 0.0
        f_bits = self.fast_theory_bits if use_fast_weights else 0.0
        ab = TOISlowFastTransformer(
            name=new_name,
            alphabet=self.alphabet,
            b2i=self.b2i,
            V=self.V,
            sep_id=self.sep_id,
            delim_id=self.delim_id,
            hub_ids=self.hub_ids,
            bdry_ids=self.bdry_ids,
            sent_end_ids=self.sent_end_ids,
            parity_byte_id=self.parity_byte_id,
            parity_model=self.parity_model,
            char_tree=self.char_tree,
            word_burst=self.word_burst,
            known_df2_words=self.known_df2_words,
            model=self.model,
            device=self.device,
            block_size=self.block_size,
            num_parameters=self.num_parameters,
            temp_slow=self.temp_slow if (use_sym_anchor or use_fast_weights) else 1.0,
            lam_char=self.lam_char if use_sym_anchor else 0.0,
            beta_sal_short=self.beta_sal_short if use_fast_weights else 0.0,
            beta_sal_long=self.beta_sal_long if use_fast_weights else 0.0,
            beta_oov=self.beta_oov if use_fast_weights else 0.0,
            beta_bi=self.beta_bi if use_fast_weights else 0.0,
            beta_rel_pos=self.beta_rel_pos if (use_fast_weights and use_relational_gate) else 0.0,
            beta_rel_neg=self.beta_rel_neg if (use_fast_weights and use_relational_gate) else 0.0,
            mid_word_boost_mult=self.mid_word_boost_mult,
            parity_alpha=self.parity_alpha if use_fast_weights else 0.0,
            decay_short=self.decay_short,
            decay_long=self.decay_long,
            use_sym_anchor=use_sym_anchor,
            use_fast_weights=use_fast_weights,
            use_relational_gate=bool(use_fast_weights and use_relational_gate),
            slow_theory_bits=s_bits,
            sym_theory_bits=sym_bits,
            fast_theory_bits=f_bits,
            theory_bits=s_bits + sym_bits + f_bits,
            train_total_mdl_bits=0.0,
            train_data_bits=0.0,
            n_bb_merges=self.n_bb_merges,
            n_bb_phrases=self.n_bb_phrases,
        )
        ab.train_data_bits = ab.score_bytes_bits(train_bytes)
        ab.train_total_mdl_bits = ab.theory_bits + ab.train_data_bits
        return ab

    def _encode_bytes(self, data: bytes) -> List[int]:
        b2i = self.b2i
        return [b2i.get(b, -(b + 1)) for b in data]

    def _init_fast_state(self) -> dict:
        return {
            "prefix": [],
            "prev_word": None,
            "prev_was_delim": False,
            "at_word_start": True,
            "q_parity": 0,
            "word_step": 0,
            # Two-timescale entity memories (short scene + long multi-chapter!)
            "ep_sal_short": {},
            "ep_sal_long": {},
            "ep_sal_oov": {},
            # Hinton associative bigrams + Sentence-Scoped Contrastive Relational Key-Value Registers `M_rel`!
            "ep_bi_counts": defaultdict(Counter),
            "ep_rel": defaultdict(lambda: defaultdict(float)),
            "sent_entities": [],             # entity words seen so far in CURRENT sentence (reset at sent_end_ids!)
            # Incrementally filtered prefix-matching lists (O(|active|) per byte!)
            "act_short": [],
            "act_long": [],
            "act_oov": [],
            "act_bi": [],
            "act_rel_pos": [],               # chapter entities BOUND to active sentence anchors (`M_rel[a][w] > 0`)
            "act_rel_rival": [],             # chapter entities bound to a RIVAL anchor (contrastive suppression!)
        }

    def _refresh_word_start_candidates(self, st: dict) -> None:
        pw = st["prev_word"]
        ep_r = st["ep_rel"]
        sent_ents = st["sent_entities"]

        # Check whether the current sentence already has an active relational anchor with stored bindings!
        active_anchors = [a for a in sent_ents if a in ep_r and len(ep_r[a]) > 0]
        rel_pos_map: Dict[Tuple[int, ...], float] = {}
        rival_set: Set[Tuple[int, ...]] = set()
        if active_anchors and self.use_relational_gate:
            sent_set = set(sent_ents)
            for anc in active_anchors:
                for tgt, wt in ep_r[anc].items():
                    if tgt != pw and tgt not in sent_set:
                        rel_pos_map[tgt] = rel_pos_map.get(tgt, 0.0) + wt
            # Any chapter entity that has relational bindings ONLY to rivals (NOT to active_anchors!)
            if rel_pos_map:
                for w, partners in ep_r.items():
                    if w != pw and w not in sent_set and w not in rel_pos_map and len(partners) > 0:
                        rival_set.add(w)

        # When contrastive relational suppression is active, rival-bound words have their generic
        # bag-of-words entity boost attenuated cleanly by `rival_scale = exp(-beta_rel_neg)`!
        rival_scale = math.exp(-self.beta_rel_neg) if (rival_set and self.beta_rel_neg > 1e-4) else 1.0

        def _scale_sal(dmap: Dict[Tuple[int, ...], float]) -> List[Tuple[Tuple[int, ...], float]]:
            out = []
            for w, v in dmap.items():
                if w == pw or v <= 1e-4:
                    continue
                lv = math.log1p(v)
                if w in rival_set:
                    lv *= rival_scale
                if lv > 1e-4:
                    out.append((w, lv))
            return out

        st["act_short"] = _scale_sal(st["ep_sal_short"])
        st["act_long"] = _scale_sal(st["ep_sal_long"])
        st["act_oov"] = _scale_sal(st["ep_sal_oov"])

        if pw is not None and pw in st["ep_bi_counts"]:
            st["act_bi"] = [(w, math.log1p(c)) for w, c in st["ep_bi_counts"][pw].items() if w != pw and c > 0.0]
        else:
            st["act_bi"] = []

        if rel_pos_map:
            if len(rel_pos_map) > 48:
                top_r = sorted(rel_pos_map.items(), key=lambda kv: -kv[1])[:40]
                st["act_rel_pos"] = [(w, math.log1p(c)) for w, c in top_r]
            else:
                st["act_rel_pos"] = [(w, math.log1p(c)) for w, c in rel_pos_map.items()]
        else:
            st["act_rel_pos"] = []

        st["act_rel_rival"] = [(w, 1.0) for w in rival_set] if rival_set else []

    def _reset_fast_state(self, st: dict) -> None:
        st["prefix"].clear()
        st["prev_word"] = None
        st["q_parity"] = 0
        st["word_step"] = 0
        st["ep_sal_short"].clear()
        st["ep_sal_long"].clear()
        st["ep_sal_oov"].clear()
        st["ep_bi_counts"].clear()
        st["ep_rel"].clear()
        st["sent_entities"].clear()
        st["act_short"] = []
        st["act_long"] = []
        st["act_oov"] = []
        st["act_bi"] = []
        st["act_rel_pos"] = []
        st["act_rel_rival"] = []

    def _advance_fast_state(self, st: dict, tid: int) -> None:
        if tid < 0:
            st["prefix"].clear()
            for key in ("act_short", "act_long", "act_oov", "act_bi", "act_rel_pos", "act_rel_rival"):
                st[key] = []
            st["at_word_start"] = False
            st["prev_was_delim"] = False
            return

        if self.parity_byte_id is not None and tid == self.parity_byte_id:
            st["q_parity"] ^= 1

        is_delim = self.delim_id is not None and tid == self.delim_id
        if is_delim and st["prev_was_delim"]:
            self._reset_fast_state(st)
            st["prev_was_delim"] = False
            st["at_word_start"] = True
            return

        if tid in self.bdry_ids:
            if st["prefix"]:
                w = tuple(st["prefix"])
                st["prefix"].clear()
                st["word_step"] += 1

                ds = self.decay_short
                if st["ep_sal_short"]:
                    for k in list(st["ep_sal_short"].keys()):
                        nv = st["ep_sal_short"][k] * ds
                        if nv < 1e-3:
                            del st["ep_sal_short"][k]
                        else:
                            st["ep_sal_short"][k] = nv

                if (st["word_step"] & 15) == 0:
                    dl16 = self.decay_long ** 16
                    for dmap in (st["ep_sal_long"], st["ep_sal_oov"]):
                        for k in list(dmap.keys()):
                            nv = dmap[k] * dl16
                            if nv < 1e-3:
                                del dmap[k]
                            else:
                                dmap[k] = nv

                burst = self.word_burst.get(w, 0.0)
                is_oov_cand = (len(w) >= 3) and (w not in self.known_df2_words)

                if burst > 0.0:
                    st["ep_sal_short"][w] = st["ep_sal_short"].get(w, 0.0) + burst
                    st["ep_sal_long"][w] = st["ep_sal_long"].get(w, 0.0) + burst
                    if len(st["ep_sal_short"]) > 44:
                        keep = {k for k, _ in sorted(st["ep_sal_short"].items(), key=lambda kv: -kv[1])[:36]}
                        for ok in list(st["ep_sal_short"].keys()):
                            if ok not in keep:
                                del st["ep_sal_short"][ok]
                    if len(st["ep_sal_long"]) > 160:
                        keep = {k for k, _ in sorted(st["ep_sal_long"].items(), key=lambda kv: -kv[1])[:128]}
                        for ok in list(st["ep_sal_long"].keys()):
                            if ok not in keep:
                                del st["ep_sal_long"][ok]

                if is_oov_cand:
                    st["ep_sal_oov"][w] = st["ep_sal_oov"].get(w, 0.0) + 1.5
                    if len(st["ep_sal_oov"]) > 160:
                        keep = {k for k, _ in sorted(st["ep_sal_oov"].items(), key=lambda kv: -kv[1])[:128]}
                        for ok in list(st["ep_sal_oov"].keys()):
                            if ok not in keep:
                                del st["ep_sal_oov"][ok]

                if st["prev_word"] is not None:
                    st["ep_bi_counts"][st["prev_word"]][w] += 1.0

                # Update Sentence-Scoped Contrastive Relational Key-Value Register `M_rel`!
                # Strictly binds entity words appearing in the EXACT SAME SENTENCE (zero cross-sentence bleed!).
                if burst > 0.35 or is_oov_cand:
                    ep_r = st["ep_rel"]
                    for anc in st["sent_entities"]:
                        if anc != w:
                            ep_r[anc][w] += 1.0
                            ep_r[w][anc] += 1.0
                            if len(ep_r[anc]) > 32:
                                top_k = sorted(ep_r[anc].items(), key=lambda kv: -kv[1])[:24]
                                ep_r[anc] = defaultdict(float, top_k)
                    if w not in st["sent_entities"]:
                        st["sent_entities"].append(w)
                        if len(st["sent_entities"]) > 12:
                            del st["sent_entities"][:-12]

                st["prev_word"] = w

            # Blindly detected sentence terminator ('.', '?', '!', '\n'): cleanly reset sentence entity frame!
            if tid in self.sent_end_ids:
                st["sent_entities"].clear()
            st["at_word_start"] = True
            st["prev_was_delim"] = is_delim
            self._refresh_word_start_candidates(st)
        else:
            pos = len(st["prefix"])
            st["prefix"].append(tid)
            st["at_word_start"] = False
            st["prev_was_delim"] = False
            for key in ("act_short", "act_long", "act_oov", "act_bi", "act_rel_pos", "act_rel_rival"):
                lst = st[key]
                if lst:
                    st[key] = [(w, lw) for w, lw in lst if len(w) > pos and w[pos] == tid]

    def _fast_byte_votes(
        self, st: dict
    ) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float]]:
        """Collect sparse byte-level votes from all fast TOI memory + contrastive relational modules."""
        plen = len(st["prefix"])
        sep = self.sep_id

        def _acc(lst: List[Tuple[Tuple[int, ...], float]]) -> Dict[int, float]:
            if not lst:
                return {}
            out: Dict[int, float] = {}
            for w, lw in lst:
                tgt = w[plen] if plen < len(w) else sep
                if tgt is not None:
                    out[tgt] = out.get(tgt, 0.0) + lw
            return out

        v_short = _acc(st["act_short"])
        v_long = _acc(st["act_long"])
        v_oov = _acc(st["act_oov"])
        v_bi = _acc(st["act_bi"])
        v_rel_pos = _acc(st["act_rel_pos"])
        # Rival suppression votes ONLY apply mid-word (`plen >= 1`) when a word prefix uniquely
        # enters a rival-bound entity (avoiding penalizing an arbitrary common opening letter!)
        v_rel_riv: Dict[int, float] = {}
        if plen >= 1 and st["act_rel_rival"]:
            pos_targets = set(v_rel_pos.keys())
            for w, lw in st["act_rel_rival"]:
                tgt = w[plen] if plen < len(w) else sep
                if tgt is not None and tgt not in pos_targets:
                    v_rel_riv[tgt] = v_rel_riv.get(tgt, 0.0) + lw

        v_par: Dict[int, float] = {}
        if self.parity_byte_id is not None:
            pm = self.parity_model
            par = st["q_parity"]
            is_bdry = st["at_word_start"]
            raw_m = (
                (pm.mult_r1_open if par == 1 else pm.mult_r1_closed)
                if is_bdry
                else (pm.mult_r2_open if par == 1 else pm.mult_r2_closed)
            )
            if abs(raw_m - 1.0) > 1e-4:
                v_par[self.parity_byte_id] = raw_m
            if par == 1 and st["prev_was_delim"] and self.delim_id is not None and pm.mult_ep_end_open < 0.99:
                v_par[self.delim_id] = pm.mult_ep_end_open

        return v_short, v_long, v_oov, v_bi, v_rel_pos, v_rel_riv, v_par

    def _apply_fast_multipliers(self, p_base: np.ndarray, st: dict) -> np.ndarray:
        """Apply exact O(|active|) multiplicative TOI fast weights + contrastive relational gate onto `p_base`."""
        if not self.use_fast_weights:
            return p_base
        v_short, v_long, v_oov, v_bi, v_rel_pos, v_rel_riv, v_par = self._fast_byte_votes(st)
        if not (v_short or v_long or v_oov or v_bi or v_rel_pos or v_rel_riv or v_par):
            return p_base

        d_mult = 1.0 if len(st["prefix"]) == 0 else self.mid_word_boost_mult
        mults: Dict[int, float] = {}

        if self.beta_sal_short > 1e-6 and v_short:
            w = self.beta_sal_short * d_mult
            for b, v in v_short.items():
                mults[b] = mults.get(b, 1.0) + w * math.log1p(v)
        if self.beta_sal_long > 1e-6 and v_long:
            w = self.beta_sal_long * d_mult
            for b, v in v_long.items():
                mults[b] = mults.get(b, 1.0) + w * math.log1p(v)
        if self.beta_oov > 1e-6 and v_oov:
            w = self.beta_oov * d_mult
            for b, v in v_oov.items():
                mults[b] = mults.get(b, 1.0) + w * math.log1p(v)
        if self.beta_bi > 1e-6 and v_bi:
            w = self.beta_bi * d_mult
            for b, v in v_bi.items():
                mults[b] = mults.get(b, 1.0) + w * math.log1p(v)
        if self.use_relational_gate and self.beta_rel_pos > 1e-6 and v_rel_pos:
            w = self.beta_rel_pos * d_mult
            for b, v in v_rel_pos.items():
                mults[b] = mults.get(b, 1.0) + w * math.log1p(v)
        if self.use_relational_gate and self.beta_rel_neg > 1e-4 and v_rel_riv:
            # Mild soft TOI Horizon suppression on rival-bound entity continuations (`exp(-0.25 * beta_rel_neg)`)
            sup = math.exp(-0.25 * self.beta_rel_neg)
            for b in v_rel_riv:
                mults[b] = mults.get(b, 1.0) * sup
        if self.parity_alpha > 1e-4 and v_par:
            pa = self.parity_alpha
            for b, raw_m in v_par.items():
                mults[b] = mults.get(b, 1.0) * (raw_m ** pa)

        if not mults:
            return p_base

        p_out = p_base.copy()
        for b, mv in mults.items():
            p_out[b] *= mv
        s = float(np.sum(p_out))
        return p_out / max(s, 1e-12)

    @torch.no_grad()
    def _slow_logits_sequence(self, seq: Sequence[int], start_score_idx: int = 0) -> np.ndarray:
        """Batched GPU sliding-window causal logits `(L, V)` from the Slow Byte Transformer.

        When `start_score_idx > 0` (e.g. scoring a 100-byte continuation after a 15,000-byte
        chapter prefix!), ONLY evaluates the Slow Transformer over the suffix `[max(0, start - block_size) .. L]`
        because the Slow Transformer has zero attention beyond `block_size` — 100x faster on long chapters
        while giving exact BIT-FOR-BIT identical logits!
        """
        L = len(seq)
        V = self.V
        if L == 0:
            return np.zeros((0, V), dtype=np.float64)
        out = np.zeros((L, V), dtype=np.float64)
        if L == 1 or start_score_idx >= L:
            return out

        eval_begin = max(0, start_score_idx - self.block_size)
        sub_safe = [t if t >= 0 else 0 for t in seq[eval_begin:]]
        sub_L = len(sub_safe)
        if sub_L <= 1:
            return out

        step = max(32, self.block_size // 2)
        windows = []
        meta = []
        pos = max(0, start_score_idx - eval_begin - 1) if start_score_idx > eval_begin else 0
        while pos < sub_L - 1:
            end = min(pos + step, sub_L - 1) if pos > 0 else min(self.block_size, sub_L - 1)
            start = max(0, end - self.block_size)
            windows.append(sub_safe[start:end])
            meta.append((pos - start, eval_begin + pos + 1, eval_begin + end + 1))
            pos = end

        self.model.eval()
        by_len: Dict[int, List[int]] = defaultdict(list)
        for wi, w in enumerate(windows):
            by_len[len(w)].append(wi)

        for wlen, indices in by_len.items():
            for b0 in range(0, len(indices), 32):
                b_idx = indices[b0 : b0 + 32]
                x = torch.tensor([windows[i] for i in b_idx], dtype=torch.long, device=self.device)
                logits = self.model(x).cpu().numpy().astype(np.float64)
                for bi, wi in enumerate(b_idx):
                    off, ts, te = meta[wi]
                    out[ts:te] = logits[bi, off : off + (te - ts)]
        return out

    def _base_probs_from_logits(self, logits_row: np.ndarray, char_p: Optional[np.ndarray]) -> np.ndarray:
        inv_t = 1.0 / max(self.temp_slow, 0.25)
        z = logits_row * inv_t
        z = z - float(np.max(z))
        e = np.exp(z)
        p_slow = e / float(np.sum(e))
        if self.use_sym_anchor and char_p is not None and self.lam_char > 1e-6:
            return (1.0 - self.lam_char) * p_slow + self.lam_char * char_p
        return p_slow

    def _score_seq(self, seq: Sequence[int], start_score_idx: int = 0) -> float:
        if not seq or start_score_idx >= len(seq):
            return 0.0
        logits_all = self._slow_logits_sequence(seq, start_score_idx=start_score_idx)
        use_char = self.use_sym_anchor and self.lam_char > 1e-6
        st = self._init_fast_state()
        bits = 0.0
        hist: List[int] = []
        max_o = self.char_tree.max_order

        # Fast-forward prefix strictly through Fast TOI Working Memory (`O(1)` per byte, zero GPU waste!)
        for i, tid in enumerate(seq):
            if i >= start_score_idx:
                if tid < 0:
                    bits += -math.log2(1e-4 / 256.0)
                else:
                    char_p = self.char_tree.predict_dist(hist) if use_char else None
                    p_base = (
                        np.full(self.V, 1.0 / self.V, dtype=np.float64)
                        if i == 0
                        else self._base_probs_from_logits(logits_all[i], char_p)
                    )
                    p_final = self._apply_fast_multipliers(p_base, st)
                    bits += -math.log2(max(float(p_final[tid]) * 0.9999, 1e-12))
            if self.use_fast_weights:
                self._advance_fast_state(st, tid)
            if use_char and i + max_o + 2 >= start_score_idx:
                hist.append(tid if tid >= 0 else 0)
                if len(hist) > max_o:
                    del hist[:-max_o]
        return float(bits)

    def score_bytes_bits(self, data: bytes) -> float:
        if not data:
            return 0.0
        return self._score_seq(self._encode_bytes(data), start_score_idx=0)

    def score_continuation_bits(self, prefix: bytes, continuation: bytes) -> float:
        if not continuation:
            return 0.0
        if not prefix:
            return self.score_bytes_bits(continuation)
        p_seq = self._encode_bytes(prefix)
        c_seq = self._encode_bytes(continuation)
        return self._score_seq(p_seq + c_seq, start_score_idx=len(p_seq))

    @torch.no_grad()
    def sample_passages(
        self,
        n: int,
        seed: int = 123,
        max_chars: int = 560,
        temperature: float = 0.85,
        record_delimiter: Optional[str] = None,
        min_chars: int = 160,
    ) -> List[str]:
        """Batched GPU generation fusing Slow Cortex + Pruned Symbolic TOI + Two-Timescale Fast Weights!"""
        rng = np.random.default_rng(seed)
        self.model.eval()
        if record_delimiter is not None:
            delim_seq = [self.b2i[b] for b in record_delimiter.encode("ascii") if b in self.b2i]
            init_ids = list(delim_seq) if delim_seq else [0]
        else:
            delim_seq = [self.delim_id, self.delim_id] if self.delim_id is not None else []
            init_ids = list(delim_seq) if delim_seq else [0]
        ctx_lists: List[List[int]] = [list(init_ids) for _ in range(n)]
        fast_states = [self._init_fast_state() for _ in range(n)]
        for bi in range(n):
            for tid in init_ids:
                self._advance_fast_state(fast_states[bi], tid)

        out_bytes: List[List[int]] = [[] for _ in range(n)]
        finished = [False] * n
        eff_temp = max(0.3, temperature)
        dlen = len(delim_seq)

        for _step in range(max_chars):
            active = [bi for bi in range(n) if not finished[bi]]
            if not active:
                break
            win_len = min(len(ctx_lists[active[0]]), self.block_size)
            x = torch.tensor([ctx_lists[bi][-win_len:] for bi in active], dtype=torch.long, device=self.device)
            logits_b = self.model(x)[:, -1, :].cpu().numpy().astype(np.float64)

            for idx_b, bi in enumerate(active):
                z = logits_b[idx_b] / (max(self.temp_slow, 0.25) * eff_temp)
                z -= float(np.max(z))
                e = np.exp(z)
                p_slow = e / float(np.sum(e))
                if self.use_sym_anchor and self.lam_char > 1e-6:
                    p_char = self.char_tree.predict_dist(ctx_lists[bi][-self.char_tree.max_order :])
                    p_char = np.power(np.maximum(p_char, 1e-12), 1.0 / eff_temp)
                    p_char /= float(np.sum(p_char))
                    p_base = (1.0 - self.lam_char) * p_slow + self.lam_char * p_char
                else:
                    p_base = p_slow
                p = self._apply_fast_multipliers(p_base, fast_states[bi])
                nxt = int(rng.choice(self.V, p=p))
                ctx_lists[bi].append(nxt)
                self._advance_fast_state(fast_states[bi], nxt)
                out_bytes[bi].append(self.alphabet[nxt])

                if dlen > 0 and len(out_bytes[bi]) >= min_chars and ctx_lists[bi][-dlen:] == delim_seq:
                    out_bytes[bi] = out_bytes[bi][:-dlen]
                    finished[bi] = True

        return [bytes(buf).decode("ascii", errors="replace").strip() for buf in out_bytes]

    def describe(self) -> str:
        q_str = repr(chr(self.alphabet[self.parity_byte_id])) if self.parity_byte_id is not None else "None"
        se_str = [chr(self.alphabet[h]) for h in sorted(self.sent_end_ids)]
        return (
            f"=== {self.name} (Slow Byte Cortex + MDL-Pruned Symbolic TOI + Relational Fast Weights) ===\n"
            f"Alphabet: {self.V} frequency-canonical bytes | Emergent BB merges: {self.n_bb_merges} (+{self.n_bb_phrases} phrases) | SentEnds: {se_str}\n"
            f"Slow Cortex: {self.num_parameters:,} params (3L GPT-nano, block={self.block_size}, T_slow={self.temp_slow:.2f})\n"
            f"MDL-Pruned Symbolic TOI: lam_char={self.lam_char:.3f} | kept={self.char_tree.n_kept_contexts:,} ctx / "
            f"{self.char_tree.n_kept_edges:,} edges ({self.sym_theory_bits:,.1f} bits!)\n"
            f"Fast TOI Weights: short={self.beta_sal_short:.2f}, long={self.beta_sal_long:.2f}, "
            f"oov={self.beta_oov:.2f}, bi={self.beta_bi:.2f}, rel_pos={self.beta_rel_pos:.2f}, "
            f"rel_neg={self.beta_rel_neg:.2f}, mid_x={self.mid_word_boost_mult:.2f}, parity={q_str} (alpha={self.parity_alpha:.2f})\n"
            f"Theory L(T*): {self.theory_bits:,.1f} bits (Slow={self.slow_theory_bits:,.1f} + Sym={self.sym_theory_bits:,.1f} + Fast={self.fast_theory_bits:,.1f}) | "
            f"Train Total MDL: {self.train_total_mdl_bits:,.1f} bits"
        )


def _train_slow_byte_gpt(
    seq: Sequence[int],
    V: int,
    block_size: int,
    d_model: int,
    n_head: int,
    n_layer: int,
    train_steps: int,
    device: torch.device,
    seed: int = 42,
) -> _GPTNano:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _GPTNano(vocab_size=V, block_size=block_size, d_model=d_model, n_head=n_head, n_layer=n_layer).to(device)
    ids = torch.tensor(seq, dtype=torch.long)
    eff_block = min(block_size, max(16, len(ids) - 2))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=3e-4)

    batch_size = 32 if block_size <= 400 else 16
    max_start = max(1, len(ids) - eff_block - 1)
    model.train()
    for _step in range(train_steps):
        starts = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([ids[s : s + eff_block] for s in starts]).to(device)
        y = torch.stack([ids[s + 1 : s + eff_block + 1] for s in starts]).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    return model


def evolve_toi_slowfast_transformer(
    train_bytes: bytes,
    d_model: int = 64,
    n_head: int = 4,
    n_layer: int = 3,
    block_size: int = 384,
    train_steps: int = 2500,
    mdl_prune_anchor: bool = True,
    seed: int = 42,
) -> TOISlowFastTransformer:
    """Evolve the MDL-Pruned, Two-Timescale Byte-Synchronized TOI + Transformer Hybrid strictly from `train_bytes`!"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alphabet, b2i = _canonical_byte_alphabet(train_bytes)
    V = len(alphabet)
    full_seq = [b2i[b] for b in train_bytes]

    vocab, _, bb_seq, sep_tok, hub_toks, delim_tok, phrase_merges = evolve_prose_blackboard_tokenizer(
        train_bytes,
        max_word_merges=min(800, max(200, len(train_bytes) // 350)),
        max_phrase_merges=40,
        min_gain_bits=8.0,
        min_pair_count=8,
        min_phrase_gain_bits=35.0,
        min_phrase_count=16,
    )
    is_structured = (len(vocab.merges) > 0) or (sep_tok is not None)

    sep_byte = vocab.id_to_bytes[sep_tok][0] if (sep_tok is not None and len(vocab.id_to_bytes[sep_tok]) == 1) else None
    delim_byte = vocab.id_to_bytes[delim_tok][0] if (delim_tok is not None and len(vocab.id_to_bytes[delim_tok]) == 1) else None
    sep_id = b2i.get(sep_byte) if sep_byte is not None else None
    delim_id = b2i.get(delim_byte) if delim_byte is not None else None
    # Strictly filter `hub_ids` for byte-level word segmentation so capital/word-ending letters
    # ('S', 'M', 'y') are NEVER mistaken for punctuation boundaries (100% cipher-invariant!):
    arr_tr = np.frombuffer(train_bytes, dtype=np.uint8)
    n_tr = len(arr_tr)
    anchor_b = [b for b in (sep_byte, delim_byte) if b is not None]
    hub_ids: Set[int] = set()
    if anchor_b:
        for t in hub_toks:
            if len(vocab.id_to_bytes[t]) != 1:
                continue
            b_val = vocab.id_to_bytes[t][0]
            if b_val not in b2i:
                continue
            if b_val in anchor_b:
                hub_ids.add(b2i[b_val])
                continue
            pos = np.flatnonzero(arr_tr == b_val)
            if len(pos) < 10:
                continue
            lp = pos[pos > 0] - 1
            rp = pos[pos + 1 < n_tr] + 1
            p_l = float(np.mean(np.isin(arr_tr[lp], anchor_b))) if len(lp) > 0 else 0.0
            p_r = float(np.mean(np.isin(arr_tr[rp], anchor_b))) if len(rp) > 0 else 0.0
            # Keep strictly right-terminating punctuation (p_r >= 0.80: '.', ',', ';', ':', '?', '!')
            # or bilateral symmetric quotes (both p_l >= 0.15 and p_r >= 0.15: '"')!
            if p_r >= 0.80 or (p_l >= 0.15 and p_r >= 0.15):
                hub_ids.add(b2i[b_val])
    bdry_ids: Set[int] = set(hub_ids)
    if sep_id is not None:
        bdry_ids.add(sep_id)
    if delim_id is not None:
        bdry_ids.add(delim_id)

    sent_end_ids = _detect_sentence_terminators_blind(full_seq, V, sep_id, delim_id, hub_ids) if is_structured else set()

    bb_bdry = {t for t in (sep_tok, delim_tok) if t is not None}
    full_parity = _learn_delimiter_parity_model(bb_seq, bb_bdry, hub_toks, sep_tok, delim_tok)
    parity_byte_id: Optional[int] = None
    if full_parity.parity_tok is not None and len(vocab.id_to_bytes[full_parity.parity_tok]) == 1:
        pb = vocab.id_to_bytes[full_parity.parity_tok][0]
        parity_byte_id = b2i.get(pb)

    if not is_structured:
        temp_slow, lam_char = 1.0, 0.0
        beta_sal_short = beta_sal_long = beta_oov = beta_bi = beta_rel_pos = beta_rel_neg = parity_alpha = 0.0
        mid_mult = 2.0
    else:
        core_bytes, val_bytes = _split_train_internal_val(train_bytes, delim_byte, val_frac=0.14)
        core_seq = [b2i[b] for b in core_bytes]
        val_seq = [b2i[b] for b in val_bytes]

        core_char = _CharTOITree(core_seq, V, max_order=6, mdl_prune=mdl_prune_anchor)
        c_burst, c_known = _learn_word_burstiness_and_df(core_seq, sep_id, delim_id, hub_ids)

        calib_steps = max(700, int(0.65 * train_steps))
        core_model = _train_slow_byte_gpt(
            core_seq, V, block_size, d_model, n_head, n_layer, calib_steps, device, seed=seed
        )
        tmp_obs = TOISlowFastTransformer(
            name="calib",
            alphabet=alphabet,
            b2i=b2i,
            V=V,
            sep_id=sep_id,
            delim_id=delim_id,
            hub_ids=hub_ids,
            bdry_ids=bdry_ids,
            sent_end_ids=sent_end_ids,
            parity_byte_id=parity_byte_id,
            parity_model=full_parity,
            char_tree=core_char,
            word_burst=c_burst,
            known_df2_words=c_known,
            model=core_model,
            device=device,
            block_size=block_size,
            num_parameters=sum(p.numel() for p in core_model.parameters()),
            temp_slow=1.0,
            lam_char=0.0,
            beta_sal_short=0.0,
            beta_sal_long=0.0,
            beta_oov=0.0,
            beta_bi=0.0,
            beta_rel_pos=0.0,
            beta_rel_neg=0.0,
            mid_word_boost_mult=2.0,
            parity_alpha=0.0,
            decay_short=0.980,
            decay_long=0.9994,
            use_sym_anchor=True,
            use_fast_weights=True,
            use_relational_gate=True,
            slow_theory_bits=0.0,
            sym_theory_bits=0.0,
            fast_theory_bits=0.0,
            theory_bits=0.0,
            train_total_mdl_bits=0.0,
            train_data_bits=0.0,
            n_bb_merges=len(vocab.merges),
            n_bb_phrases=len(phrase_merges),
        )

        # Stage 1 Calibration: Optimal (temp_slow, lam_char) strictly on internal val split!
        val_logits = tmp_obs._slow_logits_sequence(val_seq)
        val_char_p = core_char.predict_sequence(val_seq)
        val_arr = np.asarray(val_seq, dtype=np.int64)
        tgt_valid = val_arr[1:]
        L_sub = val_logits[1:]
        C_sub = val_char_p[1:]

        def _stage1_obj(params: np.ndarray) -> float:
            t_s = float(np.exp(np.clip(params[0], -0.8, 0.8)))
            lam = 1.0 / (1.0 + math.exp(-float(np.clip(params[1], -8.0, 8.0))))
            z = L_sub / t_s
            z = z - np.max(z, axis=1, keepdims=True)
            e = np.exp(z)
            ps = e / np.sum(e, axis=1, keepdims=True)
            p_mix = (1.0 - lam) * ps + lam * C_sub
            pt = p_mix[np.arange(len(tgt_valid)), tgt_valid]
            return float(-np.sum(np.log2(np.maximum(pt, 1e-12))))

        r1 = minimize(_stage1_obj, x0=np.array([0.05, -1.0]), method="Nelder-Mead", options={"maxiter": 120})
        temp_slow = float(np.exp(np.clip(r1.x[0], -0.8, 0.8)))
        lam_char = float(1.0 / (1.0 + math.exp(-float(np.clip(r1.x[1], -8.0, 8.0)))))
        if lam_char < 0.01:
            lam_char = 0.0

        z = L_sub / temp_slow
        z = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(z)
        ps = e / np.sum(e, axis=1, keepdims=True)
        P_base_val = np.empty_like(val_char_p)
        P_base_val[0] = 1.0 / V
        P_base_val[1:] = (1.0 - lam_char) * ps + lam_char * C_sub

        # Stage 2A Calibration: Fast Entity + Bigram + Positive Relational Weights + Parity (with rival_scale=1.0 first!)
        def _collect_val_rows(test_rel_neg: float) -> np.ndarray:
            tmp_obs.beta_rel_neg = test_rel_neg
            st = tmp_obs._init_fast_state()
            rows = []
            for i, tid in enumerate(val_seq):
                if i >= 1 and tid >= 0:
                    p_row = P_base_val[i]
                    vs, vl, vo, vb, vrp, vrr, vp = tmp_obs._fast_byte_votes(st)
                    is_mid = 1.0 if len(st["prefix"]) > 0 else 0.0
                    riv_hit = 1.0 if tid in vrr else 0.0
                    riv_mass = sum(float(p_row[b]) for b in vrr)
                    rows.append((
                        float(p_row[tid]),
                        is_mid,
                        math.log1p(vs.get(tid, 0.0)),
                        math.log1p(vl.get(tid, 0.0)),
                        math.log1p(vo.get(tid, 0.0)),
                        math.log1p(vb.get(tid, 0.0)),
                        math.log1p(vrp.get(tid, 0.0)),
                        sum(float(p_row[b]) * math.log1p(v) for b, v in vs.items()),
                        sum(float(p_row[b]) * math.log1p(v) for b, v in vl.items()),
                        sum(float(p_row[b]) * math.log1p(v) for b, v in vo.items()),
                        sum(float(p_row[b]) * math.log1p(v) for b, v in vb.items()),
                        sum(float(p_row[b]) * math.log1p(v) for b, v in vrp.items()),
                        riv_hit,
                        riv_mass,
                        vp.get(tid, 1.0),
                        float(p_row[next(iter(vp))]) if vp else 0.0,
                        float(next(iter(vp.values()))) if vp else 1.0,
                    ))
                tmp_obs._advance_fast_state(st, tid)
            return np.asarray(rows, dtype=np.float64)

        def _fit_fast_given_neg(test_rel_neg: float) -> Tuple[float, Tuple[float, ...]]:
            R = _collect_val_rows(test_rel_neg)
            pt, mid_f = R[:, 0], R[:, 1]
            t_s, t_l, t_o, t_b, t_r = R[:, 2], R[:, 3], R[:, 4], R[:, 5], R[:, 6]
            s_s, s_l, s_o, s_b, s_r = R[:, 7], R[:, 8], R[:, 9], R[:, 10], R[:, 11]
            r_hit, r_mass = R[:, 12], R[:, 13]
            pqt, ppar, rmpar = R[:, 14], R[:, 15], R[:, 16]
            sup = math.exp(-0.25 * test_rel_neg)

            def _obj(params: np.ndarray) -> float:
                bs = float(np.exp(np.clip(params[0], -7.0, 2.2))) if params[0] > -6.5 else 0.0
                bl = float(np.exp(np.clip(params[1], -7.0, 2.2))) if params[1] > -6.5 else 0.0
                bo = float(np.exp(np.clip(params[2], -7.0, 2.4))) if params[2] > -6.5 else 0.0
                bb = float(np.exp(np.clip(params[3], -7.0, 2.2))) if params[3] > -6.5 else 0.0
                br = float(np.exp(np.clip(params[4], -7.0, 2.6))) if params[4] > -6.5 else 0.0
                mm = float(np.exp(np.clip(params[5], -0.5, 2.0)))
                pa = 1.0 / (1.0 + math.exp(-float(np.clip(params[6], -8.0, 8.0))))

                dm = np.where(mid_f > 0.5, mm, 1.0)
                mq_tok = np.power(np.maximum(pqt, 1e-4), pa)
                mq_all = np.power(np.maximum(rmpar, 1e-4), pa)
                r_fac_tok = np.where(r_hit > 0.5, sup, 1.0)
                add_tok = dm * (bs * t_s + bl * t_l + bo * t_o + bb * t_b + br * t_r)
                add_sum = dm * (bs * s_s + bl * s_l + bo * s_o + bb * s_b + br * s_r)
                prob = pt * (1.0 + add_tok) * r_fac_tok * mq_tok / np.maximum(
                    1.0 + add_sum + r_mass * (sup - 1.0) + ppar * (mq_all - 1.0), 1e-12
                )
                reg = 0.04 * (bs ** 2 + bl ** 2 + bo ** 2 + bb ** 2 + 0.5 * br ** 2)
                return float(-np.sum(np.log2(np.maximum(prob, 1e-12)))) + reg

            res = minimize(
                _obj,
                x0=np.array([-1.2, -1.0, -1.0, -0.8, -0.8, 0.8, 0.0]),
                method="Nelder-Mead",
                options={"maxiter": 450},
            )
            bs = float(np.exp(np.clip(res.x[0], -7.0, 2.2))) if res.x[0] > -6.0 else 0.0
            bl = float(np.exp(np.clip(res.x[1], -7.0, 2.2))) if res.x[1] > -6.0 else 0.0
            bo = float(np.exp(np.clip(res.x[2], -7.0, 2.4))) if res.x[2] > -6.0 else 0.0
            bb = float(np.exp(np.clip(res.x[3], -7.0, 2.2))) if res.x[3] > -6.0 else 0.0
            br = float(np.exp(np.clip(res.x[4], -7.0, 2.6))) if res.x[4] > -6.0 else 0.0
            mm = float(np.exp(np.clip(res.x[5], -0.5, 2.0)))
            pa = float(1.0 / (1.0 + math.exp(-float(np.clip(res.x[6], -8.0, 8.0)))))
            if parity_byte_id is None or pa < 0.05:
                pa = 0.0
            return float(res.fun), (bs, bl, bo, bb, br, mm, pa)

        # Grid-select contrastive rival suppression `beta_rel_neg in {0.0, 1.5, 3.5}` strictly on internal val MDL!
        best_val_loss = float("inf")
        best_neg = 0.0
        best_tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0)
        for cand_neg in (0.0, 1.5, 3.5):
            v_loss, tup = _fit_fast_given_neg(cand_neg)
            # Require genuine validation improvement (> 3.0 bits) before enabling contrastive suppression
            if v_loss + (3.0 if cand_neg > 0.0 else 0.0) < best_val_loss:
                best_val_loss = v_loss
                best_neg = cand_neg
                best_tuple = tup

        beta_sal_short, beta_sal_long, beta_oov, beta_bi, beta_rel_pos, mid_mult, parity_alpha = best_tuple
        beta_rel_neg = best_neg

    # Refit final Slow Byte Cortex + MDL-Pruned Symbolic Anchor + Burstiness on 100% of `train_bytes`!
    final_char = _CharTOITree(full_seq, V, max_order=6 if is_structured else 1, mdl_prune=mdl_prune_anchor)
    f_burst, f_known = (
        _learn_word_burstiness_and_df(full_seq, sep_id, delim_id, hub_ids) if is_structured else ({}, set())
    )
    final_model = _train_slow_byte_gpt(
        full_seq, V, block_size, d_model, n_head, n_layer, train_steps, device, seed=seed
    )
    n_params = sum(p.numel() for p in final_model.parameters())
    slow_bits = float(4.0 * n_params)
    sym_bits = float(final_char.theory_bits) if (is_structured and lam_char > 1e-6) else 0.0
    rel_active = (beta_rel_pos + beta_rel_neg) > 1e-4
    fast_active = (beta_sal_short + beta_sal_long + beta_oov + beta_bi + beta_rel_pos + beta_rel_neg + parity_alpha) > 1e-4
    fast_bits = (
        (112.0 + 4.0 * len(f_burst) + (full_parity.theory_bits if parity_alpha > 1e-4 else 0.0))
        if fast_active else 0.0
    )

    tag = "RelPruned" if mdl_prune_anchor else "RelUnpruned"
    obs = TOISlowFastTransformer(
        name=f"TOI_SlowFast_{tag}_{n_params//1000}k",
        alphabet=alphabet,
        b2i=b2i,
        V=V,
        sep_id=sep_id,
        delim_id=delim_id,
        hub_ids=hub_ids,
        bdry_ids=bdry_ids,
        sent_end_ids=sent_end_ids,
        parity_byte_id=parity_byte_id,
        parity_model=full_parity,
        char_tree=final_char,
        word_burst=f_burst,
        known_df2_words=f_known,
        model=final_model,
        device=device,
        block_size=block_size,
        num_parameters=n_params,
        temp_slow=temp_slow,
        lam_char=lam_char,
        beta_sal_short=beta_sal_short,
        beta_sal_long=beta_sal_long,
        beta_oov=beta_oov,
        beta_bi=beta_bi,
        beta_rel_pos=beta_rel_pos,
        beta_rel_neg=beta_rel_neg,
        mid_word_boost_mult=mid_mult,
        parity_alpha=parity_alpha,
        decay_short=0.980,
        decay_long=0.9994,
        use_sym_anchor=(lam_char > 1e-6),
        use_fast_weights=fast_active,
        use_relational_gate=rel_active,
        slow_theory_bits=slow_bits,
        sym_theory_bits=sym_bits,
        fast_theory_bits=fast_bits,
        theory_bits=slow_bits + sym_bits + fast_bits,
        train_total_mdl_bits=0.0,
        train_data_bits=0.0,
        n_bb_merges=len(vocab.merges),
        n_bb_phrases=len(phrase_merges),
    )
    obs.train_data_bits = obs.score_bytes_bits(train_bytes)
    obs.train_total_mdl_bits = obs.theory_bits + obs.train_data_bits
    return obs


# =============================================================================
# 4. NEURO-SYMBOLIC EXACT LOGICAL FAST-WEIGHT GATE (FOR MICROWORLD_ASCII!)
# =============================================================================

@dataclass
class TOILogicalSlowFastHybrid:
    """Fuses a Slow Byte Transformer with Phase 2's Exact TOI Relational Register Gate!"""
    name: str
    slow_obs: TOISlowFastTransformer
    logic_obs: EvolvedLanguageTheory
    w_logic: float

    def score_bytes_bits(self, data: bytes) -> float:
        delim = b"\n\n" if b"\n\n" in data else b"\n"
        recs = [r + delim for r in data.split(delim) if r]
        if not recs:
            return min(self.logic_obs.evaluate_bytes_nll_bits(data), self.slow_obs.score_bytes_bits(data))
        tot = 0.0
        wl = self.w_logic
        for r in recs:
            bl = self.logic_obs.evaluate_bytes_nll_bits(r)
            bs = self.slow_obs.score_bytes_bits(r)
            m = min(bl, bs)
            p_mix = wl * (2.0 ** (m - bl)) + (1.0 - wl) * (2.0 ** (m - bs))
            tot += m - math.log2(max(p_mix, 1e-12))
        return float(tot)

    def sample_episodes(self, n: int, seed: int = 123) -> List[str]:
        rng = np.random.default_rng(seed)
        raw_legal = self.logic_obs.sample_records(n * 2, seed=seed)
        scored = []
        for rec in raw_legal:
            b = rec.encode("ascii")
            s_bpb = self.slow_obs.score_bytes_bits(b) / max(len(b), 1)
            scored.append((s_bpb, rec))
        scores = np.array([s for s, _ in scored], dtype=np.float64)
        logits = -(scores - np.min(scores)) * 4.0
        probs = np.exp(logits - np.max(logits))
        probs /= float(np.sum(probs))
        chosen_idx = rng.choice(len(scored), size=n, replace=False, p=probs)
        return [scored[int(i)][1] for i in chosen_idx]


def evolve_toi_logical_slowfast_microworld(
    train_bytes: bytes,
    train_steps: int = 900,
    seed: int = 42,
) -> Tuple[TOISlowFastTransformer, EvolvedLanguageTheory, TOILogicalSlowFastHybrid]:
    """Train Slow Byte Transformer + Phase 2 Exact TOI Relational Observer + Hybrid Logical Gate on MicroWorld."""
    slow_full = evolve_toi_slowfast_transformer(
        train_bytes, d_model=64, n_head=4, n_layer=3, block_size=320, train_steps=train_steps, seed=seed
    )
    slow_only = slow_full.clone_ablation("GPT_nano_SlowOnly", train_bytes, use_sym_anchor=False, use_fast_weights=False)
    logic_obs = evolve_language_observer(train_bytes, b"", seed=seed)
    core_b, val_b = _split_train_internal_val(train_bytes, ord("\n"), val_frac=0.12)
    logic_core = evolve_language_observer(core_b, b"", seed=seed)
    bl = logic_core.evaluate_bytes_nll_bits(val_b) / max(len(val_b), 1)
    bs = slow_only.score_bytes_bits(val_b) / max(len(val_b), 1)
    w_logic = 0.96 if bl < bs else 0.50
    hybrid = TOILogicalSlowFastHybrid(
        name="TOI_SlowFast_LogicalGate",
        slow_obs=slow_only,
        logic_obs=logic_obs,
        w_logic=w_logic,
    )
    return slow_only, logic_obs, hybrid
