"""Raw-Bit Exact-Volume Observer + Contrastive Relational Fast Memory (`M_rel`).

Directly bridges Claude Opus 5.6's exact information-volume chunk/word discovery
(`infovol.py`, `chunk_ladder.py`, Rodriguez 2005) with Phase 7's Contrastive Relational
Key-Value Fast Memory (`M_rel`) — answering `INFOVOL_CHUNKING.md` Next #2:
    "Give text agents the MicroWorld kind of memory: who holds what, now that words
     are found and not given."

Zero ASCII/byte/whitespace hardcoding and zero neural weights:
  1. Given ONLY a raw 0/1 bitstream `bits` (e.g., 8-bit ASCII, random bijective cipher,
     or adversarial 7-bit repacked + 3-bit phase-shifted bitstream), `infovol.choose_clock`
     blindly discovers `(n*, phase*)` by exact information-volume marginal likelihood.
  2. `chunk_ladder.discover_end_marks` blindly discovers word boundaries (`sep_sym`) and
     secondary delimiters (`marks[1:]`) by exact volume-uniform MDL (`words_bill`).
  3. Blind Hellinger post-mark word-start divergence identifies sentence terminators
     (`sent_end_syms`) and consecutive-pair episode resets (`ep_delim_sym`) on anonymous
     chunk IDs.
  4. A strictly causal, exact Kraft-normalized (`sum P = 1.0`) Krichevsky-Trofimov /
     volume-uniform context-tree + word-prefix base predictor is modulated online by:
       - Unstructured within-episode burstiness + OOV entity bag (`FastBag`), AND
       - Sentence-scoped Contrastive Relational Key-Value Registers (`M_rel`) tracking
         bound anchor-partner word pairs and attenuating rival-bound entities.
  5. Scalar weights `(beta_bag, beta_oov, beta_bi, beta_rel_pos, beta_rel_neg)` are
     calibrated strictly on an internal validation tail of training data (zero test peeking).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .chunk_ladder import discover_ladder
from .infovol import choose_clock, chunk_values


def bytes_to_bits_8(data: bytes) -> np.ndarray:
    """Unpack bytes into a flat MSB-first 0/1 uint8 bit array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.unpackbits(arr, bitorder="big")


def bytes_to_shifted_7bit(data: bytes, shift_bits: int = 3, seed: int = 12345) -> Tuple[np.ndarray, np.ndarray]:
    """Repack 7-bit ASCII bytes into a 7-bit stream preceded by `shift_bits` random prefix bits.

    Destroys every single 8-bit byte boundary so any hardcoded byte/ASCII assumption fails;
    an exact-volume observer must blindly recover `(n = 7, phase = shift_bits)`.
    Returns `(full_bits, prefix_garbage_bits)`.
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    if np.any(arr >= 128):
        raise ValueError("7-bit repacking requires ASCII bytes < 128")
    rng = np.random.default_rng(seed)
    prefix = rng.integers(0, 2, size=int(shift_bits), dtype=np.uint8)
    bits7 = ((arr[:, None] >> np.arange(6, -1, -1, dtype=np.uint8)) & 1).astype(np.uint8).ravel()
    return np.concatenate([prefix, bits7]), prefix


def _hellinger_sq_dist(p: np.ndarray, q: np.ndarray) -> float:
    diff = np.sqrt(np.maximum(p, 0.0)) - np.sqrt(np.maximum(q, 0.0))
    return float(0.5 * np.dot(diff, diff))


def _blind_detect_episode_and_sentence_marks(
    v: np.ndarray,
    sep_sym: int,
    marks: Sequence[int],
    alphabet_syms: Sequence[int],
) -> Tuple[Optional[int], Set[int], Set[int]]:
    """Blindly identify episode delimiter (`\\n`), sentence terminators, and boundary hubs on chunk IDs.

    Zero ASCII constants: uses only frequency, double-occurrence spacing, adjacency to `sep_sym`,
    and Hellinger divergence of the next word's first chunk after each candidate mark.
    """
    N = len(v)
    if N < 200:
        return None, set(), {sep_sym}

    sym_to_idx = {int(s): i for i, s in enumerate(alphabet_syms)}
    V = len(alphabet_syms)

    # Candidate boundary hubs: volume-discovered end marks plus any symbol occurring mostly adjacent to sep_sym
    bdry_syms: Set[int] = {int(sep_sym)}
    mark_set = {int(m) for m in marks}
    counts = Counter(int(x) for x in v)

    # 1. Identify episode delimiter FIRST (blindly isolates '\n' via non-adjacency to sep_sym + doubled gaps >= 60)
    right_sep = Counter()
    left_sep = Counter()
    for i in range(N):
        c = int(v[i])
        if i + 1 < N and int(v[i + 1]) == sep_sym:
            right_sep[c] += 1
        if i > 0 and int(v[i - 1]) == sep_sym:
            left_sep[c] += 1

    ep_delim: Optional[int] = None
    best_ep_score = -1.0
    for c in set(counts.keys()):
        if c == sep_sym:
            continue
        cnt = counts[c]
        if cnt < 5:
            continue
        p_touch_sep = (right_sep[c] + left_sep[c]) / max(cnt, 1)
        if p_touch_sep >= 0.08:
            continue
        pos = np.flatnonzero(v == c)
        if len(pos) < 5:
            continue
        gaps = np.diff(pos)
        dbl_pos = pos[:-1][gaps == 1]
        if len(dbl_pos) >= 3:
            mg = float(np.mean(np.diff(dbl_pos))) if len(dbl_pos) >= 2 else 0.0
            if mg >= 60.0:
                score = len(dbl_pos) * math.log1p(mg)
                if score > best_ep_score:
                    best_ep_score = score
                    ep_delim = c

    # 2. Identify true punctuation boundary symbols touching sep_sym or ep_delim >= 85% of the time!
    #    (Cleanly captures '.', ',', '?', '!', '"' while NEVER chopping letters like 's', 'd', 'y', 'A'!)
    right_ep = Counter()
    if ep_delim is not None:
        bdry_syms.add(ep_delim)
        for i in range(N - 1):
            if int(v[i + 1]) == ep_delim:
                right_ep[int(v[i])] += 1

    punct_syms: Set[int] = set()
    for c, cnt in counts.items():
        if c == sep_sym or c == ep_delim or cnt < 10:
            continue
        p_r_tot = (right_sep[c] + right_ep[c]) / cnt
        p_l_sep = left_sep[c] / cnt
        # Right-terminating punctuation ('.', ',', ';', ':') OR bilateral quote ('"')
        if p_r_tot >= 0.85 or (p_l_sep >= 0.35 and p_r_tot >= 0.35 and (p_l_sep + p_r_tot) >= 0.85):
            bdry_syms.add(c)
            punct_syms.add(c)

    # Also catch question/exclamation marks immediately preceding a quote/ep_delim (e.g., `?"` or `?\n`)
    for c in mark_set:
        if c in bdry_syms or counts[c] < 10:
            continue
        idxs = np.flatnonzero(v[:-1] == c)
        nxt = v[idxs + 1]
        p_r_bdry = float(np.mean(np.isin(nxt, list(bdry_syms)))) if len(nxt) else 0.0
        if p_r_bdry >= 0.85:
            bdry_syms.add(c)
            punct_syms.add(c)

    # 3. Sentence terminators: ep_delim plus right-terminating punctuation that directly precedes ep_delim
    #    (e.g., '.\n', '?\n') or strongly shifts post-mark word-start distribution without being a comma!
    sent_ends: Set[int] = set()
    if ep_delim is not None:
        sent_ends.add(ep_delim)

    glob_start = np.zeros(V, dtype=np.float64)
    post_mark_start: Dict[int, np.ndarray] = {c: np.zeros(V, dtype=np.float64) for c in punct_syms}
    for i in range(N - 2):
        c = int(v[i])
        if c == sep_sym:
            nxt = int(v[i + 1])
            if nxt not in bdry_syms and nxt in sym_to_idx:
                glob_start[sym_to_idx[nxt]] += 1.0
        elif c in post_mark_start:
            j = i + 1
            while j < N and int(v[j]) in bdry_syms:
                j += 1
            if j < N:
                nxt = int(v[j])
                if nxt not in bdry_syms and nxt in sym_to_idx:
                    post_mark_start[c][sym_to_idx[nxt]] += 1.0

    if glob_start.sum() > 20:
        p_glob = glob_start / glob_start.sum()
        for c, arr in post_mark_start.items():
            tot = float(arr.sum())
            if tot < 10:
                continue
            h2 = _hellinger_sq_dist(arr / tot, p_glob)
            ep_ratio = right_ep[c] / max(counts[c], 1)
            # Distinguish true sentence terminators ('.', '?', '!') from mid-sentence commas (ep_ratio ~ 0)
            if ep_ratio >= 0.08 or (h2 >= 0.28 and (ep_delim is None or ep_ratio >= 0.01)):
                sent_ends.add(c)

    return ep_delim, sent_ends, bdry_syms


class _ExactKTChunkModel:
    """Fast, strictly causal, exact Kraft-normalized KT context-tree + word-prefix model over chunks.

    Every call to `probs(ctx)` returns a probability vector over the `V_obs` observed chunks PLUS
    one exact escape mass (`p_esc`) split uniformly across the `2^n - V_obs` unseen chunks,
    guaranteeing exact `sum_{c=0}^{2^n - 1} P(c) = 1.000000`!
    """

    def __init__(self, n_bits: int, max_order: int = 5) -> None:
        self.n_bits = int(n_bits)
        self.alphabet_full = 1 << self.n_bits
        self.max_order = int(max_order)
        self.obs_syms: List[int] = []
        self.sym_to_id: Dict[int, int] = {}
        self.V_obs = 0
        # Order-k tables: context tuple -> (counts dict {tid: count}, total count)
        self.tables: List[Dict[Tuple[int, ...], Dict[int, int]]] = [defaultdict(dict) for _ in range(self.max_order + 1)]
        self.totals: List[Dict[Tuple[int, ...], int]] = [defaultdict(int) for _ in range(self.max_order + 1)]
        self.unigram = np.zeros(1, dtype=np.float64)
        self.unigram_tot = 0.0
        self.weights = np.ones(self.max_order + 1, dtype=np.float64)

    def fit(self, v_train: np.ndarray) -> None:
        uniq = sorted(set(int(x) for x in v_train))
        self.obs_syms = uniq
        self.sym_to_id = {s: i for i, s in enumerate(uniq)}
        self.V_obs = len(uniq)
        self.unigram = np.zeros(self.V_obs, dtype=np.float64)
        self.tables = [defaultdict(dict) for _ in range(self.max_order + 1)]
        self.totals = [defaultdict(int) for _ in range(self.max_order + 1)]

        seq = [self.sym_to_id[int(x)] for x in v_train]
        for i, tid in enumerate(seq):
            self.unigram[tid] += 1.0
            for k in range(1, self.max_order + 1):
                if i >= k:
                    ctx = tuple(seq[i - k : i])
                    d = self.tables[k][ctx]
                    d[tid] = d.get(tid, 0) + 1
                    self.totals[k][ctx] += 1
        self.unigram_tot = float(len(seq))

        # Exact volume-uniform / Jeffreys base prior over observed + escape slot
        n_unseen = max(0, self.alphabet_full - self.V_obs)
        # Keep escape probability strictly positive if alphabet has unseen chunks
        self.esc_alpha = 0.5 * n_unseen if n_unseen > 0 else 0.0
        self.n_unseen = n_unseen

    def next_probs(self, history_tids: Sequence[int]) -> Tuple[np.ndarray, float]:
        """Return `(p_obs[0..V_obs-1], p_esc_total)` summing strictly to 1.0."""
        # Exact Krichevsky-Trofimov unigram baseline (alpha = 0.5 per symbol in 2^n!)
        denom0 = self.unigram_tot + 0.5 * self.alphabet_full
        p = (self.unigram + 0.5) / denom0
        p_esc = self.esc_alpha / denom0

        # Recursive PPM-style / KT interpolation up through `max_order`
        h_len = len(history_tids)
        for k in range(1, self.max_order + 1):
            if h_len < k:
                break
            ctx = tuple(history_tids[-k:])
            tot = self.totals[k].get(ctx, 0)
            if tot <= 0:
                continue
            d = self.tables[k][ctx]
            u = len(d)
            # Exact Witten-Bell / KT discount mass `gamma = tot / (tot + 0.5 * u + 0.5)`
            alpha_k = 0.5 * u + 0.5
            lam = tot / (tot + alpha_k)
            p = (1.0 - lam) * p
            p_esc = (1.0 - lam) * p_esc
            inv_denom = lam / tot
            for tid, cnt in d.items():
                p[tid] += cnt * inv_denom

        s = float(p.sum()) + p_esc
        if abs(s - 1.0) > 1e-12:
            p /= s
            p_esc /= s
        return p, p_esc


@dataclass
class ExactVolRelationalObserver:
    """Pure raw-bit exact-volume observer with online contrastive relational fast memory (`M_rel`)."""

    n_bits: int
    phase: int
    sep_sym: int
    ep_delim_sym: Optional[int]
    sent_end_syms: Set[int]
    bdry_syms: Set[int]
    discovered_marks: Tuple[int, ...]
    base_model: _ExactKTChunkModel
    word_burst: Dict[Tuple[int, ...], float]
    known_df2_words: Set[Tuple[int, ...]]
    beta_bag: float = 0.0
    beta_oov: float = 0.0
    beta_bi: float = 0.0
    beta_rel_pos: float = 0.0
    beta_rel_neg: float = 0.0
    use_fast_bag: bool = True
    use_rel_gate: bool = True
    decay_short: float = 0.96
    decay_long: float = 0.996

    def clone_ablation(self, use_fast_bag: bool, use_rel_gate: bool) -> "ExactVolRelationalObserver":
        return ExactVolRelationalObserver(
            n_bits=self.n_bits,
            phase=self.phase,
            sep_sym=self.sep_sym,
            ep_delim_sym=self.ep_delim_sym,
            sent_end_syms=set(self.sent_end_syms),
            bdry_syms=set(self.bdry_syms),
            discovered_marks=self.discovered_marks,
            base_model=self.base_model,
            word_burst=self.word_burst,
            known_df2_words=self.known_df2_words,
            beta_bag=self.beta_bag if use_fast_bag else 0.0,
            beta_oov=self.beta_oov if use_fast_bag else 0.0,
            beta_bi=self.beta_bi if use_fast_bag else 0.0,
            beta_rel_pos=self.beta_rel_pos if (use_fast_bag and use_rel_gate) else 0.0,
            beta_rel_neg=self.beta_rel_neg if (use_fast_bag and use_rel_gate) else 0.0,
            use_fast_bag=use_fast_bag,
            use_rel_gate=use_rel_gate,
            decay_short=self.decay_short,
            decay_long=self.decay_long,
        )

    def _init_state(self) -> dict:
        return {
            "prefix": [],
            "prev_word": None,
            "prev_was_delim": False,
            "word_step": 0,
            "ep_sal": {},
            "ep_oov": {},
            "ep_bi": defaultdict(Counter),
            "ep_rel": defaultdict(lambda: defaultdict(float)),
            "sent_entities": [],
            "act_bag": [],
            "act_oov": [],
            "act_bi": [],
            "act_rel_pos": [],
            "act_rel_rival": [],
        }

    def _reset_state(self, st: dict) -> None:
        st["prefix"].clear()
        st["prev_word"] = None
        st["word_step"] = 0
        st["ep_sal"].clear()
        st["ep_oov"].clear()
        st["ep_bi"].clear()
        st["ep_rel"].clear()
        st["sent_entities"].clear()
        st["act_bag"] = []
        st["act_oov"] = []
        st["act_bi"] = []
        st["act_rel_pos"] = []
        st["act_rel_rival"] = []

    def _refresh_candidates(self, st: dict) -> None:
        pw = st["prev_word"]
        ep_r = st["ep_rel"]
        sent_ents = st["sent_entities"]

        active_anchors = [a for a in sent_ents if a in ep_r and len(ep_r[a]) > 0]
        rel_pos_map: Dict[Tuple[int, ...], float] = {}
        rival_set: Set[Tuple[int, ...]] = set()
        if active_anchors and self.use_rel_gate:
            sent_set = set(sent_ents)
            for anc in active_anchors:
                for tgt, wt in ep_r[anc].items():
                    if tgt != pw and tgt not in sent_set:
                        rel_pos_map[tgt] = rel_pos_map.get(tgt, 0.0) + wt
            if rel_pos_map:
                for w, partners in ep_r.items():
                    if w != pw and w not in sent_set and w not in rel_pos_map and len(partners) > 0:
                        rival_set.add(w)

        rival_scale = math.exp(-self.beta_rel_neg) if (rival_set and self.beta_rel_neg > 1e-4) else 1.0

        def _scale(dmap: Dict[Tuple[int, ...], float]) -> List[Tuple[Tuple[int, ...], float]]:
            out = []
            for w, val in dmap.items():
                if w == pw or val <= 1e-4:
                    continue
                lv = math.log1p(val)
                if w in rival_set:
                    lv *= rival_scale
                if lv > 1e-4:
                    out.append((w, lv))
            return out

        st["act_bag"] = _scale(st["ep_sal"])
        st["act_oov"] = _scale(st["ep_oov"])
        if pw is not None and pw in st["ep_bi"]:
            st["act_bi"] = [(w, math.log1p(c)) for w, c in st["ep_bi"][pw].items() if w != pw and c > 0.0]
        else:
            st["act_bi"] = []

        if rel_pos_map:
            top_r = sorted(rel_pos_map.items(), key=lambda kv: -kv[1])[:40]
            st["act_rel_pos"] = [(w, math.log1p(c)) for w, c in top_r]
        else:
            st["act_rel_pos"] = []
        st["act_rel_rival"] = [(w, 1.0) for w in rival_set] if rival_set else []

    def _advance(self, st: dict, sym: int) -> None:
        is_delim = self.ep_delim_sym is not None and sym == self.ep_delim_sym
        if is_delim and st["prev_was_delim"]:
            self._reset_state(st)
            st["prev_was_delim"] = False
            self._refresh_candidates(st)
            return

        if sym in self.bdry_syms:
            if st["prefix"]:
                w = tuple(st["prefix"])
                st["prefix"].clear()
                st["word_step"] += 1
                if (st["word_step"] & 15) == 0:
                    dl16 = self.decay_long ** 16
                    for dmap in (st["ep_sal"], st["ep_oov"]):
                        for k in list(dmap.keys()):
                            nv = dmap[k] * dl16
                            if nv < 1e-3:
                                del dmap[k]
                            else:
                                dmap[k] = nv

                burst = self.word_burst.get(w, 0.0)
                is_oov = (len(w) >= 3) and (w not in self.known_df2_words)
                if burst > 0.0:
                    st["ep_sal"][w] = st["ep_sal"].get(w, 0.0) + burst
                if is_oov:
                    st["ep_oov"][w] = st["ep_oov"].get(w, 0.0) + 1.5
                if st["prev_word"] is not None:
                    st["ep_bi"][st["prev_word"]][w] += 1.0

                # Sentence-scoped contrastive relational binding on discovered anonymous word IDs!
                if burst > 0.35 or is_oov:
                    ep_r = st["ep_rel"]
                    for anc in st["sent_entities"]:
                        if anc != w:
                            ep_r[anc][w] += 1.0
                            ep_r[w][anc] += 1.0
                    if w not in st["sent_entities"]:
                        st["sent_entities"].append(w)
                        if len(st["sent_entities"]) > 12:
                            del st["sent_entities"][:-12]
                st["prev_word"] = w

            if sym in self.sent_end_syms:
                st["sent_entities"].clear()
            st["prev_was_delim"] = is_delim
            self._refresh_candidates(st)
        else:
            pos = len(st["prefix"])
            st["prefix"].append(sym)
            st["prev_was_delim"] = False
            for key in ("act_bag", "act_oov", "act_bi", "act_rel_pos", "act_rel_rival"):
                lst = st[key]
                if lst:
                    st[key] = [(w, lw) for w, lw in lst if len(w) > pos and w[pos] == sym]

    def _modulated_probs(self, p_obs: np.ndarray, p_esc: float, st: dict) -> Tuple[np.ndarray, float]:
        """Apply exact Kraft-normalized multiplicative fast-weight & M_rel modulation over chunks."""
        if not self.use_fast_bag:
            return p_obs, p_esc

        plen = len(st["prefix"])
        sym_to_id = self.base_model.sym_to_id
        d_mult = 1.0 if plen == 0 else (1.45 if plen == 1 else 1.85)
        log_mod = np.zeros_like(p_obs)
        touched = False

        def _accum(lst: List[Tuple[Tuple[int, ...], float]], beta: float) -> None:
            nonlocal touched
            if beta <= 1e-6 or not lst:
                return
            votes: Dict[int, float] = {}
            for w, lw in lst:
                nxt_sym = w[plen] if plen < len(w) else self.sep_sym
                tid = sym_to_id.get(nxt_sym)
                if tid is not None:
                    votes[tid] = votes.get(tid, 0.0) + lw
            if votes:
                touched = True
                for tid, v in votes.items():
                    log_mod[tid] += beta * d_mult * math.log1p(v)

        _accum(st["act_bag"], self.beta_bag)
        _accum(st["act_oov"], self.beta_oov)
        _accum(st["act_bi"], self.beta_bi)
        if self.use_rel_gate:
            _accum(st["act_rel_pos"], self.beta_rel_pos)
            if self.beta_rel_neg > 1e-4 and st["act_rel_rival"]:
                riv_tids: Set[int] = set()
                for w, _ in st["act_rel_rival"]:
                    nxt_sym = w[plen] if plen < len(w) else self.sep_sym
                    tid = sym_to_id.get(nxt_sym)
                    if tid is not None:
                        riv_tids.add(tid)
                if riv_tids:
                    touched = True
                    for tid in riv_tids:
                        log_mod[tid] -= 0.35 * self.beta_rel_neg * d_mult

        if not touched:
            return p_obs, p_esc

        # Exact normalized multiplicative reweighting (Kraft equality guaranteed!)
        log_mod = np.clip(log_mod, -12.0, 12.0)
        q_obs = p_obs * np.exp(log_mod)
        tot = float(q_obs.sum()) + p_esc
        return q_obs / tot, p_esc / tot

    def score_chunk_sequence_bits(self, v_seq: np.ndarray, start_idx: int = 0) -> float:
        """Strictly causal predictive log-loss (in bits) on `v_seq[start_idx:]` conditioned on `v_seq[:start_idx]`."""
        st = self._init_state()
        hist: List[int] = []
        sym_to_id = self.base_model.sym_to_id
        n_unseen = max(1, self.base_model.n_unseen)
        total_bits = 0.0
        for i, sym_raw in enumerate(v_seq):
            sym = int(sym_raw)
            tid = sym_to_id.get(sym, -1)
            if i >= start_idx:
                p_obs, p_esc = self.base_model.next_probs(hist)
                p_obs, p_esc = self._modulated_probs(p_obs, p_esc, st)
                if tid >= 0:
                    p_true = float(p_obs[tid])
                else:
                    p_true = float(p_esc) / float(n_unseen)
                total_bits += -math.log2(max(p_true, 1e-15))
            self._advance(st, sym)
            hist.append(tid if tid >= 0 else 0)
            if len(hist) > self.base_model.max_order:
                hist.pop(0)
        return total_bits

    def score_continuation_raw_bits(self, prefix_bits: np.ndarray, cont_bits: np.ndarray) -> float:
        """Score raw continuation bits given raw prefix bits using ONLY discovered `(n_bits, phase)`!"""
        full_bits = np.concatenate([prefix_bits, cont_bits])
        v_full = chunk_values(full_bits, self.n_bits, self.phase)
        v_pref = chunk_values(prefix_bits, self.n_bits, self.phase)
        return self.score_chunk_sequence_bits(v_full, start_idx=len(v_pref))


def evolve_exact_volume_relational_observer(
    train_bits: np.ndarray,
    val_frac: float = 0.16,
    sizes: Sequence[int] = tuple(range(1, 13)),
    max_order: int = 5,
) -> Tuple[ExactVolRelationalObserver, dict]:
    """End-to-end zero-hardcoding observer: raw bits -> exact volume clock -> words -> M_rel!"""
    # 1. Discover exact clock (n*, phase*) via Rodriguez (2005) exact volume + society bill
    n_star, phase_star, clock_table = choose_clock(train_bits, sizes=sizes)
    v_all = chunk_values(train_bits, n_star, phase_star)

    # Null/coin guard: if n_star == 1, raw bitstream has no multi-bit symbols -> pure 1-bit KT!
    if n_star == 1:
        bm = _ExactKTChunkModel(n_bits=1, max_order=3)
        bm.fit(v_all)
        obs = ExactVolRelationalObserver(
            n_bits=1,
            phase=phase_star,
            sep_sym=-1,
            ep_delim_sym=None,
            sent_end_syms=set(),
            bdry_syms=set(),
            discovered_marks=(),
            base_model=bm,
            word_burst={},
            known_df2_words=set(),
            use_fast_bag=False,
            use_rel_gate=False,
        )
        return obs, {
            "n_bits": 1,
            "phase": phase_star,
            "structured": False,
            "discovered_marks": [],
            "sep_sym": None,
            "ep_delim_sym": None,
            "sent_end_syms": [],
        }

    # Strict train/internal-val split on the discovered chunk stream (zero test peeking!)
    split_idx = int(len(v_all) * (1.0 - val_frac))
    v_fit = v_all[:split_idx]
    v_val = v_all[split_idx:]

    # 2. Discover hierarchical word end-marks via exact volume-uniform ladder (`chunk_ladder.discover_ladder`)!
    #    On natural prose, Level 1 finds word separators directly; on template-heavy worlds (MicroWorld,
    #    LongChapter), Level 1 cuts repeated clauses/lines and Level 2 (`ladder[-1]`) recovers atomic words!
    ladder = discover_ladder(v_fit[: min(len(v_fit), 60_000)], max_levels=3)
    marks = list(ladder[-1].marks) if ladder else []
    if not marks:
        bm = _ExactKTChunkModel(n_bits=n_star, max_order=max_order)
        bm.fit(v_all)
        obs = ExactVolRelationalObserver(
            n_bits=n_star,
            phase=phase_star,
            sep_sym=-1,
            ep_delim_sym=None,
            sent_end_syms=set(),
            bdry_syms=set(),
            discovered_marks=(),
            base_model=bm,
            word_burst={},
            known_df2_words=set(),
            use_fast_bag=False,
            use_rel_gate=False,
        )
        return obs, {
            "n_bits": n_star,
            "phase": phase_star,
            "structured": False,
            "discovered_marks": [],
            "sep_sym": None,
            "ep_delim_sym": None,
            "sent_end_syms": [],
        }

    sep_sym = int(marks[0])
    uniq_syms = sorted(set(int(x) for x in v_fit))
    ep_delim, sent_ends, bdry_syms = _blind_detect_episode_and_sentence_marks(v_fit, sep_sym, marks, uniq_syms)

    # 3. Compute within-episode word burstiness & df >= 2 purely on `v_fit` anonymous words
    episodes: List[List[Tuple[int, ...]]] = [[]]
    cur_w: List[int] = []
    prev_del = False
    for x in v_fit:
        s = int(x)
        is_d = ep_delim is not None and s == ep_delim
        if is_d and prev_del:
            if cur_w:
                episodes[-1].append(tuple(cur_w))
                cur_w = []
            if episodes[-1]:
                episodes.append([])
            prev_del = False
            continue
        if s in bdry_syms:
            if cur_w:
                episodes[-1].append(tuple(cur_w))
                cur_w = []
        else:
            cur_w.append(s)
        prev_del = is_d
    if cur_w:
        episodes[-1].append(tuple(cur_w))
    episodes = [ep for ep in episodes if len(ep) >= 5]

    tf = Counter()
    df = Counter()
    for ep in episodes:
        tf.update(ep)
        df.update(set(ep))
    n_ep = max(1, len(episodes))
    known_df2 = {w for w, d in df.items() if d >= 2}
    word_burst: Dict[Tuple[int, ...], float] = {}
    for w, tot_c in tf.items():
        d_c = df[w]
        if d_c >= 2 and len(w) >= 3:
            # Empirical-Bayes burstiness: high within-episode repeat rate + low doc fraction!
            mean_in_ep = tot_c / float(d_c)
            idf = math.log((n_ep + 1.0) / (d_c + 1.0))
            b_val = max(0.0, (mean_in_ep - 1.05) * idf)
            if b_val > 0.15:
                word_burst[w] = min(b_val, 8.0)

    # 4. Fit base KT model on `v_fit` and calibrate fast-weight scalars strictly on `v_val`!
    bm_fit = _ExactKTChunkModel(n_bits=n_star, max_order=max_order)
    bm_fit.fit(v_fit)
    cand = ExactVolRelationalObserver(
        n_bits=n_star,
        phase=phase_star,
        sep_sym=sep_sym,
        ep_delim_sym=ep_delim,
        sent_end_syms=sent_ends,
        bdry_syms=bdry_syms,
        discovered_marks=tuple(int(m) for m in marks),
        base_model=bm_fit,
        word_burst=word_burst,
        known_df2_words=known_df2,
        use_fast_bag=True,
        use_rel_gate=True,
    )
    # Limit calibration scan to <= 20,000 chunks so calibration is blazingly fast (~1-2s!)
    v_val_cal = v_val[: min(len(v_val), 20_000)]
    base_val_bits = cand.clone_ablation(False, False).score_chunk_sequence_bits(v_val_cal)

    # Coordinate search on internal val set (strictly causal, zero test peeking!)
    best_bag, best_oov, best_bi = 0.0, 0.0, 0.0
    best_bits = base_val_bits
    for bb in (0.0, 0.35, 0.70, 1.10):
        cand.beta_bag = bb
        cand.beta_oov = 0.85 * bb
        cand.beta_bi = 0.35 * bb
        cand.beta_rel_pos = 0.0
        cand.beta_rel_neg = 0.0
        b = cand.score_chunk_sequence_bits(v_val_cal)
        if b < best_bits - 1.0:
            best_bits = b
            best_bag, best_oov, best_bi = bb, 0.85 * bb, 0.35 * bb

    cand.beta_bag, cand.beta_oov, cand.beta_bi = best_bag, best_oov, best_bi
    best_rp, best_rn = 0.0, 0.0
    for rp in (0.0, 0.60, 1.20, 2.00):
        for rn in (0.0, 1.50, 3.00):
            if rp == 0.0 and rn > 0.0:
                continue
            cand.beta_rel_pos = rp
            cand.beta_rel_neg = rn
            b = cand.score_chunk_sequence_bits(v_val_cal)
            if b < best_bits - 0.5:
                best_bits = b
                best_rp, best_rn = rp, rn

    # 5. Refit base KT model on ALL training chunks `v_all` with frozen val-calibrated weights!
    bm_full = _ExactKTChunkModel(n_bits=n_star, max_order=max_order)
    bm_full.fit(v_all)
    final_obs = ExactVolRelationalObserver(
        n_bits=n_star,
        phase=phase_star,
        sep_sym=sep_sym,
        ep_delim_sym=ep_delim,
        sent_end_syms=sent_ends,
        bdry_syms=bdry_syms,
        discovered_marks=tuple(int(m) for m in marks),
        base_model=bm_full,
        word_burst=word_burst,
        known_df2_words=known_df2,
        beta_bag=best_bag,
        beta_oov=best_oov,
        beta_bi=best_bi,
        beta_rel_pos=best_rp,
        beta_rel_neg=best_rn,
        use_fast_bag=(best_bag > 0.0 or best_rp > 0.0),
        use_rel_gate=(best_rp > 0.0),
    )

    diag = {
        "n_bits": n_star,
        "phase": phase_star,
        "structured": True,
        "discovered_marks": [int(m) for m in marks],
        "sep_sym": sep_sym,
        "ep_delim_sym": ep_delim,
        "sent_end_syms": sorted(int(s) for s in sent_ends),
        "n_bdry_syms": len(bdry_syms),
        "n_bursty_words": len(word_burst),
        "val_base_bpc": round(base_val_bits / max(1, len(v_val_cal)), 4),
        "val_rel_bpc": round(best_bits / max(1, len(v_val_cal)), 4),
        "beta_bag": best_bag,
        "beta_oov": round(best_oov, 3),
        "beta_bi": round(best_bi, 3),
        "beta_rel_pos": best_rp,
        "beta_rel_neg": best_rn,
    }
    return final_obs, diag
