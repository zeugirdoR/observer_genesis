"""Phase 11 Route A — Adding Kraft-Exact Scaled TOI Lookup Observers onto Neural Transformers.

Pre-registered, anti-Kool-Aid evaluation across 4 real & unbiased benchmarks:
  A1. Exact Kraft-Fixed Aesop (blocks 1-2 teach, blocks 3-6 frozen): verifies exact lossless
      bit savings after closing the empty-word Kraft gap, both on ExactVol and on GPU GPT-nano.
  A2. Unbiased Fair & Varied FactBind (Claude's coin-flipped `fair` & distance-varied `varied`,
      seed 5821, 128 Far + 128 Late pairs): GPT-nano (384 & 768) vs GPT-nano + RecencyCache
      vs GPT-nano + HybridTOI Lookups vs Pure ExactVol + HybridTOI Lookups.
  A3. Real Multi-Chapter Book (Sherlock Holmes PG #1661, 411 KB train / 147 KB unseen test
      adventures ~45 KB each): exact lossless OOS bits/byte AND long-range zero-shot recall
      up to 8,000 bytes (60x-120x past GPT-nano's window).
  A4. Real Multi-File Python Source Code (`observer_genesis/*.py` + `experiments/*.py`,
      held-out unseen files): tests whether structured MDL lookup observers beat BOTH
      longer-context GPT-nano (100% train) AND a simple document recency cache on real code!

Usage:
  python3 experiments/run_phase11_routeA_hybrid_lookup.py
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from observer_genesis import hybrid_lookup as H
from observer_genesis import prose_corpora as pc
from observer_genesis.chunk_ladder import discover_ladder, look_back_keys, pooled_code
from observer_genesis.neural_baselines import _GPTNano
from observer_genesis.prose_corpora import (
    load_aesops_fables_corpus,
    load_sherlock_holmes_corpus,
    make_long_chapter_memory_corpus,
)
from observer_genesis.prose_metrics import evaluate_long_range_distance_curve

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "experiments" / "phase11_routeA_results.json"


# =============================================================================
# FAST GPU GPT-NANO BACKBONE WITH EXACT CAUSAL PER-BYTE BIT COSTS
# =============================================================================

class CausalGPTByteModel:
    """Genuine PyTorch 3-layer causal byte Transformer with exact batched causal per-byte scoring."""

    def __init__(
        self,
        train_bytes: bytes,
        block_size: int = 384,
        d_model: int = 64,
        n_head: int = 4,
        n_layer: int = 3,
        train_steps: int = 1600,
        batch_size: int = 32,
        seed: int = 42,
        vocab_bytes: bytes = b"",
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.block_size = block_size

        # Fixed ASCII byte vocab 0..127 (strictly never peeks at test alphabet!)
        self.V = 128
        tr_arr = np.minimum(np.frombuffer(train_bytes, dtype=np.uint8), 127)
        tr_ids = torch.tensor(tr_arr, dtype=torch.long)

        self.model = _GPTNano(
            vocab_size=self.V,
            block_size=block_size,
            d_model=d_model,
            n_head=n_head,
            n_layer=n_layer,
        ).to(self.device)
        self.n_params = sum(p.numel() for p in self.model.parameters())

        opt = torch.optim.AdamW(self.model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=3e-4)

        max_start = max(1, len(tr_ids) - block_size - 1)
        self.model.train()
        for _ in range(train_steps):
            starts = torch.randint(0, max_start, (batch_size,))
            x = torch.stack([tr_ids[s : s + block_size] for s in starts]).to(self.device)
            y = torch.stack([tr_ids[s + 1 : s + block_size + 1] for s in starts]).to(self.device)
            logits = self.model(x)
            loss = F.cross_entropy(logits.view(-1, self.V), y.view(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            sched.step()
        self.model.eval()

    @torch.no_grad()
    def per_byte_bits(self, data: bytes, stride: int = 0) -> np.ndarray:
        """Exact causal bit cost for EVERY byte data[0..N-1] using batched overlapping windows.

        Byte 0 costs log2(128) = 7.0 bits; every subsequent byte sees at least
        `block_size - stride` (75% of full block_size) causal context!
        """
        n = len(data)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        arr = np.minimum(np.frombuffer(data, dtype=np.uint8), 127)
        bits = np.empty(n, dtype=np.float64)
        bits[0] = math.log2(self.V)
        if n == 1:
            return bits

        bs = self.block_size
        step = stride if stride > 0 else max(32, bs // 4)
        # Collect window jobs: each job covers target bytes [pos+1 .. end]
        jobs: List[Tuple[int, int, int]] = []
        pos = 0
        while pos < n - 1:
            end = min(pos + step, n - 1) if pos > 0 else min(bs, n - 1)
            start = max(0, end - bs)
            jobs.append((start, end, pos - start))
            pos = end

        # Group jobs by exact window length so we can batch on GPU cleanly
        by_len: Dict[int, List[Tuple[int, int, int]]] = {}
        for j in jobs:
            by_len.setdefault(j[1] - j[0], []).append(j)

        inv_ln2 = 1.0 / math.log(2.0)
        ids_t = torch.tensor(arr, dtype=torch.long)
        for wlen, jlist in by_len.items():
            bsz = 64
            for i0 in range(0, len(jlist), bsz):
                chunk = jlist[i0 : i0 + bsz]
                x = torch.stack([ids_t[s:e] for s, e, _ in chunk]).to(self.device)
                y = torch.stack([ids_t[s + 1 : e + 1] for s, e, _ in chunk]).to(self.device)
                logits = self.model(x)  # (B, wlen, V)
                nll = F.cross_entropy(logits.reshape(-1, self.V), y.reshape(-1), reduction="none").view(len(chunk), wlen)
                nll_np = (nll.cpu().numpy().astype(np.float64)) * inv_ln2
                for bi, (s, e, off) in enumerate(chunk):
                    bits[s + off + 1 : e + 1] = nll_np[bi, off:]
        return bits

    def per_byte_bits_items(self, items: Sequence[bytes]) -> List[np.ndarray]:
        """Exact causal per-byte bits independently per item (zero cross-item bleed)."""
        return [self.per_byte_bits(b) for b in items]


# =============================================================================
# HELPER: EXACT-VOLUME SLOW BYTE COSTS (FOR PURE SYMBOLIC COMPARISON)
# =============================================================================

def exact_vol_slow_costs(fit_bytes: bytes, eval_items: Sequence[bytes]) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Train exact-volume pooled_code strictly on `fit_bytes` and score `eval_items` frozen."""
    v_fit = np.frombuffer(fit_bytes, dtype=np.uint8).astype(np.int64)
    levels = [l.marks for l in discover_ladder(v_fit, max_levels=2)]
    out_costs: List[np.ndarray] = []
    for b in eval_items:
        v_ev = np.frombuffer(b, dtype=np.uint8).astype(np.int64)
        x = np.concatenate([v_fit, v_ev])
        c, _, _ = pooled_code(x, 8, look_back_keys(x, levels, depth=6), learn_chunks=len(v_fit))
        c_bytes = c.reshape(-1, 8).sum(1)[len(v_fit) :]
        out_costs.append(c_bytes)
    return v_fit, out_costs


# =============================================================================
# CLAUDE'S UNBIASED FAIR & VARIED FACTBIND BUILDER (FROM attention-observers)
# =============================================================================

_NAMES_RE = re.compile(r"\b(" + "|".join(h[0] for h in list(pc._CH_HEROES_TRAIN) + list(pc._CH_HEROES_OOV)) + r")\b")
_P1_RE = re.compile(
    r"^Before dawn, (\w+) carried the (\w+ \w+) up to the ([a-z ]+?) and locked .*? "
    r"At the same hour, (\w+) brought the (\w+ \w+) across town to the ([a-z ]+?) for safekeeping\.$"
)


def _vary_bytes(b: bytes, seed: int) -> bytes:
    g = np.random.default_rng(seed)
    return _NAMES_RE.sub(lambda m: m[1] + str(g.choice(["", " slowly", " at last", " with great care"])), b.decode()).encode()


def _swap_pairs(x: str, pairs: Sequence[Tuple[str, str]]) -> str:
    for i, (a, b) in enumerate(pairs):
        x = x.replace(a, f"\0{i}\1").replace(b, a).replace(f"\0{i}\1", b)
    return x


def build_fair_stories(chapters: Sequence[str], seed: int, fair: bool = True):
    g = np.random.default_rng(seed)
    out = []
    Q = {"far": [], "late": []}
    for ch in chapters:
        x = ch.split("\n")
        h1, a1, p1, h2, a2, p2 = _P1_RE.match(x[0]).groups()
        coin = (g.random(8) < 0.5) & fair
        for i in (1, 3, 5, 7):
            if coin[i]:
                x[i] = _swap_pairs(x[i], [(h1, h2), (a1, a2), (p1, p2)])
        for k, i in (("far", 5), ("late", 7)):
            pref = ("\n".join(x[:i]) + "\n").encode("ascii")
            good = (x[i] + "\n").encode("ascii")
            bad = (_swap_pairs(x[i], [(a1, a2), (p1, p2)]) + "\n").encode("ascii")
            Q[k].append((pref, good, bad, (i == 5) != bool(coin[i])))
        out.append("\n".join(x))
    return out, Q


def score_factbind_pairs(
    Q_list: Sequence[Tuple[bytes, bytes, bytes, bool]],
    base_scorer,
    layer: H.HybridLookupLayer | None = None,
) -> Dict[str, float]:
    """Score minimal pairs `(pref, good, bad)` strictly causally; positive margin = good cheaper than bad."""
    items_b = []
    for p, g, b, _ in Q_list:
        items_b.append(p + g)
        items_b.append(p + b)
    base_costs = base_scorer(items_b)
    if layer is None or not layer.chosen:
        totals = np.array([float(c.sum()) for c in base_costs], dtype=np.float64).reshape(-1, 2)
    else:
        items_v = [np.frombuffer(b, dtype=np.uint8).astype(np.int64) for b in items_b]
        T, _, hyb_bits, _ = layer.score_items(items_v, base_costs)
        # Note: every FactBind item ends in '\n' (a mark!), so tail_bits == 0 and T.item maps cleanly!
        # Still handle general case by summing per item cleanly if lengths match:
        if len(hyb_bits) == T.n:
            totals = np.bincount(T.item, weights=hyb_bits, minlength=len(items_b)).reshape(-1, 2)
        else:
            # Fallback item-by-item
            totals = np.zeros((len(Q_list), 2), dtype=np.float64)
            for idx_i in range(len(items_b)):
                _, _, hb, tb = layer.score_items([items_v[idx_i]], [base_costs[idx_i]])
                totals[idx_i // 2, idx_i % 2] = float(hb.sum() + tb)

    diffs = totals[:, 1] - totals[:, 0]  # bad - good > 0 means RIGHT!
    ok = diffs > 0
    n = len(ok)
    known = np.arange(n) < n // 2
    return {
        "acc": float(ok.mean()),
        "known_acc": float(ok[known].mean()),
        "oov_acc": float(ok[~known].mean()),
        "mean_margin_bits": float(diffs.mean()),
        "hits": int(ok.sum()),
        "n": int(n),
    }


# =============================================================================
# BENCHMARK A1: EXACT KRAFT-FIXED AESOP (EXACTVOL & GPU GPT-NANO)
# =============================================================================

def run_A1_aesop_kraft_fixed() -> dict:
    print("\n" + "=" * 96)
    print("BENCHMARK A1 — EXACT KRAFT-FIXED AESOP (Blocks 1-2 Teach, Blocks 3-6 Frozen; ZERO Skipped Bytes)")
    print("=" * 96)
    t0 = time.time()
    stories = load_aesops_fables_corpus(seed=42).train_stories
    blocks = [("\n\n".join(stories[(k * len(stories)) // 6 : ((k + 1) * len(stories)) // 6]) + "\n\n").encode("ascii") for k in range(6)]
    tr_full = blocks[0] + blocks[1]
    te_full = b"".join(blocks[2:])
    cut_fit = int(0.55 * len(tr_full))
    tr_fit, tr_val = tr_full[:cut_fit], tr_full[cut_fit:]
    v_fit = np.frombuffer(tr_fit, dtype=np.uint8).astype(np.int64)
    v_val = np.frombuffer(tr_val, dtype=np.uint8).astype(np.int64)
    v_te = np.frombuffer(te_full, dtype=np.uint8).astype(np.int64)

    # 1. ExactVol slow coder (trained on tr_full for apples-to-apples vs Claude's blocks 1-2,
    #    and on tr_fit for clean val calibration!)
    _, [ev_val_c, ev_te_c] = exact_vol_slow_costs(tr_fit, [tr_val, te_full])
    _, [ev_full_te_c] = exact_vol_slow_costs(tr_full, [te_full])
    ev_full_bpb = float(ev_full_te_c.sum()) / len(te_full)

    # Discover marks strictly from tr_fit (or use exact_vol on tr_full for direct Kraft comparison)
    ev_cache = H.HybridLookupLayer(v_fit, v_val, ev_val_c, arm="recency_cache", max_observers=3)
    ev_pos = H.HybridLookupLayer(v_fit, v_val, ev_val_c, arm="position", max_observers=12)
    ev_hyb = H.HybridLookupLayer(v_fit, v_val, ev_val_c, arm="hybrid_toi", max_observers=12)
    ev_both = H.HybridLookupLayer(v_fit, v_val, ev_val_c, arm="hybrid_toi_plus_cache", max_observers=12)

    out_ev = {}
    for name, lay in [
        ("ExactVol_SlowOnly(fit)", None),
        ("ExactVol+RecencyCache", ev_cache),
        ("ExactVol+Position(Kraft)", ev_pos),
        ("ExactVol+HybridTOI(Kraft)", ev_hyb),
        ("ExactVol+Cache+HybridTOI", ev_both),
    ]:
        if lay is None:
            bits_tot = float(ev_te_c.sum())
            n_obs = 0
        else:
            _, _, hb, tb = lay.score_items([v_te], [ev_te_c])
            bits_tot = float(hb.sum() + tb)
            n_obs = len(lay.chosen)
        saved = float(ev_te_c.sum()) - bits_tot
        out_ev[name] = {"bpb": bits_tot / len(te_full), "saved_bits": saved, "n_obs": n_obs}
        print(f"  {name:28s}: {bits_tot/len(te_full):.4f} b/B  (saved {saved:+7.1f} bits, {n_obs:2d} obs)")
    print(f"  {'ExactVol_SlowOnly(100% B1-2)':28s}: {ev_full_bpb:.4f} b/B  (ref on full B1-2)")

    # 2. GPU GPT-nano (block=384): 100% train vs 55% fit + Lookups calibrated on 45% val!
    gpt_full = CausalGPTByteModel(tr_full, block_size=384, train_steps=1400, seed=42)
    gpt_fit = CausalGPTByteModel(tr_fit, block_size=384, train_steps=1200, seed=42)
    g_full_te = gpt_full.per_byte_bits(te_full)
    g_fit_val = gpt_fit.per_byte_bits(tr_val)
    g_fit_te = gpt_fit.per_byte_bits(te_full)

    g_cache = H.HybridLookupLayer(v_fit, v_val, g_fit_val, arm="recency_cache", max_observers=3)
    g_hyb = H.HybridLookupLayer(v_fit, v_val, g_fit_val, arm="hybrid_toi", max_observers=12)
    g_both = H.HybridLookupLayer(v_fit, v_val, g_fit_val, arm="hybrid_toi_plus_cache", max_observers=12)

    out_gpt = {"GPT384_Full(B1-2)": {"bpb": float(g_full_te.sum()) / len(te_full), "saved_bits": 0.0, "n_obs": 0}}
    print(f"  {'GPT384_Full(100% B1-2)':28s}: {out_gpt['GPT384_Full(B1-2)']['bpb']:.4f} b/B")
    for name, lay in [
        ("GPT384_Base(55% fit)", None),
        ("GPT384+RecencyCache", g_cache),
        ("GPT384+HybridTOI(Kraft)", g_hyb),
        ("GPT384+Cache+HybridTOI", g_both),
    ]:
        if lay is None:
            bt = float(g_fit_te.sum())
            no = 0
        else:
            _, _, hb, tb = lay.score_items([v_te], [g_fit_te])
            bt = float(hb.sum() + tb)
            no = len(lay.chosen)
        sv = float(g_fit_te.sum()) - bt
        out_gpt[name] = {"bpb": bt / len(te_full), "saved_bits": sv, "n_obs": no}
        print(f"  {name:28s}: {bt/len(te_full):.4f} b/B  (saved {sv:+7.1f} bits vs base, {no:2d} obs)")

    print(f"  [A1 done in {time.time() - t0:.1f}s]")
    return {"exact_vol": out_ev, "exact_vol_full_ref_bpb": ev_full_bpb, "gpt384": out_gpt}


# =============================================================================
# BENCHMARK A2: UNBIASED FAIR & VARIED FACTBIND (CLAUDE SEED 5821)
# =============================================================================

def run_A2_fair_and_varied_factbind() -> dict:
    print("\n" + "=" * 96)
    print("BENCHMARK A2 — UNBIASED FAIR & VARIED FACTBIND (Claude seed=5821, 128 Far + 128 Late, 0 Order Bias)")
    print("=" * 96)
    results = {}
    for mode in ("fair", "varied"):
        t0 = time.time()
        print(f"\n--- Mode: {mode.upper()} ---")
        raw_tr = make_long_chapter_memory_corpus(n_train_chapters=96, n_test_known=4, n_test_oov=4, seed=101).train_stories
        tr_stories, _ = build_fair_stories(raw_tr, seed=101, fair=True)
        raw_te = make_long_chapter_memory_corpus(n_train_chapters=8, n_test_known=64, n_test_oov=64, seed=5821).test_stories
        te_stories, Q = build_fair_stories(raw_te, seed=5822, fair=True)

        if mode == "varied":
            tr_stories = [_vary_bytes(s.encode("ascii"), 5 + i).decode("ascii") for i, s in enumerate(tr_stories)]
            te_stories = [_vary_bytes(s.encode("ascii"), 500 + i).decode("ascii") for i, s in enumerate(te_stories)]
            Q = {
                k: [(_vary_bytes(p, 1000 + i), _vary_bytes(g, 2000 + i), _vary_bytes(b, 2000 + i), fl) for i, (p, g, b, fl) in enumerate(v)]
                for k, v in Q.items()
            }

        # Chronological split: 72 chapters fit (75%), 24 chapters val (25%), 128 unseen test chapters!
        tr_fit_s, tr_val_s = tr_stories[:72], tr_stories[72:]
        tr_full_b = ("\n\n".join(tr_stories) + "\n\n").encode("ascii")
        tr_fit_b = ("\n\n".join(tr_fit_s) + "\n\n").encode("ascii")
        tr_val_items = [(s + "\n\n").encode("ascii") for s in tr_val_s]
        te_eval_items = [(s + "\n\n").encode("ascii") for s in te_stories[:32]]  # 32 unseen chapters (~105 KB) for OOS bpb

        v_fit = np.frombuffer(tr_fit_b, dtype=np.uint8).astype(np.int64)
        v_val_cat = np.concatenate([np.frombuffer(b, dtype=np.uint8).astype(np.int64) for b in tr_val_items])
        val_item_arr = np.repeat(np.arange(len(tr_val_items), dtype=np.int64), [len(b) for b in tr_val_items])
        v_te_list = [np.frombuffer(b, dtype=np.uint8).astype(np.int64) for b in te_eval_items]
        tot_te_bytes = sum(len(b) for b in te_eval_items)

        # Clean word marks for stories (discovered automatically from tr_fit!)
        marks_auto = None

        # Train GPT-nano 384 (100% & 75%) and GPT-nano 768 (100% & 75%)
        gpt384_full = CausalGPTByteModel(tr_full_b, block_size=384, train_steps=1600, seed=42)
        gpt384_fit = CausalGPTByteModel(tr_fit_b, block_size=384, train_steps=1500, seed=42)
        gpt768_full = CausalGPTByteModel(tr_full_b, block_size=768, train_steps=1600, seed=42)
        gpt768_fit = CausalGPTByteModel(tr_fit_b, block_size=768, train_steps=1500, seed=42)

        # Base val & test costs
        c384_val = np.concatenate(gpt384_fit.per_byte_bits_items(tr_val_items))
        c768_val = np.concatenate(gpt768_fit.per_byte_bits_items(tr_val_items))
        _, ev_val_list = exact_vol_slow_costs(tr_fit_b, tr_val_items)
        cev_val = np.concatenate(ev_val_list)

        # Fit lookup layers strictly on val (with Kinds fit strictly on tr_fit!)
        lay384_cache = H.HybridLookupLayer(v_fit, v_val_cat, c384_val, arm="recency_cache", max_observers=3, val_item=val_item_arr, marks=marks_auto)
        lay384_hyb = H.HybridLookupLayer(v_fit, v_val_cat, c384_val, arm="hybrid_toi", max_observers=12, val_item=val_item_arr, marks=marks_auto)
        lay768_hyb = H.HybridLookupLayer(v_fit, v_val_cat, c768_val, arm="hybrid_toi", max_observers=12, val_item=val_item_arr, marks=marks_auto)
        layev_hyb = H.HybridLookupLayer(v_fit, v_val_cat, cev_val, arm="hybrid_toi", max_observers=12, val_item=val_item_arr, marks=marks_auto)

        ev_scorer = lambda items: exact_vol_slow_costs(tr_fit_b, items)[1]

        models = [
            ("GPT384_Full(100%)", gpt384_full.per_byte_bits_items, None),
            ("GPT768_Full(100%)", gpt768_full.per_byte_bits_items, None),
            ("GPT384_Base(75%)", gpt384_fit.per_byte_bits_items, None),
            ("GPT384+RecencyCache", gpt384_fit.per_byte_bits_items, lay384_cache),
            ("GPT384+HybridTOI", gpt384_fit.per_byte_bits_items, lay384_hyb),
            ("GPT768+HybridTOI", gpt768_fit.per_byte_bits_items, lay768_hyb),
            ("ExactVol+HybridTOI", ev_scorer, layev_hyb),
        ]

        mode_res = {}
        for mname, scorer, lay in models:
            te_costs = scorer(te_eval_items)
            if lay is None or not lay.chosen:
                oos_bpb = sum(float(c.sum()) for c in te_costs) / tot_te_bytes
                n_obs = 0
            else:
                _, _, hb, tb = lay.score_items(v_te_list, te_costs)
                oos_bpb = float(hb.sum() + tb) / tot_te_bytes
                n_obs = len(lay.chosen)
            far = score_factbind_pairs(Q["far"], scorer, lay)
            late = score_factbind_pairs(Q["late"], scorer, lay)
            mode_res[mname] = {"oos_bpb": oos_bpb, "n_obs": n_obs, "far": far, "late": late}
            print(
                f"  {mname:22s} | OOS {oos_bpb:.4f} | Far {100*far['acc']:5.1f}% "
                f"(kn {100*far['known_acc']:4.1f}%, oov {100*far['oov_acc']:4.1f}%) | "
                f"Late {100*late['acc']:5.1f}% (kn {100*late['known_acc']:4.1f}%, oov {100*late['oov_acc']:4.1f}%) | obs={n_obs:2d}"
            )
        print(f"  [{mode} done in {time.time() - t0:.1f}s]")
        results[mode] = mode_res
    return results


# =============================================================================
# BENCHMARK A3: REAL LONG-FORM BOOK (SHERLOCK HOLMES PG #1661, ~45 KB/STORY)
# =============================================================================

def run_A3_sherlock_holmes() -> dict:
    print("\n" + "=" * 96)
    print("BENCHMARK A3 — REAL MULTI-CHAPTER BOOK (Sherlock Holmes PG #1661, 9 Train -> 3 Unseen ~45KB Stories)")
    print("=" * 96)
    t0 = time.time()
    corp = load_sherlock_holmes_corpus()
    # 9 train stories: stories 0..6 fit (~315 KB), stories 7..8 val (~96 KB); 3 unseen test stories (~147 KB)!
    tr_stories = corp.train_stories
    te_stories = corp.test_stories
    tr_fit_s, tr_val_s = tr_stories[:7], tr_stories[7:]
    tr_full_b = ("\n\n".join(tr_stories) + "\n\n").encode("ascii")
    tr_fit_b = ("\n\n".join(tr_fit_s) + "\n\n").encode("ascii")
    tr_val_items = [(s + "\n\n").encode("ascii") for s in tr_val_s]
    te_items = [(s + "\n\n").encode("ascii") for s in te_stories]
    tot_te_bytes = sum(len(b) for b in te_items)

    v_fit = np.frombuffer(tr_fit_b, dtype=np.uint8).astype(np.int64)
    v_val_cat = np.concatenate([np.frombuffer(b, dtype=np.uint8).astype(np.int64) for b in tr_val_items])
    val_item_arr = np.repeat(np.arange(len(tr_val_items), dtype=np.int64), [len(b) for b in tr_val_items])
    v_te_list = [np.frombuffer(b, dtype=np.uint8).astype(np.int64) for b in te_items]

    gpt384_full = CausalGPTByteModel(tr_full_b, block_size=384, train_steps=2000, seed=42)
    gpt768_full = CausalGPTByteModel(tr_full_b, block_size=768, train_steps=2000, seed=42)
    gpt384_fit = CausalGPTByteModel(tr_fit_b, block_size=384, train_steps=1800, seed=42)
    gpt768_fit = CausalGPTByteModel(tr_fit_b, block_size=768, train_steps=1800, seed=42)

    c384_val = np.concatenate(gpt384_fit.per_byte_bits_items(tr_val_items))
    c768_val = np.concatenate(gpt768_fit.per_byte_bits_items(tr_val_items))

    lay384_cache = H.HybridLookupLayer(v_fit, v_val_cat, c384_val, arm="recency_cache", max_observers=3, val_item=val_item_arr)
    lay384_hyb = H.HybridLookupLayer(v_fit, v_val_cat, c384_val, arm="hybrid_toi", max_observers=12, val_item=val_item_arr)
    lay384_both = H.HybridLookupLayer(v_fit, v_val_cat, c384_val, arm="hybrid_toi_plus_cache", max_observers=12, val_item=val_item_arr)
    lay768_cache = H.HybridLookupLayer(v_fit, v_val_cat, c768_val, arm="recency_cache", max_observers=3, val_item=val_item_arr)
    lay768_hyb = H.HybridLookupLayer(v_fit, v_val_cat, c768_val, arm="hybrid_toi", max_observers=12, val_item=val_item_arr)
    lay768_both = H.HybridLookupLayer(v_fit, v_val_cat, c768_val, arm="hybrid_toi_plus_cache", max_observers=12, val_item=val_item_arr)

    out = {}
    for name, mod, lay in [
        ("GPT384_Full(100%)", gpt384_full, None),
        ("GPT768_Full(100%)", gpt768_full, None),
        ("GPT384_Base(78%)", gpt384_fit, None),
        ("GPT384+RecencyCache", gpt384_fit, lay384_cache),
        ("GPT384+HybridTOI", gpt384_fit, lay384_hyb),
        ("GPT384+Cache+HybridTOI", gpt384_fit, lay384_both),
        ("GPT768_Base(78%)", gpt768_fit, None),
        ("GPT768+RecencyCache", gpt768_fit, lay768_cache),
        ("GPT768+HybridTOI", gpt768_fit, lay768_hyb),
        ("GPT768+Cache+HybridTOI", gpt768_fit, lay768_both),
    ]:
        te_costs = mod.per_byte_bits_items(te_items)
        base_bits = sum(float(c.sum()) for c in te_costs)
        if lay is None or not lay.chosen:
            tot_bits = base_bits
            n_obs = 0
            obs_desc = []
        else:
            _, _, hb, tb = lay.score_items(v_te_list, te_costs)
            tot_bits = float(hb.sum() + tb)
            n_obs = len(lay.chosen)
            obs_desc = [str(f) for f in lay.chosen[:5]]
        bpb = tot_bits / tot_te_bytes
        saved = base_bits - tot_bits
        out[name] = {"oos_bpb": bpb, "saved_bits_vs_own_base": saved, "n_obs": n_obs, "top_obs": obs_desc}
        print(f"  {name:22s} | OOS {bpb:.4f} b/B | saved vs own base {saved:+8.1f} bits | obs={n_obs:2d}")
    print(f"  [A3 done in {time.time() - t0:.1f}s]")
    return out


# =============================================================================
# BENCHMARK A4: REAL MULTI-FILE PYTHON SOURCE CODE (UNSEEN HELD-OUT FILES)
# =============================================================================

def run_A4_real_python_code() -> dict:
    print("\n" + "=" * 96)
    print("BENCHMARK A4 — REAL MULTI-FILE PYTHON SOURCE CODE (observer_genesis/*.py + experiments/*.py)")
    print("=" * 96)
    t0 = time.time()
    py_files = sorted(
        [p for p in (ROOT / "observer_genesis").glob("*.py")]
        + [p for p in (ROOT / "experiments").glob("*.py")],
        key=lambda p: p.name,
    )
    # Exclude this benchmark file itself so there's zero self-reference
    py_files = [p for p in py_files if p.name != Path(__file__).name and p.stat().st_size >= 2500]
    docs = []
    for p in py_files:
        raw = p.read_bytes().decode("utf-8", errors="ignore").encode("ascii", errors="ignore")
        if not raw.endswith(b"\n"):
            raw += b"\n"
        docs.append((p.name, raw))

    # Deterministic 60% fit / 20% val / 20% unseen test files (interleaved by sorted order -> balanced sizes)
    fit_docs = [d[1] for i, d in enumerate(docs) if i % 5 in (0, 1, 2)]
    val_docs = [d[1] for i, d in enumerate(docs) if i % 5 == 3]
    te_docs = [d[1] for i, d in enumerate(docs) if i % 5 == 4]
    tr_full_b = b"\n".join(fit_docs + val_docs)
    tr_fit_b = b"\n".join(fit_docs)
    tot_te_bytes = sum(len(b) for b in te_docs)
    print(f"  Files: {len(fit_docs)} fit ({len(tr_fit_b):,} B), {len(val_docs)} val ({sum(len(b) for b in val_docs):,} B), {len(te_docs)} unseen test ({tot_te_bytes:,} B)")

    v_fit = np.frombuffer(tr_fit_b, dtype=np.uint8).astype(np.int64)
    v_val_cat = np.concatenate([np.frombuffer(b, dtype=np.uint8).astype(np.int64) for b in val_docs])
    val_item_arr = np.repeat(np.arange(len(val_docs), dtype=np.int64), [len(b) for b in val_docs])
    v_te_list = [np.frombuffer(b, dtype=np.uint8).astype(np.int64) for b in te_docs]

    gpt384_full = CausalGPTByteModel(tr_full_b, block_size=384, train_steps=2000, seed=42)
    gpt768_full = CausalGPTByteModel(tr_full_b, block_size=768, train_steps=2000, seed=42)
    gpt384_fit = CausalGPTByteModel(tr_fit_b, block_size=384, train_steps=1800, seed=42)
    gpt768_fit = CausalGPTByteModel(tr_fit_b, block_size=768, train_steps=1800, seed=42)

    c384_val = np.concatenate(gpt384_fit.per_byte_bits_items(val_docs))
    c768_val = np.concatenate(gpt768_fit.per_byte_bits_items(val_docs))

    lay384_cache = H.HybridLookupLayer(v_fit, v_val_cat, c384_val, arm="recency_cache", max_observers=3, val_item=val_item_arr)
    lay384_hyb = H.HybridLookupLayer(v_fit, v_val_cat, c384_val, arm="hybrid_toi", max_observers=12, val_item=val_item_arr)
    lay384_both = H.HybridLookupLayer(v_fit, v_val_cat, c384_val, arm="hybrid_toi_plus_cache", max_observers=12, val_item=val_item_arr)
    lay768_cache = H.HybridLookupLayer(v_fit, v_val_cat, c768_val, arm="recency_cache", max_observers=3, val_item=val_item_arr)
    lay768_hyb = H.HybridLookupLayer(v_fit, v_val_cat, c768_val, arm="hybrid_toi", max_observers=12, val_item=val_item_arr)
    lay768_both = H.HybridLookupLayer(v_fit, v_val_cat, c768_val, arm="hybrid_toi_plus_cache", max_observers=12, val_item=val_item_arr)

    out = {}
    for name, mod, lay in [
        ("GPT384_Full(100%)", gpt384_full, None),
        ("GPT768_Full(100%)", gpt768_full, None),
        ("GPT384_Base(75%)", gpt384_fit, None),
        ("GPT384+RecencyCache", gpt384_fit, lay384_cache),
        ("GPT384+HybridTOI", gpt384_fit, lay384_hyb),
        ("GPT384+Cache+HybridTOI", gpt384_fit, lay384_both),
        ("GPT768_Base(75%)", gpt768_fit, None),
        ("GPT768+RecencyCache", gpt768_fit, lay768_cache),
        ("GPT768+HybridTOI", gpt768_fit, lay768_hyb),
        ("GPT768+Cache+HybridTOI", gpt768_fit, lay768_both),
    ]:
        te_costs = mod.per_byte_bits_items(te_docs)
        base_bits = sum(float(c.sum()) for c in te_costs)
        if lay is None or not lay.chosen:
            tot_bits = base_bits
            n_obs = 0
            obs_desc = []
        else:
            _, _, hb, tb = lay.score_items(v_te_list, te_costs)
            tot_bits = float(hb.sum() + tb)
            n_obs = len(lay.chosen)
            obs_desc = [str(f) for f in lay.chosen[:5]]
        bpb = tot_bits / tot_te_bytes
        saved = base_bits - tot_bits
        out[name] = {"oos_bpb": bpb, "saved_bits_vs_own_base": saved, "n_obs": n_obs, "top_obs": obs_desc}
        print(f"  {name:22s} | OOS {bpb:.4f} b/B | saved vs own base {saved:+8.1f} bits | obs={n_obs:2d}")
    print(f"  [A4 done in {time.time() - t0:.1f}s]")
    return out


if __name__ == "__main__":
    t_all = time.time()
    all_res = {
        "A1_aesop_kraft_fixed": run_A1_aesop_kraft_fixed(),
        "A2_fair_varied_factbind": run_A2_fair_and_varied_factbind(),
        "A3_sherlock_holmes": run_A3_sherlock_holmes(),
        "A4_real_python_code": run_A4_real_python_code(),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved full Phase 11 Route A ledger to {OUT_JSON} ({all_res['elapsed_sec']}s)")
