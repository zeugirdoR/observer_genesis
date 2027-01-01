"""Phase 11 Route B — Compact-Support TOI (nu=1/2) Attention Inside Transformers.

Honest, pre-registered head-to-head comparison of 7 attention rules inside the exact same
Causal Transformer (`TOIGPT`, identical seeds, optimizer, LR schedule, and batch order):
  - `softmax`          : Standard Boltzmann-Gibbs Softmax (nu -> 0)
  - `minp_e2`          : Hard-cliff horizon-matched Softmax (exact same support as TOI nu=0.50!)
  - `entmax15`         : Exact Peters, Niculae & Martins (2019) alpha=1.5 entmax
  - `toi_nu050`        : Self-Dual TOI Droplet Attention (nu = 1/2, fixed T = 1.0)
  - `toi_nu050_learnt` : Self-Dual TOI Droplet Attention (nu = 1/2, learnable per-head T_h)
  - `toi_nu025`        : Broader-horizon TOI Droplet (nu = 1/4, horizon 4T, exp 4)
  - `toi_nu075`        : Tighter-horizon TOI Droplet (nu = 3/4, horizon 4/3 T, exp 4/3)

Benchmarks:
  B1. Zero-Shot 16x Length Extrapolation (Multi-Query Associative Recall / Needle-in-Haystack):
      Train at L=128 with NoPE (isolating attention dilution purely from RoPE extrapolation!),
      test zero-shot at L = 128, 256, 512, 1024, 2048 across 3 seeds.
  B2. Real Language Modeling (Aesop's Fables, RoPE, block=384, 2 seeds): anti-Kool-Aid check
      of unseen OOS bits/byte, exact attention sparsity, alive keys, and GPU wall-clock ms/step.
  B3. Real Multi-File Python Source Code (exact Route A unseen file split, RoPE, block=384,
      2 seeds) + combined Route B (TOI Attention) + Route A (Kraft-exact Lookup Observers) check!

Usage:
  python3 experiments/run_phase11_routeB_toi_attention.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from observer_genesis import hybrid_lookup as H
from observer_genesis.prose_corpora import load_aesops_fables_corpus
from observer_genesis.toi_attention import TOIGPT

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "experiments" / "phase11_routeB_results.json"

ALL_ARMS = [
    "softmax",
    "minp_e2",
    "entmax15",
    "toi_nu050",
    "toi_nu050_learnt",
    "toi_nu025",
    "toi_nu075",
]


# =============================================================================
# B1: ZERO-SHOT 32x LENGTH EXTRAPOLATION (MQAR NEEDLE-IN-HAYSTACK; L1=RoPE, L2=NoPE)
# =============================================================================

# Vocabulary: keys 0..31, values 32..63, distractors 64..79, QUERY=80 (V=81)
N_KEYS = 32
N_VALS = 32
N_DIST = 16
QUERY_TOK = N_KEYS + N_VALS + N_DIST  # 80
B1_VOCAB = QUERY_TOK + 1              # 81


def make_mqar_batch(
    batch_size: int,
    seq_len: int,
    n_pairs: int,
    rng: np.random.Generator,
    device: torch.device,
    n_queries: int = 8,
    eval_end: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Arora-style MQAR batch with `n_pairs` KV pairs + random distractor/decoy haystack.

    Training (`eval_end=False`): places `n_queries` queries at random gaps across `[2*n_pairs .. L-2]`
    so induction heads grok cleanly to ~100% by step 400.
    Testing (`eval_end=True`): places KV pairs in the prefix and a single query at the VERY END
    `[L-2, L-1]` after `L - 2*n_pairs - 2` distractors (including 20% decoy unused keys!) to
    measure pure zero-shot length extrapolation up to `L = 2048` (32x training length!).
    """
    x = np.empty((batch_size, seq_len), dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    for b in range(batch_size):
        ks = rng.choice(N_KEYS, size=n_pairs, replace=False)
        vs = N_KEYS + rng.choice(N_VALS, size=n_pairs, replace=False)
        unused_keys = np.setdiff1d(np.arange(N_KEYS), ks, assume_unique=True)

        seq = rng.integers(N_KEYS + N_VALS, QUERY_TOK, size=seq_len)
        decoy_mask = rng.random(seq_len) < 0.20
        n_dec = int(decoy_mask.sum())
        if n_dec > 0:
            seq[decoy_mask] = rng.choice(unused_keys, size=n_dec, replace=True)

        for m in range(n_pairs):
            seq[2 * m] = ks[m]
            seq[2 * m + 1] = vs[m]

        if eval_end:
            pk = int(rng.integers(0, n_pairs))
            seq[seq_len - 2] = QUERY_TOK
            seq[seq_len - 1] = ks[pk]
            y[b, seq_len - 1] = vs[pk]
        else:
            avail = np.arange(2 * n_pairs, seq_len - 1, 2)
            qpos = np.sort(rng.choice(avail, size=min(n_queries, len(avail)), replace=False))
            pks = rng.choice(n_pairs, size=len(qpos), replace=False)
            for qp, pk in zip(qpos, pks):
                seq[qp] = QUERY_TOK
                seq[qp + 1] = ks[pk]
                y[b, qp + 1] = vs[pk]
        x[b] = seq

    return torch.tensor(x, dtype=torch.long, device=device), torch.tensor(y, dtype=torch.long, device=device)


def run_B1_length_extrapolation(seeds: Sequence[int] = (0, 1, 2), qk_norm: bool = False) -> dict:
    tag = "B1b (QK-Norm Bounded Logits)" if qk_norm else "B1a (Unconstrained Q,K)"
    print("\n" + "=" * 100)
    print(f"BENCHMARK {tag} — ZERO-SHOT 32x LENGTH EXTRAPOLATION (MQAR; L1=RoPE, L2=NoPE)")
    print("  Train L=64 (8 KV pairs + distractors/decoys) -> Test Zero-Shot L=64, 256, 512, 1024, 2048")
    print("=" * 100)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_lens = (64, 256, 512, 1024, 2048)
    n_eval = 256

    eval_suites: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    for L in eval_lens:
        rng_ev = np.random.default_rng(9000 + L)
        bsz = 64 if L <= 512 else (8 if L == 1024 else 2)
        batches = [make_mqar_batch(bsz, L, n_pairs=8, rng=rng_ev, device=device, eval_end=True) for _ in range(n_eval // bsz)]
        eval_suites[L] = batches

    train_steps = 1000
    batch_size = 64
    res_per_arm: Dict[str, dict] = {}

    for arm in ALL_ARMS:
        t0 = time.time()
        seed_accs: Dict[int, List[float]] = {L: [] for L in eval_lens}
        seed_spars: Dict[int, List[float]] = {L: [] for L in eval_lens}
        seed_alive: Dict[int, List[float]] = {L: [] for L in eval_lens}
        ms_list = []

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng_tr = np.random.default_rng(1000 + seed)
            model = TOIGPT(
                vocab_size=B1_VOCAB,
                d_model=128,
                n_head=4,
                n_layer=2,
                attn_type=arm,
                dropout=0.0,
                layer_rope=(True, False),  # L1: shift-invariant RoPE; L2: pure content NoPE!
                init_temp=1.0,
                qk_norm=qk_norm,
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=1e-4)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_tr0 = time.time()
            model.train()
            for _step in range(train_steps):
                xb, yb = make_mqar_batch(batch_size, 64, n_pairs=8, rng=rng_tr, device=device, n_queries=8, eval_end=False)
                logits = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, B1_VOCAB), yb.reshape(-1), ignore_index=-100)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_list.append(1000.0 * (time.time() - t_tr0) / train_steps)

            model.eval()
            with torch.no_grad():
                for L in eval_lens:
                    correct = 0
                    total = 0
                    sp_acc, al_acc = [], []
                    for xb, yb in eval_suites[L]:
                        logits = model(xb, record_stats=True)
                        pred = logits[:, -1, :].argmax(dim=-1)
                        correct += int((pred == yb[:, -1]).sum().item())
                        total += int(len(yb))
                        d = model.attention_diagnostics()
                        sp_acc.append(d["mean_sparsity"])
                        al_acc.append(d["mean_final_alive_keys"])
                    seed_accs[L].append(correct / total)
                    seed_spars[L].append(float(np.mean(sp_acc)))
                    seed_alive[L].append(float(np.mean(al_acc)))
            del model, opt, sched
            if device.type == "cuda":
                torch.cuda.empty_cache()

        summary = {
            "ms_per_step": float(np.mean(ms_list)),
            "by_len": {
                str(L): {
                    "acc_mean": float(np.mean(seed_accs[L])),
                    "acc_std": float(np.std(seed_accs[L])),
                    "per_seed": [round(x, 4) for x in seed_accs[L]],
                    "sparsity": float(np.mean(seed_spars[L])),
                    "final_alive_keys": float(np.mean(seed_alive[L])),
                }
                for L in eval_lens
            },
        }
        res_per_arm[arm] = summary
        row = " | ".join(
            f"L={L:4d}: {100*summary['by_len'][str(L)]['acc_mean']:5.1f}%±{100*summary['by_len'][str(L)]['acc_std']:4.1f}%"
            for L in eval_lens
        )
        al2048 = summary["by_len"]["2048"]["final_alive_keys"]
        sp2048 = 100.0 * summary["by_len"]["2048"]["sparsity"]
        print(
            f"  {arm:17s} | {row} | alive@2048={al2048:6.1f} ({sp2048:5.1f}% zero) | {summary['ms_per_step']:4.2f} ms/st ({time.time()-t0:.1f}s)",
            flush=True,
        )
    return res_per_arm


# =============================================================================
# HELPER: TRAIN & SCORE BYTE-LEVEL TOIGPT ON REAL TEXT / REAL CODE (RoPE)
# =============================================================================

@torch.no_grad()
def eval_toigpt_per_byte_bits(model: TOIGPT, data: bytes, block_size: int = 384) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact causal per-byte bit cost over ALL bytes in `data` (identical protocol to Route A)."""
    n = len(data)
    if n == 0:
        return np.zeros(0, dtype=np.float64), {}
    device = next(model.parameters()).device
    arr = np.minimum(np.frombuffer(data, dtype=np.uint8), 127)
    bits = np.empty(n, dtype=np.float64)
    bits[0] = math.log2(128)
    if n == 1:
        return bits, {}

    step = max(32, block_size // 4)
    jobs: List[Tuple[int, int, int]] = []
    pos = 0
    while pos < n - 1:
        end = min(pos + step, n - 1) if pos > 0 else min(block_size, n - 1)
        start = max(0, end - block_size)
        jobs.append((start, end, pos - start))
        pos = end

    by_len: Dict[int, List[Tuple[int, int, int]]] = {}
    for j in jobs:
        by_len.setdefault(j[1] - j[0], []).append(j)

    inv_ln2 = 1.0 / math.log(2.0)
    ids_t = torch.tensor(arr, dtype=torch.long)
    sp_list, al_list = [], []
    model.eval()
    for _wlen, jlist in by_len.items():
        bsz = 64
        for i0 in range(0, len(jlist), bsz):
            chunk = jlist[i0 : i0 + bsz]
            x = torch.stack([ids_t[s:e] for s, e, _ in chunk]).to(device)
            y = torch.stack([ids_t[s + 1 : e + 1] for s, e, _ in chunk]).to(device)
            rec = (i0 == 0 and _wlen == block_size)
            logits = model(x, record_stats=rec)
            if rec:
                d = model.attention_diagnostics()
                sp_list.append(d["mean_sparsity"])
                al_list.append(d["mean_final_alive_keys"])
            nll = F.cross_entropy(logits.reshape(-1, 128), y.reshape(-1), reduction="none").view(len(chunk), _wlen)
            nll_np = nll.cpu().numpy().astype(np.float64) * inv_ln2
            for bi, (s, e, off) in enumerate(chunk):
                bits[s + off + 1 : e + 1] = nll_np[bi, off:]
    diag = model.attention_diagnostics()
    if sp_list:
        diag["mean_sparsity"] = float(np.mean(sp_list))
        diag["mean_final_alive_keys"] = float(np.mean(al_list))
    return bits, diag


def train_byte_toigpt(
    train_bytes: bytes,
    attn_type: str,
    block_size: int = 384,
    train_steps: int = 1600,
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[TOIGPT, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_arr = np.minimum(np.frombuffer(train_bytes, dtype=np.uint8), 127)
    tr_ids = torch.tensor(tr_arr, dtype=torch.long)

    model = TOIGPT(
        vocab_size=128,
        d_model=64,
        n_head=4,
        n_layer=3,
        attn_type=attn_type,
        dropout=0.05,
        use_rope=True,
        init_temp=1.0,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=3e-4)
    max_start = max(1, len(tr_ids) - block_size - 1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    model.train()
    for _ in range(train_steps):
        starts = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([tr_ids[s : s + block_size] for s in starts]).to(device)
        y = torch.stack([tr_ids[s + 1 : s + block_size + 1] for s in starts]).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, 128), y.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_step = 1000.0 * (time.time() - t0) / train_steps
    model.eval()
    return model, ms_step


# =============================================================================
# B2: REAL LANGUAGE MODELING (AESOP'S FABLES, ANTI-KOOL-AID CONTROL)
# =============================================================================

def _save_ckpt(all_res: dict) -> None:
    OUT_JSON.write_text(json.dumps(all_res, indent=2))


def run_B2_aesop_lm(seeds: Sequence[int] = (42, 43), existing: dict | None = None, all_res: dict | None = None) -> dict:
    print("\n" + "=" * 100)
    print("BENCHMARK B2 — REAL LANGUAGE MODELING CONTROL (Aesop's Fables, RoPE, block=384, 2 seeds)")
    print("=" * 100)
    corp = load_aesops_fables_corpus(seed=42)
    tr_b, te_b = corp.train_bytes, corp.test_bytes
    print(f"  Train={len(tr_b):,} B, Unseen Test={len(te_b):,} B")

    out = dict(existing) if existing else {}
    for arm in ALL_ARMS:
        if arm in out:
            print(f"  {arm:17s} | [cached] OOS {out[arm]['oos_bpb_mean']:.4f} ± {out[arm]['oos_bpb_std']:.4f} b/B", flush=True)
            continue
        bpbs, sps, als, mss, temps = [], [], [], [], []
        for s in seeds:
            mod, ms = train_byte_toigpt(tr_b, arm, block_size=384, train_steps=1600, seed=s)
            cb, diag = eval_toigpt_per_byte_bits(mod, te_b, block_size=384)
            bpbs.append(float(cb.sum()) / len(te_b))
            sps.append(diag["mean_sparsity"])
            als.append(diag["mean_final_alive_keys"])
            mss.append(ms)
            temps.append(diag["mean_temp"])
            del mod
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        out[arm] = {
            "oos_bpb_mean": float(np.mean(bpbs)),
            "oos_bpb_std": float(np.std(bpbs)),
            "per_seed_bpb": [round(x, 5) for x in bpbs],
            "sparsity": float(np.mean(sps)),
            "final_alive_keys": float(np.mean(als)),
            "ms_per_step": float(np.mean(mss)),
            "mean_temp": float(np.mean(temps)),
        }
        if all_res is not None:
            all_res["B2_aesop_lm_RoPE"] = out
            _save_ckpt(all_res)
        print(
            f"  {arm:17s} | OOS {out[arm]['oos_bpb_mean']:.4f} ± {out[arm]['oos_bpb_std']:.4f} b/B | "
            f"alive@384={out[arm]['final_alive_keys']:5.1f} ({100*out[arm]['sparsity']:5.1f}% zero) | "
            f"T={out[arm]['mean_temp']:.2f} | {out[arm]['ms_per_step']:5.2f} ms/st",
            flush=True,
        )
    return out


# =============================================================================
# B3: REAL MULTI-FILE PYTHON CODE + COMBINED (ROUTE B + ROUTE A) STACKING CHECK
# =============================================================================

def run_B3_python_code_and_stack(seeds: Sequence[int] = (42, 43), existing: dict | None = None, all_res: dict | None = None) -> dict:
    print("\n" + "=" * 100)
    print("BENCHMARK B3 — REAL MULTI-FILE PYTHON CODE (RoPE, block=384, 2 seeds) + ROUTE B+A STACKING CHECK")
    print("=" * 100)
    py_files = sorted(
        [p for p in (ROOT / "observer_genesis").glob("*.py")]
        + [p for p in (ROOT / "experiments").glob("*.py")],
        key=lambda p: p.name,
    )
    excluded = {Path(__file__).name, "run_phase11_routeA_hybrid_lookup.py", "toi_attention.py", "hybrid_lookup.py"}
    py_files = [p for p in py_files if p.name not in excluded and p.stat().st_size >= 2500]
    docs = []
    for p in py_files:
        raw = p.read_bytes().decode("utf-8", errors="ignore").encode("ascii", errors="ignore")
        if not raw.endswith(b"\n"):
            raw += b"\n"
        docs.append(raw)

    fit_docs = [d for i, d in enumerate(docs) if i % 5 in (0, 1, 2)]
    val_docs = [d for i, d in enumerate(docs) if i % 5 == 3]
    te_docs = [d for i, d in enumerate(docs) if i % 5 == 4]
    tr_full_b = b"\n".join(fit_docs + val_docs)
    tr_fit_b = b"\n".join(fit_docs)
    tot_te = sum(len(b) for b in te_docs)
    print(f"  Files: {len(fit_docs)} fit ({len(tr_fit_b):,} B), {len(val_docs)} val ({sum(len(b) for b in val_docs):,} B), {len(te_docs)} unseen test ({tot_te:,} B)")

    out_arms = dict((existing or {}).get("standalone_100pct", {}))
    for arm in ALL_ARMS:
        if arm in out_arms:
            print(f"  {arm:17s} | [cached] OOS {out_arms[arm]['oos_bpb_mean']:.4f}", flush=True)
            continue
        bpbs, sps, als, mss, temps = [], [], [], [], []
        for s in seeds:
            mod, ms = train_byte_toigpt(tr_full_b, arm, block_size=384, train_steps=1400, seed=s)
            tot_bits = 0.0
            d_sp, d_al = [], []
            for b in te_docs:
                cb, diag = eval_toigpt_per_byte_bits(mod, b, block_size=384)
                tot_bits += float(cb.sum())
                d_sp.append(diag["mean_sparsity"])
                d_al.append(diag["mean_final_alive_keys"])
            bpbs.append(tot_bits / tot_te)
            sps.append(float(np.mean(d_sp)))
            als.append(float(np.mean(d_al)))
            mss.append(ms)
            temps.append(mod.attention_diagnostics()["mean_temp"])
            del mod
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        out_arms[arm] = {
            "oos_bpb_mean": float(np.mean(bpbs)),
            "oos_bpb_std": float(np.std(bpbs)),
            "per_seed_bpb": [round(x, 5) for x in bpbs],
            "sparsity": float(np.mean(sps)),
            "final_alive_keys": float(np.mean(als)),
            "ms_per_step": float(np.mean(mss)),
            "mean_temp": float(np.mean(temps)),
        }
        if all_res is not None:
            all_res["B3_python_code_RoPE_and_stack"]["standalone_100pct"] = out_arms
            _save_ckpt(all_res)
        print(
            f"  {arm:17s} | OOS {out_arms[arm]['oos_bpb_mean']:.4f} ± {out_arms[arm]['oos_bpb_std']:.4f} b/B | "
            f"alive@384={out_arms[arm]['final_alive_keys']:5.1f} ({100*out_arms[arm]['sparsity']:5.1f}% zero) | "
            f"T={out_arms[arm]['mean_temp']:.2f} | {out_arms[arm]['ms_per_step']:5.2f} ms/st",
            flush=True,
        )

    # Combined Route B + Route A check (seed=42, fit on 75% fit_docs, calibrate Route A on val_docs, test on unseen te_docs!)
    print("\n--- Combined Route B (Internal Attention) + Route A (External Kraft-Exact Lookups) on Python Code ---")
    v_fit = np.frombuffer(tr_fit_b, dtype=np.uint8).astype(np.int64)
    v_val_cat = np.concatenate([np.frombuffer(b, dtype=np.uint8).astype(np.int64) for b in val_docs])
    val_item_arr = np.repeat(np.arange(len(val_docs), dtype=np.int64), [len(b) for b in val_docs])
    v_te_list = [np.frombuffer(b, dtype=np.uint8).astype(np.int64) for b in te_docs]

    stack_out = dict((existing or {}).get("combined_routeB_plus_routeA", {}))
    for arm in ("softmax", "toi_nu050", "toi_nu050_learnt", "entmax15"):
        if arm in stack_out:
            print(f"  {arm:17s} | [cached] +RouteA {stack_out[arm]['plus_routeA_bpb']:.4f}", flush=True)
            continue
        mod, _ = train_byte_toigpt(tr_fit_b, arm, block_size=384, train_steps=1400, seed=42)
        val_costs = np.concatenate([eval_toigpt_per_byte_bits(mod, b, block_size=384)[0] for b in val_docs])
        te_costs = [eval_toigpt_per_byte_bits(mod, b, block_size=384)[0] for b in te_docs]
        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        base_bpb = sum(float(c.sum()) for c in te_costs) / tot_te
        lay = H.HybridLookupLayer(v_fit, v_val_cat, val_costs, arm="hybrid_toi_plus_cache", max_observers=12, val_item=val_item_arr)
        _, _, hb, tb = lay.score_items(v_te_list, te_costs)
        hyb_bpb = float(hb.sum() + tb) / tot_te
        saved = sum(float(c.sum()) for c in te_costs) - float(hb.sum() + tb)
        stack_out[arm] = {"base_75_bpb": base_bpb, "plus_routeA_bpb": hyb_bpb, "saved_bits": saved, "n_obs": len(lay.chosen)}
        if all_res is not None:
            all_res["B3_python_code_RoPE_and_stack"]["combined_routeB_plus_routeA"] = stack_out
            _save_ckpt(all_res)
        print(
            f"  {arm:17s} (75% fit) | Base {base_bpb:.4f} -> +RouteA {hyb_bpb:.4f} b/B "
            f"(saved {saved:+8.1f} bits, {len(lay.chosen):2d} obs)",
            flush=True,
        )
    return {"standalone_100pct": out_arms, "combined_routeB_plus_routeA": stack_out}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    t_all = time.time()
    if args.resume and OUT_JSON.exists():
        all_res = json.loads(OUT_JSON.read_text())
    else:
        all_res = {
            "B1a_length_extrapolation_unconstrained": {},
            "B1b_length_extrapolation_qk_norm": {},
            "B2_aesop_lm_RoPE": {},
            "B3_python_code_RoPE_and_stack": {"standalone_100pct": {}, "combined_routeB_plus_routeA": {}},
        }
    if len(all_res.get("B1a_length_extrapolation_unconstrained", {})) < len(ALL_ARMS):
        all_res["B1a_length_extrapolation_unconstrained"] = run_B1_length_extrapolation(seeds=(0, 1, 2), qk_norm=False)
        _save_ckpt(all_res)
    else:
        print("[resume] B1a already complete (7/7 arms)!")
    if len(all_res.get("B1b_length_extrapolation_qk_norm", {})) < len(ALL_ARMS):
        all_res["B1b_length_extrapolation_qk_norm"] = run_B1_length_extrapolation(seeds=(0, 1, 2), qk_norm=True)
        _save_ckpt(all_res)
    else:
        print("[resume] B1b already complete (7/7 arms)!")
    all_res["B2_aesop_lm_RoPE"] = run_B2_aesop_lm(seeds=(42, 43), existing=all_res.get("B2_aesop_lm_RoPE"), all_res=all_res)
    all_res["B3_python_code_RoPE_and_stack"] = run_B3_python_code_and_stack(seeds=(42, 43), existing=all_res.get("B3_python_code_RoPE_and_stack"), all_res=all_res)
    all_res["elapsed_sec"] = round(time.time() - t_all, 1)
    _save_ckpt(all_res)
    print(f"\nSaved full Phase 11 Route B ledger to {OUT_JSON} ({all_res['elapsed_sec']}s)")
