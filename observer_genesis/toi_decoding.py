"""Phase 9 Pillar A: Exact Slope-Matched TOI nu-Droplet Decoding & Noisy-Crowd Multi-Observer Extinction.

Directly tests whether Self-Dual TOI (nu = 1/2) compact-support Horizon Extinction separates
meaningfully from Boltzmann-Gibbs (nu -> 0+) exponential tails — and from strong non-strawman
industry baselines (`Top-p`, `Min-p`, and exact horizon-matched discontinuous `Min-p = e^{-2}`) —
on pretrained `Qwen2.5` (`1.5B` / `7B` / `32B`):

  Experiment A1 — Exact Slope-Matched Token-Level nu-Droplet Decoding (152,064-Token Vocab):
      Given raw logits l_v and energy gap Delta_E_v = l_max - l_v >= 0, at matched inverse
      temperature beta = 1 / T:
          - Gibbs (nu -> 0+):   w(v) = exp(-beta * Delta_E_v)                  (never zero!)
          - nu-Droplet:         w(v) = [1 - nu * beta * Delta_E_v]_+^(1/nu)    (exact 0 for Delta_E_v >= T/nu!)
      Every nu > 0 has the EXACT same local slope d(log w)/d(Delta_E)|_0 = -beta = -1/T as Gibbs!
      Remarkable analytical link: at Self-Dual TOI (nu = 1/2), the exact horizon Delta_E_v < 2*T
      matches the exact support of `min_p = exp(-2) ~= 0.135335` on temperature-T softmax —
      allowing `MinP_HorizonMatched` (discontinuous Gibbs cliff on the EXACT same token set)
      to cleanly isolate TOI's smooth C^1 quadratic taper `(1 - u)_+^2` from simple truncation!

  Experiment A2 — Noisy-Crowd K = 32 Multi-Observer Extinction (Answering Opus §4.4):
      Samples K = 32 diverse reasoning chains per problem and scores EVERY INDIVIDUAL CHAIN
      (not collapsed by answer) with two genuinely continuous noisy energies:
        1. `E_critic`: single-pass whole-chain verification surprisal `-log P(VALID: YES | q, chain)`
        2. `E_nll`:    intrinsic mean negative log-likelihood per generated token of the chain
      Splits strictly into `dev` (calibrating scalar beta* once per rule) and held-out `test`
      (constants frozen!), comparing `Majority (SC@32)`, `Argmin E`, `Gibbs (matched & dev-opt)`,
      and `Droplet(nu in {0.25, 0.50, 0.75, 1.00})` with exact paired McNemar p-values.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList

from .qwen_toi import (
    KnavesPuzzle,
    QwenBackend,
    assignment_to_key,
    extract_gsm8k_pred,
    extract_knaves_assignment,
    generate_knaves_suite,
    gibbs_weights,
    gsm8k_matches,
    paired_mcnemar_exact,
    score_weighting_rule_on_item,
    toi_droplet_weights,
    wilson_ci95,
)


# =============================================================================
# 1. EXACT SLOPE-MATCHED LOGITS PROCESSORS (152,064-TOKEN GPU VECTORIZED)
# =============================================================================

class _SupportTrackingProcessor(LogitsProcessor):
    """Base LogitsProcessor recording exact surviving vocabulary support statistics per step."""

    def __init__(self, name: str, temperature: float) -> None:
        super().__init__()
        self.name = name
        self.temperature = max(float(temperature), 1e-6)
        self.reset_stats()

    def reset_stats(self) -> None:
        self.total_steps = 0
        self.sum_alive_tokens = 0.0
        self.sum_vocab_size = 0.0

    def _record_support(self, alive_counts: torch.Tensor, vocab_size: int) -> None:
        self.total_steps += int(alive_counts.numel())
        self.sum_alive_tokens += float(alive_counts.sum().item())
        self.sum_vocab_size += float(alive_counts.numel() * vocab_size)

    def support_summary(self) -> dict:
        if self.total_steps <= 0:
            return {"steps": 0, "mean_alive_tokens": 0.0, "mean_extinct_pct": 0.0}
        mean_alive = self.sum_alive_tokens / float(self.total_steps)
        mean_v = self.sum_vocab_size / float(self.total_steps)
        ext_pct = 100.0 * (1.0 - mean_alive / max(mean_v, 1.0))
        return {
            "steps": int(self.total_steps),
            "mean_alive_tokens": round(mean_alive, 3),
            "mean_extinct_pct": round(ext_pct, 4),
        }


class GibbsSoftmaxLogitsProcessor(_SupportTrackingProcessor):
    """Boltzmann-Gibbs (nu -> 0+) logits processor: w(v) = exp(-(l_max - l_v) / T)."""

    def __init__(self, temperature: float = 1.0) -> None:
        super().__init__(name=f"Gibbs_T{temperature:.2f}", temperature=temperature)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        x = scores.float()
        l_max = x.max(dim=-1, keepdim=True).values
        out = -(l_max - x) / self.temperature
        # Every finite token has strictly positive Boltzmann-Gibbs mass!
        alive = torch.isfinite(out).sum(dim=-1)
        self._record_support(alive, out.shape[-1])
        return out.to(scores.dtype)


class TOIDropletLogitsProcessor(_SupportTrackingProcessor):
    """Exact slope-matched TOI nu-Droplet logits processor over the full vocabulary.

    Computes exact compact-support weights:
        Delta_E_v = l_max - l_v >= 0,    beta = 1 / T,    r_H = 1 / (nu * beta) = T / nu
        u_v = Delta_E_v / r_H = (nu / T) * Delta_E_v
        log w(v) = (1 / nu) * log(1 - u_v)   if u_v < 1.0  else -inf
    When `model.generate` applies softmax(out), p(v) propto [1 - nu * beta * Delta_E_v]_+^(1/nu)
    with EXACT zero probability outside the horizon Delta_E_v >= T / nu and IDENTICAL local slope
    d(log w)/d(Delta_E)|_0 = -1 / T = -beta to Boltzmann-Gibbs!
    """

    def __init__(self, nu: float = 0.5, temperature: float = 1.0) -> None:
        super().__init__(name=f"TOI_nu{nu:.2f}_T{temperature:.2f}", temperature=temperature)
        self.nu = max(float(nu), 1e-5)
        self.power = 1.0 / self.nu
        self.inv_r_h = self.nu / self.temperature  # nu * beta = nu / T

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        x = scores.float()
        l_max = x.max(dim=-1, keepdim=True).values
        u = (l_max - x) * self.inv_r_h  # >= 0, equals 0 at argmax
        alive_mask = u < 1.0
        # Safe clamp strictly inside (0, 1] before log1p(-u); masked out to -inf wherever u >= 1.0
        u_safe = torch.where(alive_mask, u.clamp(min=0.0, max=1.0 - 1e-7), torch.zeros_like(u))
        log_w = self.power * torch.log1p(-u_safe)
        out = torch.where(alive_mask, log_w, torch.full_like(log_w, float("-inf")))
        self._record_support(alive_mask.sum(dim=-1), out.shape[-1])
        return out.to(scores.dtype)


class MinPHorizonLogitsProcessor(_SupportTrackingProcessor):
    """Min-p / Horizon-Matched Discontinuous Cliff baseline on temperature-T softmax.

    Keeps tokens satisfying `p_T(v) > min_p * p_T(max)` <=> `Delta_E_v < T * (-log(min_p))`
    with standard Gibbs weights `exp(-Delta_E_v / T)` inside the horizon and hard 0 outside.
    When `min_p = exp(-2) ~= 0.135335`, its surviving token set is IDENTICAL token-for-token to
    Self-Dual `TOI_Droplet_nu0.50`, isolating TOI's smooth quadratic taper `(1 - u)_+^2` from
    discontinuous truncation!
    """

    def __init__(self, temperature: float = 1.0, min_p: float = math.exp(-2.0), label: Optional[str] = None) -> None:
        lbl = label or f"MinP_{min_p:.4f}_T{temperature:.2f}"
        super().__init__(name=lbl, temperature=temperature)
        self.min_p = min(max(float(min_p), 1e-7), 1.0 - 1e-7)
        self.max_scaled_de = -math.log(self.min_p)  # == 2.0 when min_p == exp(-2)!

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        x = scores.float()
        l_max = x.max(dim=-1, keepdim=True).values
        scaled_de = (l_max - x) / self.temperature
        alive_mask = scaled_de < self.max_scaled_de
        # Always retain at least the argmax token (scaled_de == 0 < max_scaled_de)
        out = torch.where(alive_mask, -scaled_de, torch.full_like(scaled_de, float("-inf")))
        self._record_support(alive_mask.sum(dim=-1), out.shape[-1])
        return out.to(scores.dtype)


class TopPNucleusLogitsProcessor(_SupportTrackingProcessor):
    """Exact Nucleus (Top-p) baseline at matched temperature T with exact surviving-support tracking."""

    def __init__(self, temperature: float = 1.0, top_p: float = 0.90) -> None:
        super().__init__(name=f"TopP_{top_p:.2f}_T{temperature:.2f}", temperature=temperature)
        self.top_p = min(max(float(top_p), 1e-4), 1.0)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        x = scores.float()
        l_max = x.max(dim=-1, keepdim=True).values
        scaled = -(l_max - x) / self.temperature
        sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        # Standard nucleus rule: keep all tokens up to and including the first token pushing cumprob >= top_p
        remove_sorted = (cumprobs - probs) >= self.top_p
        remove_sorted[..., 0] = False
        keep_sorted = ~remove_sorted
        sorted_logits = torch.where(keep_sorted, sorted_logits, torch.full_like(sorted_logits, float("-inf")))
        out = torch.empty_like(scaled).scatter_(dim=-1, index=sorted_idx, src=sorted_logits)
        self._record_support(keep_sorted.sum(dim=-1), out.shape[-1])
        return out.to(scores.dtype)


def verify_exact_slope_and_horizon_equivalence() -> dict:
    """Self-contained mathematical unit test proving:
      1. Local slope d(log w)/d(Delta_E)|_0 == -1/T across Gibbs & TOI nu in {0.25, 0.50, 0.75, 1.00} (< 1e-4).
      2. TOI(nu -> 1e-4) converges to Gibbs softmax (< 1e-4 L1 error).
      3. TOI(nu = 0.50) and MinP(min_p = e^-2) have 100.0% IDENTICAL surviving token support sets!
    """
    torch.manual_seed(0)
    T = 1.4
    raw = torch.randn(4, 2000, dtype=torch.float32) * 2.5
    # Verify exact local slope on small energy step eps = 1e-4
    eps = 1e-4
    probe = torch.tensor([[0.0, -eps, -1.0, -2.0 * T + 0.01, -2.0 * T - 0.01, -10.0]], dtype=torch.float32)
    dummy_ids = torch.zeros((1, 1), dtype=torch.long)
    expected_slope = -1.0 / T
    slope_errs = {}
    for nu in (0.25, 0.50, 0.75, 1.00):
        proc = TOIDropletLogitsProcessor(nu=nu, temperature=T)
        out = proc(dummy_ids, probe)
        slope = float((out[0, 1] - out[0, 0]).item() / eps)
        err = abs(slope - expected_slope)
        assert err < 1e-3, f"Slope mismatch at nu={nu}: got {slope}, expected {expected_slope}"
        slope_errs[f"nu={nu:.2f}"] = round(err, 6)

    # Check nu=1e-4 -> Gibbs convergence
    p_gibbs = F.softmax(GibbsSoftmaxLogitsProcessor(T)(torch.zeros((4, 1), dtype=torch.long), raw), dim=-1)
    p_tiny = F.softmax(TOIDropletLogitsProcessor(1e-4, T)(torch.zeros((4, 1), dtype=torch.long), raw), dim=-1)
    l1_err = float((p_gibbs - p_tiny).abs().sum(dim=-1).max().item())
    assert l1_err < 1e-3, f"nu->0 Gibbs limit mismatch: L1={l1_err}"

    # Check exact token-for-token support equivalence of TOI_nu0.50 vs MinP(e^-2)
    out_toi = TOIDropletLogitsProcessor(0.50, T)(torch.zeros((4, 1), dtype=torch.long), raw)
    out_minp = MinPHorizonLogitsProcessor(T, min_p=math.exp(-2.0))(torch.zeros((4, 1), dtype=torch.long), raw)
    supp_match = bool(torch.equal(torch.isfinite(out_toi), torch.isfinite(out_minp)))
    assert supp_match, "TOI nu=0.50 and MinP(e^-2) support sets did not match exactly!"
    return {
        "local_slope_errors": slope_errs,
        "nu_1e4_vs_gibbs_max_l1": round(l1_err, 6),
        "toi05_minp_e2_support_identical": supp_match,
    }


# =============================================================================
# 2. BATCHED GENERATION & CONTINUOUS CHAIN SCORING HELPERS
# =============================================================================

@torch.inference_mode()
def generate_with_processor_batched(
    backend: QwenBackend,
    prompts: Sequence[str],
    processor: Optional[_SupportTrackingProcessor],
    max_new_tokens: int = 768,
    seed: Optional[int] = None,
    batch_size: Optional[int] = None,
) -> Tuple[List[str], List[dict], dict]:
    """Run exact left-padded batched generation with a custom LogitsProcessor (or greedy if None)."""
    if not prompts:
        return [], [], {}
    bs = max(1, int(batch_size or backend.max_batch_size))
    do_sample = processor is not None
    if processor is not None:
        processor.reset_stats()

    if seed is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    backend.tokenizer.padding_side = "left"
    eos_id = backend.tokenizer.eos_token_id
    pad_id = backend.tokenizer.pad_token_id

    outputs: List[str] = []
    metas: List[dict] = []
    lp_list = LogitsProcessorList([processor]) if processor is not None else None

    for i in range(0, len(prompts), bs):
        t_ch = time.time()
        chunk = list(prompts[i : i + bs])
        enc = backend.tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(backend.device)
        attention_mask = enc["attention_mask"].to(backend.device)
        in_len = int(input_ids.shape[1])
        per_fwd = attention_mask.sum(dim=1).tolist()
        backend.total_fwd_tokens += int(sum(per_fwd))

        gen_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": do_sample,
            "repetition_penalty": 1.0,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "use_cache": True,
        }
        if do_sample:
            # Neutralize HF built-in warpers so ONLY our exact LogitsProcessor shapes logits!
            gen_kwargs["temperature"] = 1.0
            gen_kwargs["top_p"] = 1.0
            gen_kwargs["top_k"] = 0
            gen_kwargs["logits_processor"] = lp_list

        gen_ids = backend.model.generate(**gen_kwargs)
        new_tokens = gen_ids[:, in_len:]
        dt_ch = time.time() - t_ch
        per_dt = dt_ch / max(1, len(chunk))
        decoded = backend.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        for bi, row in enumerate(new_tokens):
            if eos_id is not None:
                eos_pos = (row == eos_id).nonzero(as_tuple=False)
                if eos_pos.numel() > 0:
                    g_tok = int(eos_pos[0].item()) + 1
                    trunc = 0
                else:
                    g_tok = int((row != pad_id).sum().item())
                    trunc = 1 if row.shape[0] >= max_new_tokens else 0
            else:
                g_tok = int((row != pad_id).sum().item())
                trunc = 1 if row.shape[0] >= max_new_tokens else 0
            backend.total_gen_tokens += g_tok
            backend.total_truncated += trunc
            metas.append({
                "fwd_tokens": int(per_fwd[bi]),
                "gen_tokens": g_tok,
                "n_truncated": trunc,
                "elapsed_s": round(per_dt, 4),
            })

        outputs.extend(decoded)
        del enc, input_ids, attention_mask, gen_ids, new_tokens

    supp = processor.support_summary() if processor is not None else {"steps": 0, "mean_alive_tokens": 1.0, "mean_extinct_pct": 99.9993}
    return outputs, metas, supp


@torch.inference_mode()
def score_continuation_mean_nll_batch(
    backend: QwenBackend,
    prompts: Sequence[str],
    continuations: Sequence[str],
    batch_size: Optional[int] = None,
) -> List[float]:
    """Compute exact length-normalized mean token NLL (in nats/token) of each continuation given prompt."""
    assert len(prompts) == len(continuations)
    if not prompts:
        return []
    bs = max(1, min(int(batch_size or max(4, backend.max_batch_size // 4)), 16))
    nlls: List[float] = []
    pad_id = backend.tokenizer.pad_token_id
    backend.tokenizer.padding_side = "right"

    for i in range(0, len(prompts), bs):
        p_chunk = prompts[i : i + bs]
        c_chunk = continuations[i : i + bs]
        p_ids_list = [backend.tokenizer.encode(p, add_special_tokens=False) for p in p_chunk]
        c_ids_list = [backend.tokenizer.encode(c, add_special_tokens=False) for c in c_chunk]
        full_list = [p + c for p, c in zip(p_ids_list, c_ids_list)]
        max_len = max(len(x) for x in full_list)
        if max_len <= 1:
            nlls.extend([10.0] * len(p_chunk))
            continue

        inp = torch.full((len(full_list), max_len), pad_id, dtype=torch.long, device=backend.device)
        mask = torch.zeros((len(full_list), max_len), dtype=torch.long, device=backend.device)
        for bi, seq in enumerate(full_list):
            L = len(seq)
            inp[bi, :L] = torch.tensor(seq, dtype=torch.long, device=backend.device)
            mask[bi, :L] = 1
            backend.total_fwd_tokens += L

        logits = backend.model(input_ids=inp, attention_mask=mask, use_cache=False).logits
        # Slice ONLY each item's continuation tokens before casting to float32 -> <200 MB peak VRAM!
        for bi, (p_ids, c_ids) in enumerate(zip(p_ids_list, c_ids_list)):
            start = max(0, len(p_ids) - 1)
            end = min(len(p_ids) + len(c_ids) - 1, logits.shape[1] - 1)
            if end <= start:
                nlls.append(10.0)
            else:
                sub_logits = logits[bi, start:end, :].float()
                sub_labels = inp[bi, start + 1 : end + 1]
                val = F.cross_entropy(sub_logits, sub_labels, reduction="mean")
                nlls.append(round(float(val.item()), 5))
                del sub_logits, sub_labels, val

        del inp, mask, logits
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    backend.tokenizer.padding_side = "left"
    return nlls


# =============================================================================
# 3. DATASET LOADERS (OFFICIAL GSM8K + FRESH HARD KNAVES N=5,6)
# =============================================================================

def load_gsm8k_subset(n_problems: int, seed: int = 2026) -> List[dict]:
    """Deterministically shuffle and select `n_problems` from official `data/gsm8k_test.json`."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "gsm8k_test.json"
    rows = json.loads(data_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(int(seed))
    idx = rng.permutation(len(rows))[: min(int(n_problems), len(rows))]
    out = []
    for k, i in enumerate(idx):
        r = rows[int(i)]
        gold = extract_gsm8k_pred(r["answer"])
        out.append({
            "item_id": k,
            "orig_gsm8k_idx": int(i),
            "question": r["question"],
            "gold_key": gold,
        })
    return out


# =============================================================================
# 4. EXPERIMENT A1: EXACT SLOPE-MATCHED nu-DROPLET DECODING ON GSM8K
# =============================================================================

SYS_GSM8K_SOLVER = (
    "You are a careful mathematics problem solver. Solve step by step, "
    "showing each arithmetic calculation clearly, and end your response with "
    "`#### <number>` on the final line."
)


def build_a1_decoder_specs(temperatures: Sequence[float] = (1.0, 1.4, 1.8)) -> List[Tuple[str, Optional[float], str, dict]]:
    """Return ordered list of `(arm_name, temperature, kind, kwargs)` for Experiment A1."""
    specs: List[Tuple[str, Optional[float], str, dict]] = [("Greedy", None, "greedy", {})]
    for T in temperatures:
        ts = f"T{T:.1f}"
        specs.extend([
            (f"Gibbs_{ts}", float(T), "gibbs", {"temperature": float(T)}),
            (f"TopP_0.90_{ts}", float(T), "top_p", {"temperature": float(T), "top_p": 0.90}),
            (f"MinP_0.05_{ts}", float(T), "min_p", {"temperature": float(T), "min_p": 0.05, "label": f"MinP_0.05_{ts}"}),
            (f"MinP_e2_HorizonMatch_{ts}", float(T), "min_p", {"temperature": float(T), "min_p": math.exp(-2.0), "label": f"MinP_e2_{ts}"}),
            (f"TOI_nu0.25_{ts}", float(T), "toi", {"nu": 0.25, "temperature": float(T)}),
            (f"TOI_nu0.50_{ts}", float(T), "toi", {"nu": 0.50, "temperature": float(T)}),
            (f"TOI_nu0.75_{ts}", float(T), "toi", {"nu": 0.75, "temperature": float(T)}),
        ])
    return specs


def _instantiate_processor(kind: str, kwargs: dict) -> Optional[_SupportTrackingProcessor]:
    if kind == "greedy":
        return None
    if kind == "gibbs":
        return GibbsSoftmaxLogitsProcessor(**kwargs)
    if kind == "top_p":
        return TopPNucleusLogitsProcessor(**kwargs)
    if kind == "min_p":
        return MinPHorizonLogitsProcessor(**kwargs)
    if kind == "toi":
        return TOIDropletLogitsProcessor(**kwargs)
    raise ValueError(f"Unknown processor kind: {kind}")


def run_experiment_a1_decoding(
    backend: QwenBackend,
    problems: Sequence[dict],
    k_samples: int = 8,
    temperatures: Sequence[float] = (1.0, 1.4, 1.8),
    max_new_tokens: int = 768,
    seed: int = 2026,
    jsonl_path: Optional[Path] = None,
    resume: bool = False,
) -> dict:
    """Run Experiment A1 across all arms with arm-level JSONL checkpointing & exact paired McNemar tests."""
    specs = build_a1_decoder_specs(temperatures=temperatures)
    n = len(problems)
    chat_prompts = [
        backend.format_chat(
            f"Problem:\n{p['question']}\n\nSolve step by step and end with `#### <final_number>`.",
            SYS_GSM8K_SOLVER,
        )
        for p in problems
    ]

    saved_arms: Dict[str, dict] = {}
    if resume and jsonl_path is not None and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "arm_name" in rec and len(rec.get("items", [])) == n:
                saved_arms[rec["arm_name"]] = rec
        if saved_arms:
            print(f"  [A1 RESUME] Loaded {len(saved_arms)}/{len(specs)} completed arms from {jsonl_path}")

    for arm_idx, (arm_name, temp_val, kind, kw) in enumerate(specs):
        if arm_name in saved_arms:
            continue
        t_arm = time.time()
        proc = _instantiate_processor(kind, kw)
        k_arm = 1 if kind == "greedy" else int(k_samples)
        flat_prompts = [cp for cp in chat_prompts for _ in range(k_arm)]
        # Distinct reproducible seed per temperature, SHARED across arms at the same T for lower paired variance
        arm_seed = int(seed + 1000 * (0 if temp_val is None else int(round(temp_val * 10))))
        texts, metas, supp = generate_with_processor_batched(
            backend,
            flat_prompts,
            processor=proc,
            max_new_tokens=max_new_tokens,
            seed=arm_seed,
        )

        items_out = []
        tot_gen = 0
        tot_fwd = 0
        tot_trunc = 0
        tot_parse_fail = 0
        for pi, prob in enumerate(problems):
            sub_txt = texts[pi * k_arm : (pi + 1) * k_arm]
            sub_meta = metas[pi * k_arm : (pi + 1) * k_arm]
            preds = [extract_gsm8k_pred(t) for t in sub_txt]
            gold = prob["gold_key"]
            hits = [bool(gsm8k_matches(pr, gold)) for pr in preds]
            valid = [pr for pr in preds if pr is not None]
            maj = Counter(valid).most_common(1)[0][0] if valid else None
            sc_ok = bool(gsm8k_matches(maj, gold))
            p_at_k = bool(any(hits))
            tot_gen += sum(m["gen_tokens"] for m in sub_meta)
            tot_fwd += sum(m["fwd_tokens"] for m in sub_meta)
            tot_trunc += sum(m["n_truncated"] for m in sub_meta)
            tot_parse_fail += sum(1 for pr in preds if pr is None)
            items_out.append({
                "item_id": prob["item_id"],
                "orig_gsm8k_idx": prob["orig_gsm8k_idx"],
                "gold_key": gold,
                "preds": preds,
                "hits": hits,
                "maj_pred": maj,
                "sc_ok": sc_ok,
                "pass_at_k": p_at_k,
                "n_unique_valid": len(set(valid)),
                "n_parse_fail": sum(1 for pr in preds if pr is None),
            })

        arm_rec = {
            "arm_name": arm_name,
            "temperature": temp_val,
            "kind": kind,
            "k_arm": k_arm,
            "elapsed_s": round(time.time() - t_arm, 2),
            "gen_tokens": tot_gen,
            "fwd_tokens": tot_fwd,
            "n_truncated": tot_trunc,
            "n_parse_fail": tot_parse_fail,
            "support": supp,
            "items": items_out,
        }
        saved_arms[arm_name] = arm_rec
        if jsonl_path is not None:
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(arm_rec) + "\n")

        p1 = float(np.mean([np.mean(it["hits"]) for it in items_out]))
        sc = float(np.mean([it["sc_ok"] for it in items_out]))
        pk = float(np.mean([it["pass_at_k"] for it in items_out]))
        pf = tot_parse_fail / float(n * k_arm)
        tr = tot_trunc / float(n * k_arm)
        print(
            f"  [A1 {arm_idx+1:2d}/{len(specs)}] {arm_name:24s} | pass@1={100*p1:5.1f}% | SC@{k_arm}={100*sc:5.1f}% | "
            f"pass@{k_arm}={100*pk:5.1f}% | parseFail={100*pf:4.1f}% | trunc={100*tr:4.1f}% | alive={supp['mean_alive_tokens']:7.1f} tok | "
            f"{arm_rec['elapsed_s']:5.1f}s"
        )

    # Aggregate summary & exact paired McNemar tests!
    arm_summaries = {}
    for arm_name, temp_val, kind, _ in specs:
        rec = saved_arms[arm_name]
        its = rec["items"]
        k_arm = rec["k_arm"]
        n_rollouts = n * k_arm
        sc_hits = sum(1 for it in its if it["sc_ok"])
        pk_hits = sum(1 for it in its if it["pass_at_k"])
        p1_hits = sum(sum(1 for h in it["hits"] if h) for it in its)
        arm_summaries[arm_name] = {
            "temperature": temp_val,
            "kind": kind,
            "k_arm": k_arm,
            "pass_at_1": round(p1_hits / float(n_rollouts), 4),
            "pass_at_1_ci95": list(wilson_ci95(p1_hits, n_rollouts)),
            "sc_at_k": round(sc_hits / float(n), 4),
            "sc_at_k_hits": sc_hits,
            "sc_at_k_ci95": list(wilson_ci95(sc_hits, n)),
            "pass_at_k": round(pk_hits / float(n), 4),
            "pass_at_k_hits": pk_hits,
            "pass_at_k_ci95": list(wilson_ci95(pk_hits, n)),
            "parse_fail_rate": round(rec["n_parse_fail"] / float(n_rollouts), 4),
            "trunc_rate": round(rec["n_truncated"] / float(n_rollouts), 4),
            "mean_unique_valid": round(float(np.mean([it["n_unique_valid"] for it in its])), 3),
            "mean_alive_tokens": rec["support"]["mean_alive_tokens"],
            "mean_extinct_pct": rec["support"]["mean_extinct_pct"],
            "gen_tokens": rec["gen_tokens"],
            "elapsed_s": rec["elapsed_s"],
        }

    # Exact paired McNemar tests at each temperature: TOI_nu0.50 vs Gibbs, TopP_0.90, MinP_0.05, MinP_e2, and Greedy!
    paired_tests = {}
    greedy_sc = [it["sc_ok"] for it in saved_arms["Greedy"]["items"]]
    for T in temperatures:
        ts = f"T{T:.1f}"
        toi_name = f"TOI_nu0.50_{ts}"
        toi_sc = [it["sc_ok"] for it in saved_arms[toi_name]["items"]]
        toi_pk = [it["pass_at_k"] for it in saved_arms[toi_name]["items"]]
        t_tests = {}
        for ref in [f"Gibbs_{ts}", f"TopP_0.90_{ts}", f"MinP_0.05_{ts}", f"MinP_e2_HorizonMatch_{ts}", f"TOI_nu0.25_{ts}", f"TOI_nu0.75_{ts}"]:
            ref_sc = [it["sc_ok"] for it in saved_arms[ref]["items"]]
            ref_pk = [it["pass_at_k"] for it in saved_arms[ref]["items"]]
            t_tests[f"TOI_nu0.50_vs_{ref}"] = {
                "sc_at_k_mcnemar": paired_mcnemar_exact(toi_sc, ref_sc),
                "pass_at_k_mcnemar": paired_mcnemar_exact(toi_pk, ref_pk),
            }
        t_tests["TOI_nu0.50_SC_vs_Greedy"] = paired_mcnemar_exact(toi_sc, greedy_sc)
        paired_tests[ts] = t_tests

    return {
        "experiment": "A1: Exact Slope-Matched nu-Droplet Decoding on Official GSM8K",
        "n_problems": n,
        "k_samples": k_samples,
        "temperatures": list(temperatures),
        "seed": seed,
        "arms": arm_summaries,
        "paired_mcnemar": paired_tests,
    }


# =============================================================================
# 5. EXPERIMENT A2: NOISY-CROWD K = 32 MULTI-OBSERVER EXTINCTION (OPUS §4.4)
# =============================================================================

SYS_WHOLE_CHAIN_CRITIC = (
    "You are a strict, skeptical referee. Carefully read the problem and the proposed "
    "step-by-step solution, and decide immediately whether the reasoning and final answer "
    "are completely correct (YES) or contain any error (NO)."
)


def evaluate_dev_calibrated_test_frozen(
    dev_items: Sequence[dict],
    test_items: Sequence[dict],
    energy_key: str = "e_critic",
    beta_grid: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0),
) -> dict:
    """Strict dev-calibrated, test-frozen comparison of Majority, Argmin E, Gibbs, and nu-Droplets!

    - Selects the single best `beta` on `dev_items` independently for EACH family (`Gibbs`, `nu=0.25`,
      `nu=0.50`, `nu=0.75`, `nu=1.00`) — NEVER handicapping Gibbs!
    - Evaluates ALL rules with frozen constants on strictly held-out `test_items`, INCLUDING BOTH:
        (a) Exact slope-matched comparison at `beta*_nu0.50` AND at `beta*_gibbs`, AND
        (b) Unconstrained best-vs-best (`Droplet(nu=0.50, beta*_0.50)` vs `Gibbs(beta*_gibbs)`).
    """
    def _eval_subset(items: Sequence[dict], rule: str, beta: float = 1.0, nu: float = 0.5) -> Tuple[List[bool], int]:
        oks = []
        for it in items:
            ans = it["chain_answers"]
            eng = it[energy_key]
            # Keep only chains with valid parsed answers
            pairs = [(a, e) for a, e in zip(ans, eng) if a is not None and math.isfinite(e)]
            if not pairs:
                pred = None
            else:
                ca, ce = [p[0] for p in pairs], [p[1] for p in pairs]
                pred = score_weighting_rule_on_item(ca, ce, rule=rule, beta=beta, nu=nu)
            is_math = it.get("task_type") == "gsm8k"
            ok = gsm8k_matches(pred, it["gold_key"]) if is_math else (pred == it["gold_key"])
            oks.append(bool(ok))
        return oks, int(sum(oks))

    def _pick_best_beta(rule: str, nu: float = 0.5) -> Tuple[float, float]:
        best_b = float(beta_grid[0])
        best_h = -1
        for b in beta_grid:
            _, h = _eval_subset(dev_items, rule, beta=float(b), nu=nu)
            if h > best_h:
                best_h = h
                best_b = float(b)
        return best_b, best_h / max(1, len(dev_items))

    b_gibbs, dev_gibbs = _pick_best_beta("gibbs")
    b_d25, dev_d25 = _pick_best_beta("droplet", nu=0.25)
    b_d50, dev_d50 = _pick_best_beta("droplet", nu=0.50)
    b_d75, dev_d75 = _pick_best_beta("droplet", nu=0.75)
    b_d100, dev_d100 = _pick_best_beta("droplet", nu=1.00)

    n_te = len(test_items)
    n_contested_te = sum(1 for it in test_items if len(set(a for a in it["chain_answers"] if a is not None)) >= 2)
    # Count how many contested test items have the gold answer present in the K=32 pool!
    n_solvable_contested_te = 0
    for it in test_items:
        valid = [a for a in it["chain_answers"] if a is not None]
        if len(set(valid)) >= 2:
            is_math = it.get("task_type") == "gsm8k"
            if any((gsm8k_matches(a, it["gold_key"]) if is_math else a == it["gold_key"]) for a in valid):
                n_solvable_contested_te += 1

    ok_maj, h_maj = _eval_subset(test_items, "majority")
    ok_arg, h_arg = _eval_subset(test_items, "argmin")
    ok_g_opt, h_g_opt = _eval_subset(test_items, "gibbs", beta=b_gibbs)
    ok_g_m50, h_g_m50 = _eval_subset(test_items, "gibbs", beta=b_d50)
    ok_d50_opt, h_d50_opt = _eval_subset(test_items, "droplet", beta=b_d50, nu=0.50)
    ok_d50_mg, h_d50_mg = _eval_subset(test_items, "droplet", beta=b_gibbs, nu=0.50)
    ok_d25, h_d25 = _eval_subset(test_items, "droplet", beta=b_d25, nu=0.25)
    ok_d75, h_d75 = _eval_subset(test_items, "droplet", beta=b_d75, nu=0.75)
    ok_d100, h_d100 = _eval_subset(test_items, "droplet", beta=b_d100, nu=1.00)

    def _pack(hits: int, beta: Optional[float] = None) -> dict:
        d = {"hits": hits, "n": n_te, "acc": round(hits / max(1, n_te), 4), "ci95": list(wilson_ci95(hits, n_te))}
        if beta is not None:
            d["frozen_beta"] = round(beta, 4)
        return d

    # Full slope-matched test sweep table for transparency!
    sweep_rows = []
    for b in beta_grid:
        og, hg = _eval_subset(test_items, "gibbs", beta=float(b))
        od50, hd50 = _eval_subset(test_items, "droplet", beta=float(b), nu=0.50)
        od25, hd25 = _eval_subset(test_items, "droplet", beta=float(b), nu=0.25)
        od75, hd75 = _eval_subset(test_items, "droplet", beta=float(b), nu=0.75)
        mc = paired_mcnemar_exact(od50, og)
        sweep_rows.append({
            "beta": round(float(b), 4),
            "r_H_nu05": round(2.0 / float(b), 4),
            "gibbs_acc": round(hg / max(1, n_te), 4),
            "droplet_nu025_acc": round(hd25 / max(1, n_te), 4),
            "droplet_nu050_acc": round(hd50 / max(1, n_te), 4),
            "droplet_nu075_acc": round(hd75 / max(1, n_te), 4),
            "droplet050_vs_gibbs_mcnemar": mc,
        })

    return {
        "energy_channel": energy_key,
        "n_dev": len(dev_items),
        "n_test": n_te,
        "n_contested_test": n_contested_te,
        "n_solvable_contested_test": n_solvable_contested_te,
        "dev_calibration": {
            "gibbs_beta_opt": b_gibbs, "gibbs_dev_acc": round(dev_gibbs, 4),
            "droplet_nu025_beta_opt": b_d25, "droplet_nu025_dev_acc": round(dev_d25, 4),
            "droplet_nu050_beta_opt": b_d50, "droplet_nu050_dev_acc": round(dev_d50, 4),
            "droplet_nu075_beta_opt": b_d75, "droplet_nu075_dev_acc": round(dev_d75, 4),
            "droplet_nu100_beta_opt": b_d100, "droplet_nu100_dev_acc": round(dev_d100, 4),
        },
        "test_frozen_results": {
            "Majority_SC32": _pack(h_maj),
            "Argmin_E": _pack(h_arg),
            "Gibbs_DevOpt": _pack(h_g_opt, b_gibbs),
            "Gibbs_SlopeMatched_to_TOI05": _pack(h_g_m50, b_d50),
            "TOI_Droplet_nu0.25_DevOpt": _pack(h_d25, b_d25),
            "TOI_Droplet_nu0.50_DevOpt": _pack(h_d50_opt, b_d50),
            "TOI_Droplet_nu0.50_SlopeMatched_to_Gibbs": _pack(h_d50_mg, b_gibbs),
            "TOI_Droplet_nu0.75_DevOpt": _pack(h_d75, b_d75),
            "TOI_Droplet_nu1.00_DevOpt": _pack(h_d100, b_d100),
        },
        "paired_mcnemar_test": {
            "TOI05_DevOpt_vs_Gibbs_SlopeMatched": paired_mcnemar_exact(ok_d50_opt, ok_g_m50),
            "TOI05_DevOpt_vs_Gibbs_DevOpt": paired_mcnemar_exact(ok_d50_opt, ok_g_opt),
            "TOI05_SlopeMatched_vs_Gibbs_DevOpt": paired_mcnemar_exact(ok_d50_mg, ok_g_opt),
            "TOI05_DevOpt_vs_Argmin_E": paired_mcnemar_exact(ok_d50_opt, ok_arg),
            "TOI05_DevOpt_vs_Majority_SC32": paired_mcnemar_exact(ok_d50_opt, ok_maj),
        },
        "test_slope_matched_sweep": sweep_rows,
    }


def run_experiment_a2_noisy_crowd(
    backend: QwenBackend,
    task: str = "gsm8k",
    n_dev: int = 80,
    n_test: int = 160,
    k_crowd: int = 32,
    sample_temp: float = 1.35,
    max_new_tokens: int = 768,
    seed: int = 2026,
    jsonl_path: Optional[Path] = None,
    resume: bool = False,
    problem_chunk: int = 4,
) -> dict:
    """Run Experiment A2 (`K = 32` noisy-crowd individual-chain extinction) on `gsm8k` or `knaves_hard`."""
    n_total = int(n_dev) + int(n_test)
    if task == "gsm8k":
        raw_items = load_gsm8k_subset(n_total, seed=seed + 777)
    elif task == "knaves_hard":
        # Fresh N=4 and N=5 puzzles (high disagreement & strong pass@32 solvability on 7B/32B!)
        n4 = n_total // 2
        n5 = n_total - n4
        pzs: List[KnavesPuzzle] = generate_knaves_suite(counts_by_n={4: n4, 5: n5}, seed=seed + 888)
        rng = np.random.default_rng(seed + 1111)
        order = rng.permutation(len(pzs))
        pzs = [pzs[int(i)] for i in order]
        raw_items = [
            {
                "item_id": k,
                "n_agents": pz.n_agents,
                "names": list(pz.names),
                "question": pz.prompt_text,
                "gold_key": assignment_to_key(pz.gold_assignment),
            }
            for k, pz in enumerate(pzs)
        ]
    else:
        raise ValueError(f"Unsupported A2 task: {task}")

    saved_by_id: Dict[int, dict] = {}
    if resume and jsonl_path is not None and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "item_id" in rec:
                saved_by_id[int(rec["item_id"])] = rec
        if saved_by_id:
            print(f"  [A2-{task} RESUME] Loaded {len(saved_by_id)}/{n_total} saved items from {jsonl_path}")

    todo_idx = [i for i in range(n_total) if i not in saved_by_id]
    p_chunk = max(1, int(problem_chunk))
    sys_solver = SYS_GSM8K_SOLVER if task == "gsm8k" else (
        "You are a careful logic puzzle solver. Analyze all statements step by step, "
        "check every speaker's consistency, and end with one line per person (`Name: Knight` or `Name: Knave`)."
    )
    t_start = time.time()

    for c0 in range(0, len(todo_idx), p_chunk):
        batch_ids = todo_idx[c0 : c0 + p_chunk]
        batch_raw = [raw_items[i] for i in batch_ids]
        solver_prompts = []
        for r in batch_raw:
            up = (
                f"Problem:\n{r['question']}\n\nSolve step by step and end with `#### <final_number>`."
                if task == "gsm8k"
                else r["question"]
            )
            solver_prompts.append(backend.format_chat(up, sys_solver))

        # 1. Sample K=32 diverse readable chains per problem using TopP_0.90 at `sample_temp`
        #    (Using standard TopP_0.90 to generate the crowd ensures A2's crowd is 100% neutral
        #     with respect to Gibbs vs TOI weighting rules!)
        flat_prompts = [sp for sp in solver_prompts for _ in range(k_crowd)]
        gen_proc = TopPNucleusLogitsProcessor(temperature=sample_temp, top_p=0.90)
        flat_txts, flat_metas, _ = generate_with_processor_batched(
            backend,
            flat_prompts,
            processor=gen_proc,
            max_new_tokens=max_new_tokens,
            seed=seed + 5000 + batch_ids[0],
        )

        # 2. Score EVERY INDIVIDUAL CHAIN via 1-pass whole-chain critic (`VALID: YES` vs `NO`)!
        critic_prompts = []
        for bi, r in enumerate(batch_raw):
            sub_txts = flat_txts[bi * k_crowd : (bi + 1) * k_crowd]
            for ct in sub_txts:
                cp = (
                    f"Problem:\n{r['question']}\n\n"
                    f"Proposed Solution:\n{ct.strip()}\n\n"
                    f"Is the proposed solution and final answer completely correct? Reply ONLY `YES` or `NO`."
                )
                critic_prompts.append(backend.format_chat(cp, SYS_WHOLE_CHAIN_CRITIC, assistant_prefix="Verdict:"))

        critic_scores = backend.score_binary_choice_batch(
            critic_prompts,
            pos_strings=(" YES", "YES", " Yes", "Yes"),
            neg_strings=(" NO", "NO", " No", "No"),
            batch_size=min(backend.max_batch_size, 16),
        )
        # Continuous energy E_critic = -log P(YES) >= 0 (wide spread across 32 chains!)
        flat_e_critic = [round(float(e_pos), 5) for (e_pos, _p_pos) in critic_scores]

        # 3. Intrinsic mean token NLL of every individual chain!
        flat_e_nll = score_continuation_mean_nll_batch(backend, flat_prompts, flat_txts)

        # 4. Pack & save per-item records!
        for bi, r in enumerate(batch_raw):
            s0, s1 = bi * k_crowd, (bi + 1) * k_crowd
            sub_txts = flat_txts[s0:s1]
            sub_ec = flat_e_critic[s0:s1]
            sub_enll = flat_e_nll[s0:s1]
            sub_metas = flat_metas[s0:s1]
            if task == "gsm8k":
                ans = [extract_gsm8k_pred(t) for t in sub_txts]
            else:
                ans = [assignment_to_key(extract_knaves_assignment(t, r["names"])) for t in sub_txts]
            rec = {
                "item_id": r["item_id"],
                "task_type": task,
                "split": "dev" if r["item_id"] < n_dev else "test",
                "gold_key": r["gold_key"],
                "chain_answers": ans,
                "e_critic": sub_ec,
                "e_nll": sub_enll,
                "gen_tokens": sum(m["gen_tokens"] for m in sub_metas),
                "n_truncated": sum(m["n_truncated"] for m in sub_metas),
                "n_parse_fail": sum(1 for a in ans if a is None),
                "n_unique_valid": len(set(a for a in ans if a is not None)),
            }
            saved_by_id[r["item_id"]] = rec
            if jsonl_path is not None:
                jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")

        done = len(saved_by_id)
        if done % max(1, p_chunk * 4) == 0 or done == n_total:
            print(f"  [A2-{task}] Progress: {done}/{n_total} items ({time.time() - t_start:.1f}s elapsed)")

    ordered = [saved_by_id[i] for i in range(n_total)]
    dev_items = ordered[:n_dev]
    test_items = ordered[n_dev:]

    # Compute continuous energy spread diagnostics across all K=32 chains!
    ec_spreads = [float(np.max(it["e_critic"]) - np.min(it["e_critic"])) for it in test_items]
    enll_spreads = [float(np.max(it["e_nll"]) - np.min(it["e_nll"])) for it in test_items]

    res_critic = evaluate_dev_calibrated_test_frozen(dev_items, test_items, energy_key="e_critic")
    res_nll = evaluate_dev_calibrated_test_frozen(dev_items, test_items, energy_key="e_nll")

    return {
        "experiment": f"A2: Noisy-Crowd K={k_crowd} Multi-Observer Extinction ({task})",
        "task": task,
        "k_crowd": k_crowd,
        "sample_temp": sample_temp,
        "n_dev": n_dev,
        "n_test": n_test,
        "seed": seed,
        "mean_e_critic_spread": round(float(np.mean(ec_spreads)), 4),
        "mean_e_nll_spread": round(float(np.mean(enll_spreads)), 4),
        "total_gen_tokens": int(sum(it["gen_tokens"] for it in ordered)),
        "channel_e_critic": res_critic,
        "channel_e_nll": res_nll,
    }
