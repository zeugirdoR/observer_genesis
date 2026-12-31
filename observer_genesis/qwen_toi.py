"""Phase 8: Pretrained Open-Source LLM (Qwen2.5) + TOI Integration Engine (Referee-Audited).

Combines real pretrained HuggingFace weights (e.g. `Qwen/Qwen2.5-1.5B-Instruct`
locally on an 8 GB RTX 4070, scaling via `--model` up to `Qwen/Qwen2.5-7B / 14B / 32B`
on TACC Vista 96 GB GH200 nodes) with THREE audited TOI mechanisms and full
control arms addressing every point in `REFEREE_REPORT_PHASE8.md`:

  1. `QwenTOIFastMemory` — Exact sparse logit-space fast working memory over all
     151,936 BPE tokens with **strictly causal word registration** (a word ending
     at token `p` is registered strictly AFTER token `p + 1` is scored, removing
     all 1-token look-ahead). Benchmarked alongside `Qwen_SlowOnly_W1024`,
     `Qwen_SlowOnly_FullPrefix`, and a zero-LLM `AlreadySeenInPrefix` control.

  2. `QwenTOIKnavesSolver` & `QwenTOIGSM8KSolver` — Competing-observer ensembles
     with exact **slope-matched** comparison of Self-Dual TOI Ignorance Droplet
     (`w_i = [1 - nu * beta * (E_i - E_min)]_+^(1/nu)`, exponent `1/nu = 2` at
     `nu = 1/2`, matching local slope `d log w / dE|_{E_min} = -beta` identically
     across Boltzmann-Gibbs `nu -> 0` and all `nu in (0, 1)`!) plus `argmin E`.
     - On `Knights & Knaves`, the verifier is accurately described as an
       **LLM-as-sentence-evaluator inside a per-speaker consistency checker**
       (no external SAT solver or English logic parser), gives the solver the
       EXACT same 3 worked logic examples as the critic, includes `Critic-Only`
       (`Random-K` and `All-2^N` for `N <= 4`), theoretical `Chance`, and
       compute-matched `SC@32`, applies equal parse-failure handling across all
       arms, and logs complete per-item records for offline weighting sweeps.

  3. `QwenTOIEpistemicBlackboard` — Sentence-level dynamic entity-frontier
     filtering + prompted state-update Blackboard on `BABILong` buried in real
     *Sherlock Holmes* chapters, compared head-to-head against 6 controls:
     `Direct`, `Direct + Step-by-Step`, `BM25 1-Hop`, repaired `BM25 2-Hop`,
     `LexFilter + Generic Prompt` (1-call zero-LLM filter control), and
     `LexFilter + Rules` (1-call).

All hyperparameters are frozen in `FROZEN_PHASE8_CONFIG` (calibrated on local dev
seed 42; Vista Stages 2–3 evaluate on fresh unseen seeds).
"""

from __future__ import annotations

import ast
import inspect
import math
import operator
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import binomtest
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# =============================================================================
# 0. FROZEN CONSTANTS & EXACT SLOPE-MATCHED TOI DROPLET / STATS PRIMITIVES
# =============================================================================

# Frozen after Stage 0 local development on seed 42; NEVER tuned on Vista test seeds!
FROZEN_PHASE8_CONFIG: Dict[str, float] = {
    # Exact local slope beta = 1 / (nu * r_H) = 2 / r_H at nu = 1/2
    "knaves_r_H": 1.80,
    "knaves_beta_matched": 2.0 / 1.80,       # 1.1111 (exact matched slope vs Droplet nu=1/2!)
    "knaves_vote_prior_weight": 0.0,         # pure critic energies per chain (votes enter via chain multiplicity!)
    "knaves_re_evol_per_agent": 0.65,
    "gsm8k_r_H": 1.10,
    "gsm8k_beta_matched": 2.0 / 1.10,        # 1.8182 (exact matched slope vs Droplet nu=1/2!)
    "gsm8k_w_audit": 0.70,
    "gsm8k_w_debate": 0.65,
    "gsm8k_re_evol_thresh": 1.05,
    "gsm8k_arith_penalty": 6.0,
}


def toi_droplet_weights(
    energies: Sequence[float],
    r_H: Optional[float] = None,
    nu: float = 0.5,
    beta: Optional[float] = None,
) -> Tuple[np.ndarray, dict]:
    """Exact TOI Ignorance Droplet weights with exact finite-horizon extinction.

    For any `nu in (0, 1)` and local slope `beta > 0`:
        w_i(nu, beta) = [1 - nu * beta * (E_i - E_min)]_+ ^ (1 / nu)
                      = [1 - (E_i - E_min) / r_H]_+ ^ (1 / nu),   r_H = 1 / (nu * beta).

    Properties verified in `toi_geometry.py` (`eta*(phi) = [1 - (beta/2)*I_{1/2}]_+^2`):
      - At Self-Dual TOI (`nu = 1/2`): exponent is `1 / nu = 2.0`, `r_H = 2 / beta`.
      - Exact Horizon Extinction: `w_i == 0.0` whenever `E_i - E_min >= r_H`.
      - Exact local slope at `E_min`: `d(log w)/dE|_{E_min} = -beta` for ALL `nu in (0, 1)`,
        converging pointwise to Boltzmann-Gibbs `exp(-beta * (E_i - E_min))` as `nu -> 0+`!

    Specify either `r_H` (sets `beta = 1 / (nu * r_H)`) or `beta` (sets `r_H = 1 / (nu * beta)`).
    """
    e = np.asarray(energies, dtype=np.float64)
    if e.size == 0:
        return np.array([], dtype=np.float64), {"e_min": 0.0, "r_H": 0.0, "beta": 0.0, "n_extinct": 0, "n_alive": 0}
    finite_mask = np.isfinite(e)
    if not np.any(finite_mask):
        w = np.ones_like(e) / float(e.size)
        return w, {"e_min": float("inf"), "r_H": 0.0, "beta": 0.0, "n_extinct": int(e.size), "n_alive": 0}

    nu_c = max(float(nu), 1e-6)
    power = 1.0 / nu_c
    if beta is not None:
        beta_val = max(float(beta), 1e-9)
        radius = 1.0 / (nu_c * beta_val)
    else:
        radius = max(float(1.0 if r_H is None else r_H), 1e-6)
        beta_val = 1.0 / (nu_c * radius)

    e_min = float(np.min(e[finite_mask]))
    u = np.where(finite_mask, (e - e_min) / radius, 2.0)
    raw = np.where(u < 1.0, np.power(np.maximum(0.0, 1.0 - u), power), 0.0)
    tot = float(np.sum(raw))
    if tot <= 0.0:
        raw = np.where(finite_mask & (np.abs(e - e_min) <= 1e-12), 1.0, 0.0)
        tot = float(np.sum(raw))
    w = raw / max(tot, 1e-12)
    n_extinct = int(np.sum(w <= 0.0))
    return w, {
        "e_min": round(e_min, 4),
        "r_H": round(radius, 4),
        "beta": round(beta_val, 4),
        "nu": round(nu_c, 4),
        "power": round(power, 4),
        "n_extinct": n_extinct,
        "n_alive": int(e.size - n_extinct),
    }


def gibbs_weights(energies: Sequence[float], beta: float = 1.0) -> np.ndarray:
    """Boltzmann-Gibbs (`nu -> 0+`) weights `w_i propto exp(-beta * (E_i - E_min))`."""
    e = np.asarray(energies, dtype=np.float64)
    if e.size == 0:
        return np.array([], dtype=np.float64)
    finite_mask = np.isfinite(e)
    if not np.any(finite_mask):
        return np.ones_like(e) / float(e.size)
    e_min = float(np.min(e[finite_mask]))
    logits = np.where(finite_mask, -float(beta) * (e - e_min), -1e9)
    logits = np.clip(logits, -500.0, 0.0)
    raw = np.where(finite_mask, np.exp(logits), 0.0)
    tot = float(np.sum(raw))
    return raw / max(tot, 1e-12)


def wilson_ci95(hits: int, n: int) -> Tuple[float, float]:
    """Exact 95% Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = float(hits) / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def paired_mcnemar_exact(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> dict:
    """Exact two-sided paired McNemar test comparing binary outcome vectors `a` vs `b`."""
    n = min(len(a_ok), len(b_ok))
    a_only = sum(1 for i in range(n) if bool(a_ok[i]) and not bool(b_ok[i]))
    b_only = sum(1 for i in range(n) if bool(b_ok[i]) and not bool(a_ok[i]))
    both = sum(1 for i in range(n) if bool(a_ok[i]) and bool(b_ok[i]))
    discordant = a_only + b_only
    p_val = 1.0 if discordant == 0 else float(binomtest(a_only, discordant, 0.5).pvalue)
    return {
        "n": n,
        "a_hits": both + a_only,
        "b_hits": both + b_only,
        "a_only": a_only,
        "b_only": b_only,
        "diff": round((a_only - b_only) / max(1, n), 4),
        "p_value": round(p_val, 6),
    }


def score_weighting_rule_on_item(
    chain_answers: Sequence[str],
    chain_energies: Sequence[float],
    rule: str,
    beta: float = 1.0,
    nu: float = 0.5,
) -> Optional[str]:
    """Offline exact decision rule over per-chain `(answer, energy)` lists."""
    if not chain_answers:
        return None
    if rule == "majority":
        return Counter(chain_answers).most_common(1)[0][0]
    if rule == "argmin":
        best_i = int(np.argmin(chain_energies))
        return chain_answers[best_i]
    if rule == "gibbs":
        ws = gibbs_weights(chain_energies, beta=beta)
    elif rule == "droplet":
        ws, _ = toi_droplet_weights(chain_energies, nu=nu, beta=beta)
    else:
        raise ValueError(f"Unknown rule: {rule}")
    mass: Dict[str, float] = defaultdict(float)
    for a, w in zip(chain_answers, ws):
        mass[a] += float(w)
    return max(mass.items(), key=lambda kv: kv[1])[0]


def evaluate_weighting_rules_offline(
    items: Sequence[dict],
    beta_grid: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.1111, 1.5, 1.8182, 2.5, 4.0),
    frozen_beta: float = 1.1111,
) -> dict:
    """Offline slope-matched comparison of `argmin E`, `Gibbs(beta)`, and `Droplet(nu, beta)`.

    Every item dict must supply:
      - `gold_key`: canonical string key of the ground-truth answer
      - `chain_answers`: list[str] of parsed chain answers in the pool
      - `chain_energies`: list[float] of pure critic energies per chain
      - `fallback_key`: canonical string key used if `chain_answers` is empty (equal across all rules!)
    """
    n = len(items)
    if n == 0:
        return {}

    def _run_rule(rule: str, beta: float = 1.0, nu: float = 0.5) -> Tuple[List[bool], int]:
        oks: List[bool] = []
        for it in items:
            ca = it["chain_answers"]
            ce = it["chain_energies"]
            pred = score_weighting_rule_on_item(ca, ce, rule=rule, beta=beta, nu=nu)
            if pred is None:
                pred = it.get("fallback_key")
            oks.append(pred == it["gold_key"])
        return oks, int(sum(oks))

    ok_maj, h_maj = _run_rule("majority")
    ok_arg, h_arg = _run_rule("argmin")
    ok_g_f, h_g_f = _run_rule("gibbs", beta=frozen_beta)
    ok_d50_f, h_d50_f = _run_rule("droplet", beta=frozen_beta, nu=0.5)
    ok_d25_f, h_d25_f = _run_rule("droplet", beta=frozen_beta, nu=0.25)
    ok_d75_f, h_d75_f = _run_rule("droplet", beta=frozen_beta, nu=0.75)

    grid_rows = []
    for b in beta_grid:
        og, hg = _run_rule("gibbs", beta=b)
        od, hd = _run_rule("droplet", beta=b, nu=0.5)
        od25, hd25 = _run_rule("droplet", beta=b, nu=0.25)
        od75, hd75 = _run_rule("droplet", beta=b, nu=0.75)
        mc = paired_mcnemar_exact(od, og)
        grid_rows.append(
            {
                "beta": round(float(b), 4),
                "r_H_nu05": round(2.0 / float(b), 4),
                "gibbs_acc": round(hg / n, 4),
                "droplet_nu05_acc": round(hd / n, 4),
                "droplet_nu025_acc": round(hd25 / n, 4),
                "droplet_nu075_acc": round(hd75 / n, 4),
                "droplet05_vs_gibbs_mcnemar": mc,
            }
        )

    return {
        "n": n,
        "frozen_beta": round(float(frozen_beta), 4),
        "frozen_r_H_nu05": round(2.0 / float(frozen_beta), 4),
        "majority": {"hits": h_maj, "acc": round(h_maj / n, 4), "ci95": list(wilson_ci95(h_maj, n))},
        "argmin_E": {"hits": h_arg, "acc": round(h_arg / n, 4), "ci95": list(wilson_ci95(h_arg, n))},
        "gibbs_matched": {"hits": h_g_f, "acc": round(h_g_f / n, 4), "ci95": list(wilson_ci95(h_g_f, n))},
        "droplet_nu05_matched": {"hits": h_d50_f, "acc": round(h_d50_f / n, 4), "ci95": list(wilson_ci95(h_d50_f, n))},
        "droplet_nu025_matched": {"hits": h_d25_f, "acc": round(h_d25_f / n, 4), "ci95": list(wilson_ci95(h_d25_f, n))},
        "droplet_nu075_matched": {"hits": h_d75_f, "acc": round(h_d75_f / n, 4), "ci95": list(wilson_ci95(h_d75_f, n))},
        "mcnemar_droplet05_vs_gibbs_matched": paired_mcnemar_exact(ok_d50_f, ok_g_f),
        "mcnemar_droplet05_vs_argmin": paired_mcnemar_exact(ok_d50_f, ok_arg),
        "mcnemar_droplet05_vs_majority": paired_mcnemar_exact(ok_d50_f, ok_maj),
        "slope_matched_grid": grid_rows,
    }


# =============================================================================
# 1. PRETRAINED QWEN2.5 BACKEND WITH PER-ARM TOKEN & TRUNCATION ACCOUNTING
# =============================================================================

class QwenBackend:
    """Clean, VRAM-safe HuggingFace CausalLM wrapper supporting transformers 4.x & 5.x."""

    def __init__(
        self,
        model_path_or_id: str,
        dtype: str = "bfloat16",
        device_map: Optional[str] = None,
        max_batch_size: int = 8,
    ) -> None:
        self.model_id = model_path_or_id
        self.max_batch_size = max(1, int(max_batch_size))
        local_exists = Path(model_path_or_id).exists()

        torch_dtype = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }.get(dtype.lower(), torch.bfloat16)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path_or_id,
            local_files_only=local_exists,
            trust_remote_code=False,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        # Compatible across both transformers 4.46 (`torch_dtype`) and 5.15+ (`dtype`)
        load_kwargs = {
            "local_files_only": local_exists,
            "low_cpu_mem_usage": True,
        }
        sig_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
        if "dtype" in sig_params:
            load_kwargs["dtype"] = torch_dtype
        else:
            load_kwargs["torch_dtype"] = torch_dtype

        if device_map is not None:
            load_kwargs["device_map"] = device_map
            self.model = AutoModelForCausalLM.from_pretrained(model_path_or_id, **load_kwargs)
            self.device = next(self.model.parameters()).device
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = AutoModelForCausalLM.from_pretrained(model_path_or_id, **load_kwargs).to(self.device)
        self.model.eval()
        if hasattr(self.model, "generation_config") and self.model.generation_config is not None:
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None
            # Neutralize HF model default repetition_penalty (1.05 on Qwen2.5-7B/32B, 1.1 on 1.5B)
            # so raw logits match the model's true energies (per Opus 5.6 NOTE_FOR_ANTIGRAVITY.md).
            self.model.generation_config.repetition_penalty = 1.0

        self.vocab_size = int(self.model.config.vocab_size)
        self.num_parameters = int(sum(p.numel() for p in self.model.parameters()))
        self.total_gen_tokens = 0
        self.total_fwd_tokens = 0
        self.total_truncated = 0

    def snapshot_counters(self) -> Tuple[int, int, int, float]:
        return (self.total_fwd_tokens, self.total_gen_tokens, self.total_truncated, time.time())

    def delta_counters(self, snap: Tuple[int, int, int, float]) -> dict:
        return {
            "fwd_tokens": self.total_fwd_tokens - snap[0],
            "gen_tokens": self.total_gen_tokens - snap[1],
            "n_truncated": self.total_truncated - snap[2],
            "elapsed_s": round(time.time() - snap[3], 3),
        }

    def format_chat(
        self,
        user_prompt: str,
        system_prompt: str = "You are a careful, precise analytical reasoner.",
        assistant_prefix: str = "",
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if assistant_prefix:
            rendered += assistant_prefix
        return rendered

    @torch.inference_mode()
    def generate_batch_with_meta(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 0.92,
        seed: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> Tuple[List[str], List[dict]]:
        """Batched left-padded generation returning `(texts, per_item_meta)` with EXACT per-sequence token stats."""
        if not prompts:
            return [], []
        bs = max(1, int(batch_size or self.max_batch_size))
        do_sample = temperature > 1e-5
        outputs: List[str] = []
        metas: List[dict] = []

        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        self.tokenizer.padding_side = "left"
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        for i in range(0, len(prompts), bs):
            t_ch = time.time()
            chunk = list(prompts[i : i + bs])
            enc = self.tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=False,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            in_len = int(input_ids.shape[1])
            per_fwd = attention_mask.sum(dim=1).tolist()
            self.total_fwd_tokens += int(sum(per_fwd))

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
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)

            gen_ids = self.model.generate(**gen_kwargs)
            new_tokens = gen_ids[:, in_len:]
            dt_ch = time.time() - t_ch
            per_dt = dt_ch / max(1, len(chunk))
            decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

            for bi, row in enumerate(new_tokens):
                # Count tokens up to and including first EOS (or all non-pad)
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
                self.total_gen_tokens += g_tok
                self.total_truncated += trunc
                metas.append(
                    {
                        "fwd_tokens": int(per_fwd[bi]),
                        "gen_tokens": g_tok,
                        "n_truncated": trunc,
                        "elapsed_s": round(per_dt, 4),
                    }
                )

            outputs.extend(decoded)
            del enc, input_ids, attention_mask, gen_ids, new_tokens

        return outputs, metas

    @torch.inference_mode()
    def generate_batch(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 0.92,
        seed: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> List[str]:
        """Batched left-padded generation with per-call token & truncation accounting."""
        outputs, _ = self.generate_batch_with_meta(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            batch_size=batch_size,
        )
        return outputs

    @torch.inference_mode()
    def score_binary_choice_batch(
        self,
        prompts: Sequence[str],
        pos_strings: Sequence[str] = (" YES", "YES", " Yes", "Yes"),
        neg_strings: Sequence[str] = (" NO", "NO", " No", "No"),
        batch_size: Optional[int] = None,
    ) -> List[Tuple[float, float]]:
        """Exact single-pass log-prob ratio of positive vs negative single-token verdict."""
        if not prompts:
            return []
        bs = max(1, int(batch_size or self.max_batch_size))

        pos_ids: List[int] = []
        for s in pos_strings:
            ids = self.tokenizer.encode(s, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in pos_ids:
                pos_ids.append(int(ids[0]))
        neg_ids: List[int] = []
        for s in neg_strings:
            ids = self.tokenizer.encode(s, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in neg_ids:
                neg_ids.append(int(ids[0]))
        if not pos_ids or not neg_ids:
            raise ValueError(f"Single-token choice IDs missing: pos={pos_strings}->{pos_ids}, neg={neg_strings}->{neg_ids}")

        pos_t = torch.tensor(pos_ids, device=self.device, dtype=torch.long)
        neg_t = torch.tensor(neg_ids, device=self.device, dtype=torch.long)

        results: List[Tuple[float, float]] = []
        self.tokenizer.padding_side = "left"
        for i in range(0, len(prompts), bs):
            chunk = list(prompts[i : i + bs])
            enc = self.tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=False,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            self.total_fwd_tokens += int(attention_mask.sum().item())

            out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            last_logits = out.logits[:, -1, :].float()
            lp = F.log_softmax(last_logits, dim=-1)
            lp_pos = torch.logsumexp(lp[:, pos_t], dim=-1)
            lp_neg = torch.logsumexp(lp[:, neg_t], dim=-1)
            for a, b in zip(lp_pos.tolist(), lp_neg.tolist()):
                m = max(a, b)
                log_z = m + math.log(math.exp(a - m) + math.exp(b - m))
                log_p_pos = a - log_z
                p_pos = math.exp(log_p_pos)
                e_nats = max(0.0, -log_p_pos)
                results.append((p_pos, e_nats))

            del enc, input_ids, attention_mask, out, last_logits, lp

        return results


# =============================================================================
# 2. MODULE A: STRICTLY CAUSAL LOGIT-SPACE FAST TOI WORKING MEMORY ON QWEN2.5
# =============================================================================

def _split_tokens_into_words(
    token_ids: Sequence[int],
    id_to_str: Dict[int, str],
) -> List[Tuple[int, int, Tuple[int, ...], str]]:
    """Group BPE token stream into clean alphabetic word spans `(start_idx, end_idx, tup, raw_str)`."""
    spans: List[Tuple[int, int, Tuple[int, ...], str]] = []
    n = len(token_ids)
    i = 0
    while i < n:
        s = id_to_str.get(int(token_ids[i]), "")
        if s and any(ch.isalpha() for ch in s):
            j = i + 1
            pieces = [s]
            toks = [int(token_ids[i])]
            while j < n:
                sj = id_to_str.get(int(token_ids[j]), "")
                if sj and not sj[0].isspace() and all(ch.isalpha() or ch in "'-" for ch in sj):
                    pieces.append(sj)
                    toks.append(int(token_ids[j]))
                    j += 1
                else:
                    break
            word_txt = "".join(pieces).strip()
            clean = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", word_txt)
            if len(clean) >= 4:
                spans.append((i, j, tuple(toks), clean))
            i = j
        else:
            i += 1
    return spans


@dataclass
class QwenTOIFastMemory:
    """Pretrained `Qwen2.5` (fixed sliding window `W`) + Strictly Causal Sparse Fast TOI Memory!

    STRICT CAUSALITY GUARANTEE (Referee Report §4.2 / Appendix A.1):
      A multi-token word span ending at token `p` is ONLY proven to have ended once
      token `p + 1` (whitespace / punctuation / new-word start) is observed. Therefore
      `_score_token_sequence_bits` registers a word ending at `p` STRICTLY AFTER token
      `p + 1` has been scored — guaranteeing ZERO 1-token look-ahead!

    Exact sparse renormalization over the full 151,936-token vocabulary:
        log P_hybrid(v) = log P_qwen(v) + Delta_v - log(1 + sum_{u in Active} P_qwen(u) * (exp(Delta_u) - 1))
    """

    name: str
    backend: QwenBackend
    window_tokens: int = 512
    stride_tokens: int = 256
    known_df2_words: Set[str] = field(default_factory=set)
    word_burst: Dict[str, float] = field(default_factory=dict)
    beta_sal_short: float = 0.0
    beta_sal_long: float = 0.50
    beta_oov: float = 1.20
    beta_trie: float = 1.80
    beta_rel: float = 0.08
    decay_short: float = 0.985
    decay_long: float = 0.9997
    use_fast_weights: bool = True
    theory_bits: float = 0.0
    train_total_mdl_bits: float = 0.0
    _id_to_str: Dict[int, str] = field(default_factory=dict)
    _sent_end_toks: Set[int] = field(default_factory=set)
    _word_variant_cache: Dict[str, List[Tuple[int, ...]]] = field(default_factory=dict)
    _pref_cache_key: Optional[bytes] = None
    _pref_cache_ids: Optional[List[int]] = None

    def __post_init__(self) -> None:
        if not self._id_to_str:
            tok = self.backend.tokenizer
            self._id_to_str = {
                int(tid): tok.decode([int(tid)], clean_up_tokenization_spaces=False)
                for tid in range(min(self.backend.vocab_size, len(tok)))
            }
            for tid, s in self._id_to_str.items():
                if any(ch in s for ch in (".", "!", "?")):
                    self._sent_end_toks.add(tid)

    def clone_slow_only(
        self,
        new_name: str = "Qwen2.5_SlowOnly",
        window_tokens: Optional[int] = None,
    ) -> "QwenTOIFastMemory":
        w = int(self.window_tokens if window_tokens is None else window_tokens)
        return QwenTOIFastMemory(
            name=new_name,
            backend=self.backend,
            window_tokens=w,
            stride_tokens=max(64, w // 2),
            known_df2_words=self.known_df2_words,
            word_burst=self.word_burst,
            beta_sal_short=0.0,
            beta_sal_long=0.0,
            beta_oov=0.0,
            beta_trie=0.0,
            beta_rel=0.0,
            decay_short=self.decay_short,
            decay_long=self.decay_long,
            use_fast_weights=False,
            _id_to_str=self._id_to_str,
            _sent_end_toks=self._sent_end_toks,
        )

    def fit_corpus_stats(self, train_chapters: Sequence[str]) -> None:
        df: Counter = Counter()
        tf: Counter = Counter()
        n_ch = max(len(train_chapters), 1)
        for ch in train_chapters:
            ws = [m.group(0).lower() for m in re.finditer(r"\b[A-Za-z]{4,}\b", ch)]
            for w in ws:
                tf[w] += 1
            for w in set(ws):
                df[w] += 1

        self.known_df2_words = {w for w, c in df.items() if c >= 2}
        self.word_burst = {}
        for w, d in df.items():
            idf = math.log((n_ch + 1.0) / (d + 0.5))
            avg_tf = tf[w] / float(d)
            if idf > 0.25 or avg_tf >= 2.0:
                self.word_burst[w] = min(1.5, max(0.15, 0.55 * idf + 0.20 * math.log1p(avg_tf)))

    def _init_fast_state(self) -> dict:
        return {
            "tok_step": 0,
            "ep_short": {},
            "ep_long": {},
            "ep_oov": {},
            "fast_trie": defaultdict(dict),
            "ep_rel": defaultdict(lambda: defaultdict(float)),
            "sent_anchors": [],
            "cur_word_prefix": (),
        }

    def _get_decayed(self, store: dict, tid: int, step: int, gamma: float) -> float:
        entry = store.get(tid)
        if entry is None:
            return 0.0
        val, last_s = entry
        dt = step - last_s
        if dt <= 0:
            return val
        dec = val * (gamma ** dt)
        return dec if dec > 1e-4 else 0.0

    def _compute_active_deltas(self, st: dict) -> Dict[int, float]:
        if not self.use_fast_weights:
            return {}
        step = st["tok_step"]
        deltas: Dict[int, float] = {}

        pref = st["cur_word_prefix"]
        if pref:
            cont_map = st["fast_trie"].get(pref)
            if cont_map and self.beta_trie > 0.0:
                for nxt_tid, strength in cont_map.items():
                    deltas[nxt_tid] = deltas.get(nxt_tid, 0.0) + self.beta_trie * min(2.0, strength)

        horizon_dt = max(64, int(self.window_tokens) - 32)
        if self.beta_sal_short > 0.0:
            for tid, (val, last_s) in list(st["ep_short"].items()):
                dt = step - last_s
                v = val * (self.decay_short ** dt)
                if v < 0.02:
                    del st["ep_short"][tid]
                elif dt >= 8:
                    deltas[tid] = deltas.get(tid, 0.0) + self.beta_sal_short * min(1.5, v)

        if self.beta_sal_long > 0.0:
            for tid, (val, last_s) in st["ep_long"].items():
                dt = step - last_s
                if dt < horizon_dt:
                    continue
                v = val * (self.decay_long ** dt)
                if v > 0.02:
                    deltas[tid] = deltas.get(tid, 0.0) + self.beta_sal_long * min(1.8, v)

        if self.beta_oov > 0.0:
            for tid, (val, last_s) in st["ep_oov"].items():
                dt = step - last_s
                v = val * (self.decay_long ** dt)
                if v > 0.02:
                    mult = 1.0 if dt >= horizon_dt else 0.25
                    deltas[tid] = deltas.get(tid, 0.0) + (self.beta_oov * mult) * min(2.0, v)

        if self.beta_rel > 0.0 and st["sent_anchors"]:
            ep_rel = st["ep_rel"]
            for anc in st["sent_anchors"][-4:]:
                partners = ep_rel.get(anc)
                if partners:
                    for ptid, w in partners.items():
                        deltas[ptid] = deltas.get(ptid, 0.0) + self.beta_rel * min(1.5, w)

        for tid in list(deltas.keys()):
            if deltas[tid] > 6.5:
                deltas[tid] = 6.5
        return deltas

    def _advance_fast_state_one_token(
        self,
        st: dict,
        tid: int,
        span_ends: Dict[int, Tuple[Tuple[int, ...], str]],
        pos: int,
    ) -> None:
        """Strictly causal state advance AFTER observing token `tid` at index `pos`.

        Registers any word span that ended at `pos - 1` ONLY NOW — because observing token
        `pos` is the exact causal event proving token `pos - 1` terminated that word!
        """
        # 1. Strictly causal registration of any word proved to have ended at `pos - 1`!
        prev_word = span_ends.get(pos - 1)
        if prev_word is not None:
            self._register_completed_word(st, prev_word[0], prev_word[1])

        # 2. Advance step & update punctuation / subword prefix for `pos`
        st["tok_step"] = st["tok_step"] + 1
        if tid in self._sent_end_toks:
            st["sent_anchors"].clear()

        s_txt = self._id_to_str.get(tid, "")
        if s_txt and not s_txt[0].isspace() and all(ch.isalpha() or ch in "'-" for ch in s_txt):
            new_pref = st["cur_word_prefix"] + (tid,)
            st["cur_word_prefix"] = new_pref if len(new_pref) <= 5 else ()
        elif s_txt and any(ch.isalpha() for ch in s_txt):
            st["cur_word_prefix"] = (tid,)
        else:
            st["cur_word_prefix"] = ()

    def _register_completed_word(self, st: dict, toks: Tuple[int, ...], word_raw: str) -> None:
        step = st["tok_step"]
        word_low = word_raw.lower()
        is_oov = word_low not in self.known_df2_words
        burst = self.word_burst.get(word_low, 0.0)
        if not (is_oov or burst >= 0.35):
            return

        cached_vars = self._word_variant_cache.get(word_raw)
        if cached_vars is None:
            cached_vars = []
            for surf in (" " + word_raw, word_raw):
                v_ids = tuple(self.backend.tokenizer.encode(surf, add_special_tokens=False))
                if v_ids and v_ids not in cached_vars:
                    cached_vars.append(v_ids)
            self._word_variant_cache[word_raw] = cached_vars
        variants: List[Tuple[int, ...]] = [toks] + [v for v in cached_vars if v != toks]

        sal_val = 1.4 if is_oov else burst
        for v_toks in variants:
            first_tid = v_toks[0]
            prev_s = self._get_decayed(st["ep_short"], first_tid, step, self.decay_short)
            st["ep_short"][first_tid] = (min(2.0, prev_s + sal_val), step)

            prev_l = self._get_decayed(st["ep_long"], first_tid, step, self.decay_long)
            st["ep_long"][first_tid] = (min(2.0, prev_l + 0.85 * sal_val), step)

            if is_oov:
                prev_o = self._get_decayed(st["ep_oov"], first_tid, step, self.decay_long)
                st["ep_oov"][first_tid] = (min(2.2, prev_o + 1.35), step)

            if len(v_toks) >= 2:
                tr_w = 1.6 if is_oov else min(1.3, 0.5 + burst)
                for k in range(1, len(v_toks)):
                    pref = v_toks[:k]
                    nxt = v_toks[k]
                    st["fast_trie"][pref][nxt] = min(2.0, st["fast_trie"][pref].get(nxt, 0.0) + tr_w)

        primary_tid = variants[0][0]
        for prev_anc in st["sent_anchors"]:
            if prev_anc != primary_tid:
                st["ep_rel"][prev_anc][primary_tid] = min(1.8, st["ep_rel"][prev_anc][primary_tid] + 0.65)
                st["ep_rel"][primary_tid][prev_anc] = min(1.8, st["ep_rel"][primary_tid][prev_anc] + 0.65)
        if primary_tid not in st["sent_anchors"]:
            st["sent_anchors"].append(primary_tid)

    def _build_span_end_map(self, token_ids: Sequence[int]) -> Dict[int, Tuple[Tuple[int, ...], str]]:
        spans = _split_tokens_into_words(token_ids, self._id_to_str)
        return {end_i - 1: (toks, wraw) for _, end_i, toks, wraw in spans}

    @torch.inference_mode()
    def _score_token_sequence_bits(
        self,
        token_ids: Sequence[int],
        score_from_pos: int = 0,
        fast_state: Optional[dict] = None,
    ) -> float:
        """Strictly causal bits for `token_ids[score_from_pos:]` using sliding window `W` + Fast TOI."""
        n = len(token_ids)
        if n == 0 or score_from_pos >= n:
            return 0.0

        st = self._init_fast_state() if fast_state is None else fast_state
        span_ends = self._build_span_end_map(token_ids)

        if fast_state is None and score_from_pos > 0:
            for p in range(score_from_pos):
                self._advance_fast_state_one_token(st, int(token_ids[p]), span_ends, p)

        W = int(self.window_tokens)
        S = int(self.stride_tokens)
        windows: List[Tuple[int, int, int]] = []
        cur = max(score_from_pos, 1)
        total_nats = 0.0

        if score_from_pos == 0:
            total_nats += math.log(float(self.backend.vocab_size))
            self._advance_fast_state_one_token(st, int(token_ids[0]), span_ends, 0)

        while cur < n:
            win_end = min(n, cur + S)
            win_start = max(0, win_end - W)
            windows.append((win_start, win_end, cur))
            cur = win_end

        # Keep batch <= 4 for W <= 512, <= 2 for W >= 1024 to stay comfortably inside 8 GB VRAM
        max_bs = 2 if W >= 1024 else 4
        bs = max(1, min(self.backend.max_batch_size, max_bs))
        inv_ln2 = 1.0 / math.log(2.0)

        for b0 in range(0, len(windows), bs):
            batch_w = windows[b0 : b0 + bs]
            max_len = max(we - ws for ws, we, _ in batch_w)
            pad_id = int(self.backend.tokenizer.pad_token_id)
            inp = torch.full((len(batch_w), max_len), pad_id, dtype=torch.long)
            attn = torch.zeros((len(batch_w), max_len), dtype=torch.long)
            for bi, (ws, we, _) in enumerate(batch_w):
                ln = we - ws
                inp[bi, :ln] = torch.tensor(token_ids[ws:we], dtype=torch.long)
                attn[bi, :ln] = 1
            inp = inp.to(self.backend.device)
            attn = attn.to(self.backend.device)
            self.backend.total_fwd_tokens += int(attn.sum().item())
            out = self.backend.model(input_ids=inp, attention_mask=attn, use_cache=False)
            logits_bf = out.logits

            for bi, (ws, we, sc_start) in enumerate(batch_w):
                local_start = sc_start - ws - 1
                local_end = we - ws - 1
                slice_logits = logits_bf[bi, local_start:local_end, :].float()
                log_probs = F.log_softmax(slice_logits, dim=-1)

                if not self.use_fast_weights:
                    targets = torch.tensor(
                        token_ids[sc_start:we], device=self.backend.device, dtype=torch.long
                    )
                    lp_true = log_probs[torch.arange(len(targets), device=self.backend.device), targets]
                    total_nats -= float(lp_true.sum().item())
                else:
                    max_lps = log_probs.max(dim=-1).values.cpu().numpy()
                    for k, abs_pos in enumerate(range(sc_start, we)):
                        target_tid = int(token_ids[abs_pos])
                        lp_row = log_probs[k]
                        deltas = self._compute_active_deltas(st) if max_lps[k] < -0.083 else {}
                        if deltas:
                            act_ids = list(deltas.keys())
                            pull_ids = [target_tid] + act_ids
                            pull_t = torch.tensor(pull_ids, device=self.backend.device, dtype=torch.long)
                            pulled = lp_row[pull_t].cpu().numpy()
                            lp_target = float(pulled[0])
                            p_act = np.exp(pulled[1:].astype(np.float64))
                            d_arr = np.fromiter((deltas[t] for t in act_ids), dtype=np.float64, count=len(act_ids))
                            z_delta = float(np.sum(p_act * np.expm1(d_arr)))
                            log_z = math.log1p(max(-0.999999, z_delta))
                            lp_fused = lp_target + deltas.get(target_tid, 0.0) - log_z
                            total_nats -= lp_fused
                        else:
                            total_nats -= float(lp_row[target_tid].item())

                        # Strictly causal advance AFTER scoring `target_tid`!
                        self._advance_fast_state_one_token(st, target_tid, span_ends, abs_pos)

            del inp, attn, out, logits_bf

        return float(total_nats * inv_ln2)

    def calibrate_on_validation_text(self, val_text: str) -> dict:
        tok_ids = self.backend.tokenizer.encode(val_text, add_special_tokens=False)
        if len(tok_ids) > 4500:
            tok_ids = tok_ids[:4500]
        n_bytes = len(self.backend.tokenizer.decode(tok_ids).encode("utf-8"))

        slow_bits = self.clone_slow_only()._score_token_sequence_bits(tok_ids, 0)
        best_bits = slow_bits
        best_cfg = (0.0, 0.0, 0.0, 0.0, 0.0)

        candidates = [
            (0.00, 0.20, 0.55, 0.90, 0.00),
            (0.00, 0.35, 0.85, 1.35, 0.05),
            (0.00, 0.50, 1.20, 1.80, 0.08),
            (0.00, 0.20, 1.20, 2.00, 0.05),
            (0.00, 0.30, 1.50, 2.40, 0.08),
            (0.00, 0.15, 0.40, 0.65, 0.00),
        ]
        for cfg in candidates:
            self.beta_sal_short, self.beta_sal_long, self.beta_oov, self.beta_trie, self.beta_rel = cfg
            self.use_fast_weights = True
            b = self._score_token_sequence_bits(tok_ids, 0)
            if b < best_bits:
                best_bits = b
                best_cfg = cfg

        self.beta_sal_short, self.beta_sal_long, self.beta_oov, self.beta_trie, self.beta_rel = best_cfg
        self.use_fast_weights = any(x > 0.0 for x in best_cfg)
        return {
            "val_slow_bpb": round(slow_bits / max(n_bytes, 1), 4),
            "val_hybrid_bpb": round(best_bits / max(n_bytes, 1), 4),
            "best_betas": {
                "short": best_cfg[0],
                "long": best_cfg[1],
                "oov": best_cfg[2],
                "trie": best_cfg[3],
                "rel": best_cfg[4],
            },
        }

    def score_bytes_bits(self, data: bytes) -> float:
        text = data.decode("utf-8", errors="replace")
        tok_ids = self.backend.tokenizer.encode(text, add_special_tokens=False)
        return self._score_token_sequence_bits(tok_ids, score_from_pos=0)

    def score_continuation_bits(self, prefix: bytes, continuation: bytes) -> float:
        pref_str = prefix.decode("utf-8", errors="replace")
        cont_str = continuation.decode("utf-8", errors="replace")
        if self._pref_cache_key == prefix and self._pref_cache_ids is not None:
            pref_ids = self._pref_cache_ids
        else:
            pref_ids = self.backend.tokenizer.encode(pref_str, add_special_tokens=False)
            self._pref_cache_key = prefix
            self._pref_cache_ids = pref_ids
        full_ids = self.backend.tokenizer.encode(pref_str + cont_str, add_special_tokens=False)
        div = 0
        lim = min(len(pref_ids), len(full_ids))
        while div < lim and pref_ids[div] == full_ids[div]:
            div += 1
        if div == len(pref_ids):
            return self._score_token_sequence_bits(full_ids, score_from_pos=div)
        b_full = self._score_token_sequence_bits(full_ids, score_from_pos=div)
        b_pref_tail = self._score_token_sequence_bits(pref_ids, score_from_pos=div)
        return b_full - b_pref_tail

    def sample_passages(self, n: int, seed: int) -> List[str]:
        return []


# =============================================================================
# 3. MODULE B: COMPETING-OBSERVER REASONING ENGINES (FULL RAW RECORD LOGGING!)
# =============================================================================

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval_arith(expr: str) -> Optional[float]:
    expr = expr.strip().replace(",", "").replace("$", "").replace("×", "*").replace("÷", "/")
    expr = re.sub(r"\s+", " ", expr)
    if not expr or len(expr) > 80 or not re.match(r"^[0-9\.\+\-\*\/\(\)\s]+$", expr):
        return None
    try:
        node = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None

    def _ev(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARY:
            return _SAFE_UNARY[type(n.op)](_ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BINOPS:
            a, b = _ev(n.left), _ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 12:
                raise ValueError("exp too large")
            if isinstance(n.op, (ast.Div, ast.FloorDiv)) and abs(b) < 1e-12:
                raise ValueError("div zero")
            return _SAFE_BINOPS[type(n.op)](a, b)
        raise ValueError("unsafe")

    try:
        val = _ev(node)
        return val if math.isfinite(val) else None
    except Exception:
        return None


_EQ_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(\$?\d[\d,]*(?:\.\d+)?(?:\s*[\+\-\*\/×÷]\s*\$?\d[\d,]*(?:\.\d+)?)+)"
    r"\s*=\s*"
    r"(\$?-?\d[\d,]*(?:\.\d+)?)"
    r"(?!\s*[\+\-\*\/×÷%])"
)


def count_chain_arithmetic_contradictions(chain_text: str) -> int:
    errors = 0
    for line in chain_text.splitlines():
        low = line.lower()
        if any(tok in low for tok in ("approx", "about ", "roughly", "round", "≈", "~")):
            continue
        for m in _EQ_RE.finditer(line):
            lhs_val = _safe_eval_arith(m.group(1))
            rhs_val = _safe_eval_arith(m.group(2))
            if lhs_val is None or rhs_val is None:
                continue
            tol = max(0.02, 0.005 * abs(lhs_val))
            if abs(lhs_val - rhs_val) > tol:
                errors += 1
    return errors


def extract_gsm8k_gold(answer_field: str) -> Optional[str]:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_field)
    if not m:
        return None
    try:
        val = float(m.group(1).replace(",", ""))
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        return None


def extract_gsm8k_pred(text: str) -> Optional[str]:
    if not text:
        return None
    m_hash = re.findall(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", text)
    if m_hash:
        raw = m_hash[-1]
    else:
        m_box = re.findall(r"\\boxed\{\$?(-?[\d,]+(?:\.\d+)?)\}", text)
        if m_box:
            raw = m_box[-1]
        else:
            m_ans = re.findall(
                r"(?:final answer|answer is|total is|equals)\s*(?:is|:|=)?\s*\$?(-?[\d,]+(?:\.\d+)?)",
                text,
                flags=re.IGNORECASE,
            )
            if m_ans:
                raw = m_ans[-1]
            else:
                nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
                if not nums:
                    return None
                raw = nums[-1]
    try:
        val = float(raw.replace(",", ""))
        if not math.isfinite(val):
            return None
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        return None


def gsm8k_matches(pred_str: Optional[str], gold_str: Optional[str]) -> bool:
    if pred_str is None or gold_str is None:
        return False
    try:
        return abs(float(pred_str) - float(gold_str)) < 1e-4
    except ValueError:
        return False


def extract_knaves_assignment(text: str, names: Sequence[str]) -> Optional[Tuple[Tuple[str, bool], ...]]:
    if not text:
        return None
    found: Dict[str, bool] = {}
    for line in reversed(text.splitlines()):
        for name in names:
            if name in found:
                continue
            m = re.search(
                rf"\b{re.escape(name)}\b\s*(?:\*{{0,2}})?(?::|=|is\s+a|is\s+an|-|->)\s*(?:\*{{0,2}})?\b(knight|knave)\b",
                line,
                flags=re.IGNORECASE,
            )
            if m:
                found[name] = (m.group(1).lower() == "knight")
    if len(found) != len(names):
        return None
    return tuple((nm, found[nm]) for nm in names)


def format_assignment_str(assign: Tuple[Tuple[str, bool], ...]) -> str:
    return ", ".join(f"{nm} is a {'Knight' if is_k else 'Knave'}" for nm, is_k in assign)


def assignment_to_key(assign: Optional[Tuple[Tuple[str, bool], ...]]) -> Optional[str]:
    if assign is None:
        return None
    return "|".join(f"{nm}:{'K' if is_k else 'V'}" for nm, is_k in assign)


# --- GSM8K Competing-Observer TOI Solver (Full Raw Record + Matched-Slope Ablation) ---

class QwenTOIGSM8KSolver:
    SYS_SOLVER = (
        "You are a careful mathematics problem solver. Solve step by step, "
        "showing each arithmetic calculation clearly, and end your response with "
        "`#### <number>` on the final line."
    )
    SYS_CRITIC = (
        "You are a strict mathematical referee. Check every step of a proposed solution "
        "against the problem statement and identify any misunderstanding or calculation error."
    )

    def __init__(self, backend: QwenBackend, k_observers: int = 8, k_big_baseline: int = 16) -> None:
        self.backend = backend
        self.k = int(k_observers)
        self.k_big = max(int(k_big_baseline), self.k)

    def solve_problem(self, item_id: int, question: str, gold_key: Optional[str], seed: int = 42) -> dict:
        user_p = f"Problem:\n{question}\n\nSolve step by step and end with `#### <final_number>`."
        chat_p = self.backend.format_chat(user_p, self.SYS_SOLVER)

        # 1. Greedy baseline
        s_gr = self.backend.snapshot_counters()
        greedy_txt = self.backend.generate_batch([chat_p], max_new_tokens=384, temperature=0.0)[0]
        stats_greedy = self.backend.delta_counters(s_gr)
        greedy_ans = extract_gsm8k_pred(greedy_txt)

        # 2. Sample K observers first (exact stats for SC@K & TOI proposal pool), then remaining K_big - K!
        s_k = self.backend.snapshot_counters()
        txts_k = self.backend.generate_batch(
            [chat_p] * self.k, max_new_tokens=384, temperature=0.72, top_p=0.92, seed=seed
        )
        stats_k = self.backend.delta_counters(s_k)

        extra_n = self.k_big - self.k
        s_ex = self.backend.snapshot_counters()
        txts_extra = (
            self.backend.generate_batch(
                [chat_p] * extra_n, max_new_tokens=384, temperature=0.72, top_p=0.92, seed=seed + 10007
            )
            if extra_n > 0
            else []
        )
        stats_extra = self.backend.delta_counters(s_ex)

        txts_big = txts_k + txts_extra
        preds_k = [extract_gsm8k_pred(t) for t in txts_k]
        preds_big = [extract_gsm8k_pred(t) for t in txts_big]
        parse_fails_k = sum(1 for p in preds_k if p is None)

        # Equal parse-failure fallback across ALL arms (Referee Report §3!)
        def _majority_equal(ps: Sequence[Optional[str]]) -> Optional[str]:
            valid = [p for p in ps if p is not None]
            return Counter(valid).most_common(1)[0][0] if valid else greedy_ans

        sc_k_ans = _majority_equal(preds_k)
        sc_big_ans = _majority_equal(preds_big)

        ans_to_chains: Dict[str, List[str]] = defaultdict(list)
        for p, t in zip(preds_k, txts_k):
            if p is not None:
                ans_to_chains[p].append(t)

        # Arithmetic check on every chain (separated row!)
        chain_arith_errs = [count_chain_arithmetic_contradictions(t) for t in txts_k]

        s_toi = self.backend.snapshot_counters()
        re_evolved = False
        cand_answers: List[str] = []
        cand_votes: List[int] = []
        e_audit: List[float] = []
        e_debate: List[float] = []
        child_txts: List[str] = []
        child_preds: List[Optional[str]] = []

        if len(ans_to_chains) <= 1:
            only_ans = next(iter(ans_to_chains.keys()), greedy_ans)
            stats_toi_extra = self.backend.delta_counters(s_toi)
            chain_answers_pure = [only_ans] * len(ans_to_chains.get(only_ans, [])) if only_ans is not None else []
            chain_energies_pure = [0.0] * len(chain_answers_pure)
            chain_energies_arith = [
                FROZEN_PHASE8_CONFIG["gsm8k_arith_penalty"] if count_chain_arithmetic_contradictions(c) >= 1 else 0.0
                for c in ans_to_chains.get(only_ans, [])
            ] if only_ans is not None else []
            return {
                "item_id": item_id,
                "seed": seed,
                "gold_key": gold_key,
                "fallback_key": greedy_ans,
                "n_unique": len(ans_to_chains),
                "parse_fails_k": parse_fails_k,
                "greedy": greedy_ans,
                "gibbs_sc_k": sc_k_ans,
                "gibbs_sc_2k": sc_big_ans,
                "argmin_e": only_ans,
                "gibbs_matched": only_ans,
                "toi_droplet_pure": only_ans,
                "toi_droplet_arith": only_ans,
                "n_extinct_pure": 0,
                "n_extinct_arith": 0,
                "re_evolved": False,
                "cand_answers": [only_ans] if only_ans is not None else [],
                "cand_votes": [len(ans_to_chains.get(only_ans, []))] if only_ans is not None else [],
                "e_audit": [0.0] if only_ans is not None else [],
                "e_debate": [0.0] if only_ans is not None else [],
                "chain_answers": chain_answers_pure,
                "chain_energies": chain_energies_pure,
                "chain_energies_arith": chain_energies_arith,
                "preds_k": preds_k,
                "preds_big": preds_big,
                "chain_arith_errs": chain_arith_errs,
                "raw_greedy": greedy_txt,
                "raw_samples_k": txts_k,
                "arm_stats": {
                    "greedy": stats_greedy,
                    "sc_k": stats_k,
                    "sc_2k_extra": stats_extra,
                    "toi_verify_extra": stats_toi_extra,
                },
            }

        ranked = sorted(ans_to_chains.items(), key=lambda kv: (-len(kv[1]), min(len(x) for x in kv[1])))[:4]
        cand_answers = [kv[0] for kv in ranked]
        cand_votes = [len(kv[1]) for kv in ranked]
        cand_reps = [min(kv[1], key=len) for kv in ranked]

        audit_prompts = []
        for ans, rep in zip(cand_answers, cand_reps):
            ap = (
                f"Problem:\n{question}\n\n"
                f"Proposed Solution (Final Answer = {ans}):\n{rep}\n\n"
                f"Carefully verify whether this solution sets up the problem correctly and computes the right answer. "
                f"Be brief (3-5 lines) and end with `VALID: YES` or `VALID: NO`."
            )
            audit_prompts.append(self.backend.format_chat(ap, self.SYS_CRITIC))

        audits = self.backend.generate_batch(audit_prompts, max_new_tokens=160, temperature=0.0)
        verdict_prompts = [
            p + a.rstrip() + "\nIs the proposed solution completely correct (YES or NO)? VALID:"
            for p, a in zip(audit_prompts, audits)
        ]
        audit_scores = self.backend.score_binary_choice_batch(
            verdict_prompts,
            pos_strings=(" YES", "YES", " Yes", "Yes"),
            neg_strings=(" NO", "NO", " No", "No"),
        )
        e_audit = [sc[1] for sc in audit_scores]

        e_debate = [0.0 for _ in cand_answers]
        if len(cand_answers) >= 2:
            a0, r0 = cand_answers[0], cand_reps[0]
            a1, r1 = cand_answers[1], cand_reps[1]
            deb_ab = self.backend.format_chat(
                f"Problem:\n{question}\n\nObserver A (Answer = {a0}):\n{r0}\n\nObserver B (Answer = {a1}):\n{r1}\n\n"
                f"Compare Observer A and Observer B carefully. Pinpoint where they disagree and decide which "
                f"observer followed the problem statement and math correctly. End with `WINNER: A` or `WINNER: B`.",
                self.SYS_CRITIC,
            )
            deb_ba = self.backend.format_chat(
                f"Problem:\n{question}\n\nObserver A (Answer = {a1}):\n{r1}\n\nObserver B (Answer = {a0}):\n{r0}\n\n"
                f"Compare Observer A and Observer B carefully. Pinpoint where they disagree and decide which "
                f"observer followed the problem statement and math correctly. End with `WINNER: A` or `WINNER: B`.",
                self.SYS_CRITIC,
            )
            deb_outs = self.backend.generate_batch([deb_ab, deb_ba], max_new_tokens=160, temperature=0.0)
            deb_vp = [
                deb_ab + deb_outs[0].rstrip() + "\nFinal choice (A or B): WINNER:",
                deb_ba + deb_outs[1].rstrip() + "\nFinal choice (A or B): WINNER:",
            ]
            s_ab, s_ba = self.backend.score_binary_choice_batch(deb_vp, pos_strings=(" A", "A"), neg_strings=(" B", "B"))
            p_cand0 = 0.5 * (s_ab[0] + (1.0 - s_ba[0]))
            p_cand1 = 1.0 - p_cand0
            e_debate[0] = -math.log(max(p_cand0, 1e-4))
            e_debate[1] = -math.log(max(p_cand1, 1e-4))
            for idx in range(2, len(cand_answers)):
                e_debate[idx] = 0.70

        if min(e_audit) > FROZEN_PHASE8_CONFIG["gsm8k_re_evol_thresh"]:
            re_evolved = True
            child_p = self.backend.format_chat(
                f"Problem:\n{question}\n\nAn earlier attempt proposed {cand_answers[0]}, but a referee noted:\n{audits[0]}\n\n"
                f"Write a fresh, corrected step-by-step solution that avoids this mistake and ends with `#### <number>`.",
                self.SYS_SOLVER,
            )
            child_txts = self.backend.generate_batch(
                [child_p, child_p], max_new_tokens=384, temperature=0.45, top_p=0.9, seed=seed + 999
            )
            for ct in child_txts:
                cp = extract_gsm8k_pred(ct)
                child_preds.append(cp)
                if cp is None:
                    continue
                if cp in cand_answers:
                    ci = cand_answers.index(cp)
                    cand_votes[ci] += 1
                    ans_to_chains[cp].append(ct)
                else:
                    ap_c = self.backend.format_chat(
                        f"Problem:\n{question}\n\nProposed Solution (Final Answer = {cp}):\n{ct}\n\n"
                        f"Verify step by step and end with `VALID: YES` or `VALID: NO`.",
                        self.SYS_CRITIC,
                    )
                    au_c = self.backend.generate_batch([ap_c], max_new_tokens=140, temperature=0.0)[0]
                    vp_c = ap_c + au_c.rstrip() + "\nIs the proposed solution completely correct (YES or NO)? VALID:"
                    sc_c = self.backend.score_binary_choice_batch(
                        [vp_c], pos_strings=(" YES", "YES", " Yes", "Yes"), neg_strings=(" NO", "NO", " No", "No")
                    )[0]
                    cand_answers.append(cp)
                    cand_votes.append(1)
                    e_audit.append(sc_c[1])
                    e_debate.append(0.55)
                    ans_to_chains[cp].append(ct)

        stats_toi_extra = self.backend.delta_counters(s_toi)

        w_aud = FROZEN_PHASE8_CONFIG["gsm8k_w_audit"]
        w_deb = FROZEN_PHASE8_CONFIG["gsm8k_w_debate"]
        ans_to_scrutiny_e = {a: w_aud * ea + w_deb * ed for a, ea, ed in zip(cand_answers, e_audit, e_debate)}
        fallback_e = max(ans_to_scrutiny_e.values()) + 1.0

        chain_answers_pure: List[str] = []
        chain_energies_pure: List[float] = []
        chain_energies_arith: List[float] = []
        pen = FROZEN_PHASE8_CONFIG["gsm8k_arith_penalty"]
        for a, chains in ans_to_chains.items():
            base_e = ans_to_scrutiny_e.get(a, fallback_e)
            for ch in chains:
                chain_answers_pure.append(a)
                chain_energies_pure.append(base_e)
                n_err = count_chain_arithmetic_contradictions(ch)
                chain_energies_arith.append(base_e + (pen if n_err >= 1 else 0.0))

        beta_m = FROZEN_PHASE8_CONFIG["gsm8k_beta_matched"]
        argmin_ans = score_weighting_rule_on_item(chain_answers_pure, chain_energies_pure, "argmin")
        gibbs_matched_ans = score_weighting_rule_on_item(chain_answers_pure, chain_energies_pure, "gibbs", beta=beta_m)
        w_toi_pure, diag_pure = toi_droplet_weights(chain_energies_pure, beta=beta_m, nu=0.5)
        w_arith, diag_arith = toi_droplet_weights(chain_energies_arith, beta=beta_m, nu=0.5)

        m_tp: Dict[str, float] = defaultdict(float)
        m_ta: Dict[str, float] = defaultdict(float)
        for a, wtp, wta in zip(chain_answers_pure, w_toi_pure, w_arith):
            m_tp[a] += float(wtp)
            m_ta[a] += float(wta)
        toi_pure_ans = max(m_tp.items(), key=lambda kv: kv[1])[0]
        toi_arith_ans = max(m_ta.items(), key=lambda kv: kv[1])[0]

        return {
            "item_id": item_id,
            "seed": seed,
            "gold_key": gold_key,
            "fallback_key": greedy_ans,
            "n_unique": len(cand_answers),
            "parse_fails_k": parse_fails_k,
            "greedy": greedy_ans,
            "gibbs_sc_k": sc_k_ans,
            "gibbs_sc_2k": sc_big_ans,
            "argmin_e": argmin_ans,
            "gibbs_matched": gibbs_matched_ans,
            "toi_droplet_pure": toi_pure_ans,
            "toi_droplet_arith": toi_arith_ans,
            "n_extinct_pure": diag_pure["n_extinct"],
            "n_extinct_arith": diag_arith["n_extinct"],
            "re_evolved": re_evolved,
            "cand_answers": cand_answers,
            "cand_votes": cand_votes,
            "e_audit": [round(x, 4) for x in e_audit],
            "e_debate": [round(x, 4) for x in e_debate],
            "chain_answers": chain_answers_pure,
            "chain_energies": [round(x, 4) for x in chain_energies_pure],
            "chain_energies_arith": [round(x, 4) for x in chain_energies_arith],
            "preds_k": preds_k,
            "preds_big": preds_big,
            "child_preds": child_preds,
            "chain_arith_errs": chain_arith_errs,
            "raw_greedy": greedy_txt,
            "raw_samples_k": txts_k,
            "arm_stats": {
                "greedy": stats_greedy,
                "sc_k": stats_k,
                "sc_2k_extra": stats_extra,
                "toi_verify_extra": stats_toi_extra,
            },
        }


# --- Knights & Knaves (N = 3..6) With Critic-Only, Chance, Equal Prompt Rules & SC@Matched ---

@dataclass
class KnavesPuzzle:
    n_agents: int
    names: Tuple[str, ...]
    statements: Tuple[Tuple[str, str], ...]
    gold_assignment: Tuple[Tuple[str, bool], ...]
    prompt_text: str


def generate_knaves_suite(
    counts_by_n: Dict[int, int] = None,
    seed: int = 42,
) -> List[KnavesPuzzle]:
    """Generate freshly synthesized, guaranteed-unique-solution Knights & Knaves puzzles (`N = 3..6`)."""
    if counts_by_n is None:
        counts_by_n = {3: 15, 4: 15, 5: 15, 6: 15}
    rng = np.random.default_rng(seed)
    name_pool = [
        "Alice", "Bob", "Carol", "Dave", "Eve", "Frank",
        "Grace", "Henry", "Iris", "Jack", "Kate", "Leo",
    ]
    puzzles: List[KnavesPuzzle] = []

    def _eval_claim(claim: tuple, assign: Tuple[bool, ...]) -> bool:
        kind = claim[0]
        if kind == "single":
            return assign[claim[1]] == claim[2]
        if kind == "and":
            return (assign[claim[1]] == claim[2]) and (assign[claim[3]] == claim[4])
        if kind == "or":
            return (assign[claim[1]] == claim[2]) or (assign[claim[3]] == claim[4])
        if kind == "iff":
            return (assign[claim[1]] == assign[claim[2]]) if claim[3] else (assign[claim[1]] != assign[claim[2]])
        if kind == "implies":
            return (not (assign[claim[1]] == claim[2])) or (assign[claim[3]] == claim[4])
        raise ValueError(kind)

    def _render_claim(claim: tuple, names: Sequence[str]) -> str:
        role = lambda b: "a knight" if b else "a knave"
        kind = claim[0]
        if kind == "single":
            return f"{names[claim[1]]} is {role(claim[2])}."
        if kind == "and":
            return f"{names[claim[1]]} is {role(claim[2])} and {names[claim[3]]} is {role(claim[4])}."
        if kind == "or":
            return f"Either {names[claim[1]]} is {role(claim[2])} or {names[claim[3]]} is {role(claim[4])} (or both)."
        if kind == "iff":
            if claim[3]:
                return f"{names[claim[1]]} and {names[claim[2]]} are of the same type (both knights or both knaves)."
            return f"{names[claim[1]]} and {names[claim[2]]} are of different types (one is a knight and the other is a knave)."
        if kind == "implies":
            return f"If {names[claim[1]]} is {role(claim[2])}, then {names[claim[3]]} is {role(claim[4])}."
        raise ValueError(kind)

    for n, target_count in sorted(counts_by_n.items()):
        made = 0
        attempts = 0
        seen_sigs = set()
        while made < target_count and attempts < target_count * 400:
            attempts += 1
            perm = rng.choice(len(name_pool), size=n, replace=False)
            names = tuple(name_pool[int(i)] for i in sorted(perm))
            true_assign = tuple(bool(x) for x in rng.integers(0, 2, size=n))
            if all(true_assign) or not any(true_assign):
                continue

            claims = []
            ok_gen = True
            for sp in range(n):
                others = [j for j in range(n) if j != sp]
                found_c = None
                for _ in range(30):
                    kind = str(rng.choice(["and", "or", "iff", "implies", "single"], p=[0.24, 0.24, 0.24, 0.20, 0.08]))
                    if kind == "single":
                        j = int(rng.choice(others))
                        c = ("single", j, bool(rng.integers(0, 2)))
                    elif kind in ("and", "or", "implies"):
                        j1, j2 = [int(x) for x in rng.choice(n, size=2, replace=False)]
                        if j1 == sp and j2 == sp:
                            continue
                        c = (kind, j1, bool(rng.integers(0, 2)), j2, bool(rng.integers(0, 2)))
                    else:
                        j1, j2 = [int(x) for x in rng.choice(n, size=2, replace=False)]
                        c = ("iff", j1, j2, bool(rng.integers(0, 2)))
                    if _eval_claim(c, true_assign) == true_assign[sp]:
                        found_c = c
                        break
                if found_c is None:
                    ok_gen = False
                    break
                claims.append(found_c)

            if not ok_gen:
                continue

            sols = []
            for mask in range(1 << n):
                cand = tuple(bool((mask >> b) & 1) for b in range(n))
                if all(_eval_claim(claims[sp], cand) == cand[sp] for sp in range(n)):
                    sols.append(cand)
                    if len(sols) > 1:
                        break
            if len(sols) != 1 or sols[0] != true_assign:
                continue

            stmts = tuple((names[sp], _render_claim(claims[sp], names)) for sp in range(n))
            sig = tuple(s for _, s in stmts)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)

            lines = [
                f"On an island, every inhabitant is either a Knight (who ALWAYS tells the truth) "
                f"or a Knave (who ALWAYS lies). You meet {n} inhabitants: {', '.join(names)}.",
                "",
                "They make the following statements:",
            ]
            for nm, st in stmts:
                lines.append(f"- {nm} says: \"{st}\"")
            lines.append("")
            lines.append(
                "Determine whether each person is a Knight or a Knave. "
                "Show your reasoning clearly, then end with one line per person in the exact format:\n"
                + "\n".join(f"{nm}: Knight or Knave" for nm in names)
            )
            puzzles.append(
                KnavesPuzzle(
                    n_agents=n,
                    names=names,
                    statements=stmts,
                    gold_assignment=tuple(zip(names, true_assign)),
                    prompt_text="\n".join(lines),
                )
            )
            made += 1

    return puzzles


class QwenTOIKnavesSolver:
    """Knights & Knaves Engine: LLM-as-Sentence-Evaluator inside a Per-Speaker Consistency Checker.

    Referee Report §4.3 Controls Built Directly In:
      - Equal logic examples given to BOTH `SYS_SOLVER` AND `SYS_CRITIC` (zero prompt tutoring asymmetry!).
      - Equal parse-failure fallback across ALL arms + logged `parse_fails` & `n_truncated` (`max_new_tokens=512`).
      - Compute-matched `SC@K_big` (e.g., `K_big = 32`) alongside `SC@K` (`K = 8`) and `Greedy`.
      - `Critic-Only` controls: `critic_only_random_k` (K random non-trivial assignments, zero LLM solver calls!)
        and `critic_only_all_2n` (all `2^N - 2` non-trivial assignments for `N <= 4`!).
      - Slope-matched `Gibbs (beta = 2 / r_H)`, `Self-Dual TOI Droplet (nu = 1/2)`, and `argmin E`,
        plus complete raw per-item records for full offline `nu`-sweep & McNemar testing!
    """

    # Shared worked logic rules given identically to BOTH Solver and Critic (Referee Report §4.3!)
    _SHARED_LOGIC_RULES = (
        "Logic rules for evaluating statements against a Knight/Knave table:\n"
        "1) If Table has Tom=Knave, the sentence \"Tom is a knave.\" is TRUE (it matches the table).\n"
        "2) If Table has Tom=Knave, Sam=Knight, \"Tom is a knight and Sam is a knight.\" is FALSE (FALSE and TRUE = FALSE).\n"
        "3) If Table has Tom=Knave, Sam=Knave, \"If Tom is a knight, then Sam is a knight.\" is TRUE ('If P then Q' with P=FALSE is ALWAYS TRUE).\n"
        "4) Knights ALWAYS make TRUE statements; Knaves ALWAYS make FALSE statements."
    )

    SYS_SOLVER = (
        "You are an expert formal logician. Knights ALWAYS tell the truth; Knaves ALWAYS lie.\n"
        + _SHARED_LOGIC_RULES
        + "\nReason carefully and finish with each person's identity on its own line (`Name: Knight` or `Name: Knave`)."
    )

    SYS_CRITIC = (
        "You evaluate whether a single descriptive sentence matches a given table of types (Knight or Knave). "
        "Treat 'Knight' and 'Knave' purely as two labels.\n"
        + _SHARED_LOGIC_RULES
    )

    def __init__(self, backend: QwenBackend, k_observers: int = 8, k_big_baseline: int = 32) -> None:
        self.backend = backend
        self.k = int(k_observers)
        self.k_big = max(int(k_big_baseline), self.k)

    def _verify_candidates_pure_qwen(
        self,
        puzzle: KnavesPuzzle,
        candidates: Sequence[Tuple[Tuple[str, bool], ...]],
    ) -> Tuple[List[float], List[List[Tuple[str, str, float]]]]:
        """LLM-as-sentence-evaluator inside a per-speaker consistency checker (no external SAT solver)."""
        prompts: List[str] = []
        meta: List[Tuple[int, int, bool]] = []
        for ci, assign in enumerate(candidates):
            table_txt = ", ".join(f"{nm}={'Knight' if is_k else 'Knave'}" for nm, is_k in assign)
            assign_dict = dict(assign)
            for si, (sp_name, stmt) in enumerate(puzzle.statements):
                sp_is_knight = bool(assign_dict[sp_name])
                vp = (
                    f"Table: {table_txt}.\n"
                    f"Sentence: \"{stmt}\"\n"
                    f"Evaluate each clause strictly against the Table, then end with `TRUTH: TRUE` or `TRUTH: FALSE`."
                )
                prompts.append(self.backend.format_chat(vp, self.SYS_CRITIC))
                meta.append((ci, si, sp_is_knight))

        if not prompts:
            return [], []

        audits = self.backend.generate_batch(prompts, max_new_tokens=140, temperature=0.0)
        verdict_prompts = [
            p + a.rstrip() + "\nFinal label (TRUE or FALSE): TRUTH:"
            for p, a in zip(prompts, audits)
        ]
        scores = self.backend.score_binary_choice_batch(
            verdict_prompts,
            pos_strings=(" TRUE", "TRUE", " True", "True"),
            neg_strings=(" FALSE", "FALSE", " False", "False"),
        )

        cand_energies = [0.0 for _ in candidates]
        cand_details: List[List[Tuple[str, str, float]]] = [[] for _ in candidates]
        for (ci, si, sp_is_knight), (p_true, _), _ in zip(meta, scores, audits):
            p_cons = p_true if sp_is_knight else (1.0 - p_true)
            e_nats = max(0.0, -math.log(max(p_cons, 1e-6)))
            cand_energies[ci] += e_nats
            sp_name, stmt = puzzle.statements[si]
            expected = "TRUE (Knight)" if sp_is_knight else "FALSE (Knave)"
            observed = "TRUE" if p_true >= 0.5 else "FALSE"
            cand_details[ci].append(
                (sp_name, f"\"{stmt}\" evaluated as {observed}, but {sp_name} must speak {expected}", e_nats)
            )
        return cand_energies, cand_details

    def _verify_candidates_multi_puzzle(
        self,
        puzzles: Sequence[KnavesPuzzle],
        cands_per_puzzle: Sequence[Sequence[Tuple[Tuple[str, bool], ...]]],
    ) -> Tuple[List[List[float]], List[List[List[Tuple[str, str, float]]]], List[dict]]:
        """Batch-verify candidates across MULTIPLE puzzles simultaneously (6x-10x faster on GH200!)."""
        prompts: List[str] = []
        meta: List[Tuple[int, int, int, bool]] = []  # (pz_i, cand_i, sp_i, sp_is_knight)
        for pi, (pz, cands) in enumerate(zip(puzzles, cands_per_puzzle)):
            for ci, assign in enumerate(cands):
                table_txt = ", ".join(f"{nm}={'Knight' if is_k else 'Knave'}" for nm, is_k in assign)
                assign_dict = dict(assign)
                for si, (sp_name, stmt) in enumerate(pz.statements):
                    sp_is_knight = bool(assign_dict[sp_name])
                    vp = (
                        f"Table: {table_txt}.\n"
                        f"Sentence: \"{stmt}\"\n"
                        f"Evaluate each clause strictly against the Table, then end with `TRUTH: TRUE` or `TRUTH: FALSE`."
                    )
                    prompts.append(self.backend.format_chat(vp, self.SYS_CRITIC))
                    meta.append((pi, ci, si, sp_is_knight))

        all_energies = [[0.0 for _ in cands] for cands in cands_per_puzzle]
        all_details: List[List[List[Tuple[str, str, float]]]] = [[[] for _ in cands] for cands in cands_per_puzzle]
        per_pz_stats = [{"fwd_tokens": 0, "gen_tokens": 0, "n_truncated": 0, "elapsed_s": 0.0} for _ in puzzles]
        if not prompts:
            return all_energies, all_details, per_pz_stats

        audits, audit_metas = self.backend.generate_batch_with_meta(prompts, max_new_tokens=140, temperature=0.0)
        verdict_prompts = [
            p + a.rstrip() + "\nFinal label (TRUE or FALSE): TRUTH:"
            for p, a in zip(prompts, audits)
        ]
        t_sc = time.time()
        scores = self.backend.score_binary_choice_batch(
            verdict_prompts,
            pos_strings=(" TRUE", "TRUE", " True", "True"),
            neg_strings=(" FALSE", "FALSE", " False", "False"),
        )
        per_sc_dt = (time.time() - t_sc) / max(1, len(verdict_prompts))

        for (pi, ci, si, sp_is_knight), (p_true, _), am in zip(meta, scores, audit_metas):
            p_cons = p_true if sp_is_knight else (1.0 - p_true)
            e_nats = max(0.0, -math.log(max(p_cons, 1e-6)))
            all_energies[pi][ci] += e_nats
            sp_name, stmt = puzzles[pi].statements[si]
            expected = "TRUE (Knight)" if sp_is_knight else "FALSE (Knave)"
            observed = "TRUE" if p_true >= 0.5 else "FALSE"
            all_details[pi][ci].append(
                (sp_name, f"\"{stmt}\" evaluated as {observed}, but {sp_name} must speak {expected}", e_nats)
            )
            st = per_pz_stats[pi]
            st["fwd_tokens"] += am["fwd_tokens"]
            st["gen_tokens"] += am["gen_tokens"]
            st["n_truncated"] += am["n_truncated"]
            st["elapsed_s"] = round(st["elapsed_s"] + am["elapsed_s"] + per_sc_dt, 3)

        return all_energies, all_details, per_pz_stats

    def solve_puzzles_batched(
        self,
        item_ids: Sequence[int],
        puzzles: Sequence[KnavesPuzzle],
        seeds: Sequence[int],
    ) -> List[dict]:
        """Exact multi-puzzle batched solver matching `solve_puzzle` mathematically (6x-10x faster on GH200!)."""
        m = len(puzzles)
        if m == 0:
            return []
        if m == 1:
            return [self.solve_puzzle(item_ids[0], puzzles[0], seed=seeds[0])]

        def _sum_metas(ms: Sequence[dict]) -> dict:
            return {
                "fwd_tokens": sum(x["fwd_tokens"] for x in ms),
                "gen_tokens": sum(x["gen_tokens"] for x in ms),
                "n_truncated": sum(x["n_truncated"] for x in ms),
                "elapsed_s": round(sum(x["elapsed_s"] for x in ms), 3),
            }

        def _add_stats(a: dict, b: dict) -> dict:
            return {
                "fwd_tokens": a["fwd_tokens"] + b["fwd_tokens"],
                "gen_tokens": a["gen_tokens"] + b["gen_tokens"],
                "n_truncated": a["n_truncated"] + b["n_truncated"],
                "elapsed_s": round(a["elapsed_s"] + b["elapsed_s"], 3),
            }

        chat_ps = [self.backend.format_chat(pz.prompt_text, self.SYS_SOLVER) for pz in puzzles]

        # 1. Batched Greedy across all M puzzles in ONE call!
        greedy_txts, greedy_metas = self.backend.generate_batch_with_meta(
            chat_ps, max_new_tokens=512, temperature=0.0
        )

        # 2. Batched K samples across all M puzzles (`M * K` sequences!)
        prompts_k = [p for p in chat_ps for _ in range(self.k)]
        txts_k_flat, metas_k_flat = self.backend.generate_batch_with_meta(
            prompts_k, max_new_tokens=512, temperature=0.78, top_p=0.92, seed=seeds[0]
        )

        # 3. Batched extra (`K_big - K`) samples across all M puzzles!
        extra_n = self.k_big - self.k
        if extra_n > 0:
            prompts_ex = [p for p in chat_ps for _ in range(extra_n)]
            txts_ex_flat, metas_ex_flat = self.backend.generate_batch_with_meta(
                prompts_ex, max_new_tokens=512, temperature=0.78, top_p=0.92, seed=seeds[0] + 10007
            )
        else:
            txts_ex_flat, metas_ex_flat = [], []

        # Parse per puzzle
        greedy_ans_list = [extract_knaves_assignment(t, pz.names) for t, pz in zip(greedy_txts, puzzles)]
        greedy_keys = [assignment_to_key(a) for a in greedy_ans_list]
        txts_k_per = [txts_k_flat[i * self.k : (i + 1) * self.k] for i in range(m)]
        stats_k_per = [_sum_metas(metas_k_flat[i * self.k : (i + 1) * self.k]) for i in range(m)]
        txts_ex_per = [txts_ex_flat[i * extra_n : (i + 1) * extra_n] for i in range(m)] if extra_n > 0 else [[] for _ in range(m)]
        stats_ex_per = [_sum_metas(metas_ex_flat[i * extra_n : (i + 1) * extra_n]) for i in range(m)] if extra_n > 0 else [{"fwd_tokens": 0, "gen_tokens": 0, "n_truncated": 0, "elapsed_s": 0.0} for _ in range(m)]

        preds_k_per = [[extract_knaves_assignment(t, pz.names) for t in ts] for ts, pz in zip(txts_k_per, puzzles)]
        preds_big_per = [
            pk + [extract_knaves_assignment(t, pz.names) for t in te]
            for pk, te, pz in zip(preds_k_per, txts_ex_per, puzzles)
        ]

        # 4. Batched Critic-Only Random-K across all M puzzles!
        all_nontriv_per = []
        rand_cands_per = []
        for i, pz in enumerate(puzzles):
            n = pz.n_agents
            rng = np.random.default_rng(seeds[i] + 5555)
            all_nt = [tuple((pz.names[b], bool((mask >> b) & 1)) for b in range(n)) for mask in range(1, (1 << n) - 1)]
            ridx = rng.choice(len(all_nt), size=min(self.k, len(all_nt)), replace=False)
            all_nontriv_per.append(all_nt)
            rand_cands_per.append([all_nt[int(j)] for j in ridx])

        e_rand_per, _, stats_cr_per = self._verify_candidates_multi_puzzle(puzzles, rand_cands_per)

        # 5. Batched Critic-Only All-2^N for N <= 4 (reusing Random-K cache!)
        eval_caches = [
            {c: e for c, e in zip(rc, er)} for rc, er in zip(rand_cands_per, e_rand_per)
        ]
        missing_2n_per = [
            [c for c in all_nt if c not in ec] if pz.n_agents <= 4 else []
            for pz, all_nt, ec in zip(puzzles, all_nontriv_per, eval_caches)
        ]
        e_m2n_per, _, stats_c2n_per = self._verify_candidates_multi_puzzle(puzzles, missing_2n_per)
        for ec, mc, em in zip(eval_caches, missing_2n_per, e_m2n_per):
            for c, e in zip(mc, em):
                ec[c] = e

        # 6. Batched TOI Critic over initial K-observer unique candidates across all M puzzles!
        vote_counts_per = []
        cands_per = []
        for i in range(m):
            vc: Counter = Counter(p for p in preds_k_per[i] if p is not None)
            if not vc and greedy_ans_list[i] is not None:
                vc[greedy_ans_list[i]] = 1
            vote_counts_per.append(vc)
            cands_per.append([a for a, _ in vc.most_common(6)])

        e_scr_per, det_per, stats_toi_per = self._verify_candidates_multi_puzzle(puzzles, cands_per)

        # 7. Batched Mutual-Horizon-Extinction Re-Evolution across triggered puzzles!
        re_evolved_per = [False] * m
        child_prompts: List[str] = []
        child_owner: List[int] = []
        for i, pz in enumerate(puzzles):
            if not cands_per[i]:
                continue
            ext_thresh = FROZEN_PHASE8_CONFIG["knaves_re_evol_per_agent"] * float(pz.n_agents)
            if min(e_scr_per[i]) > ext_thresh:
                re_evolved_per[i] = True
                best_idx = int(np.argmin(e_scr_per[i]))
                best_cand = cands_per[i][best_idx]
                worst_checks = sorted(det_per[i][best_idx], key=lambda x: -x[2])[:2]
                critique_lines = "\n".join(
                    f"- Contradiction on {sp} (energy={en:.2f}): {msg}" for sp, msg, en in worst_checks
                )
                cp = self.backend.format_chat(
                    f"{pz.prompt_text}\n\n"
                    f"Previous Observer Hypothesis:\n{format_assignment_str(best_cand)}\n\n"
                    f"Peer Critic Report (why that hypothesis failed):\n{critique_lines}\n\n"
                    f"Use this contradiction to deduce the EXACT corrected assignment where EVERY speaker is consistent. "
                    f"End with one line per person (`Name: Knight` or `Name: Knave`).",
                    self.SYS_SOLVER,
                )
                for _ in range(4):
                    child_prompts.append(cp)
                    child_owner.append(i)

        child_keys_per: List[List[Optional[str]]] = [[] for _ in range(m)]
        new_cands_per: List[List[Tuple[Tuple[str, bool], ...]]] = [[] for _ in range(m)]
        if child_prompts:
            c_txts, c_metas = self.backend.generate_batch_with_meta(
                child_prompts, max_new_tokens=512, temperature=0.68, top_p=0.92, seed=seeds[0] + 777
            )
            for ct, cm, pi in zip(c_txts, c_metas, child_owner):
                stats_toi_per[pi] = _add_stats(stats_toi_per[pi], cm)
                ca = extract_knaves_assignment(ct, puzzles[pi].names)
                child_keys_per[pi].append(assignment_to_key(ca))
                if ca is not None:
                    vote_counts_per[pi][ca] += 1
                    if ca not in cands_per[pi] and ca not in new_cands_per[pi]:
                        new_cands_per[pi].append(ca)

            e_new_per, d_new_per, st_new_per = self._verify_candidates_multi_puzzle(puzzles, new_cands_per)
            for i in range(m):
                stats_toi_per[i] = _add_stats(stats_toi_per[i], st_new_per[i])
                if new_cands_per[i]:
                    cands_per[i].extend(new_cands_per[i])
                    e_scr_per[i].extend(e_new_per[i])
                    det_per[i].extend(d_new_per[i])

        # 8. Assemble exact per-puzzle JSONL records!
        beta_m = FROZEN_PHASE8_CONFIG["knaves_beta_matched"]
        records: List[dict] = []
        for i, pz in enumerate(puzzles):
            n = pz.n_agents
            gold_key = assignment_to_key(pz.gold_assignment)
            gk = greedy_keys[i]

            def _maj_eq(ps):
                valid = [assignment_to_key(p) for p in ps if p is not None]
                return Counter(valid).most_common(1)[0][0] if valid else gk

            sc_k_key = _maj_eq(preds_k_per[i])
            sc_16_key = _maj_eq(preds_big_per[i][: min(16, len(preds_big_per[i]))])
            sc_big_key = _maj_eq(preds_big_per[i])
            cr_key = assignment_to_key(rand_cands_per[i][int(np.argmin(e_rand_per[i]))])
            c2n_key = (
                assignment_to_key(min(all_nontriv_per[i], key=lambda c: eval_caches[i][c]))
                if n <= 4
                else None
            )

            if not cands_per[i]:
                argmin_key = gibbs_matched_key = toi_pure_key = gk
                all_chain_keys: List[str] = []
                chain_e: List[float] = []
                cand_e_map: Dict[str, float] = {}
                n_ext = 0
                min_e = float("inf")
            else:
                cand_e_map = {assignment_to_key(c): float(e) for c, e in zip(cands_per[i], e_scr_per[i])}
                all_chain_keys = [
                    assignment_to_key(p)
                    for p in preds_k_per[i]
                    if p is not None and assignment_to_key(p) in cand_e_map
                ]
                if re_evolved_per[i]:
                    for ck in child_keys_per[i]:
                        if ck is not None and ck in cand_e_map:
                            all_chain_keys.append(ck)
                if not all_chain_keys and gk in cand_e_map:
                    all_chain_keys = [gk]
                chain_e = [cand_e_map[k] for k in all_chain_keys]
                argmin_key = score_weighting_rule_on_item(all_chain_keys, chain_e, "argmin")
                gibbs_matched_key = score_weighting_rule_on_item(all_chain_keys, chain_e, "gibbs", beta=beta_m)
                w_toi, diag_toi = toi_droplet_weights(chain_e, beta=beta_m, nu=0.5)
                mass_toi: Dict[str, float] = defaultdict(float)
                for k_ans, wt in zip(all_chain_keys, w_toi):
                    mass_toi[k_ans] += float(wt)
                toi_pure_key = max(mass_toi.items(), key=lambda kv: kv[1])[0]
                n_ext = diag_toi["n_extinct"]
                min_e = round(float(min(e_scr_per[i])), 4)

            records.append(
                {
                    "item_id": item_ids[i],
                    "n_agents": n,
                    "seed": seeds[i],
                    "gold_key": gold_key,
                    "fallback_key": gk,
                    "chance_prob": round(1.0 / float((1 << n) - 2), 5),
                    "parse_fails_k": sum(1 for p in preds_k_per[i] if p is None),
                    "parse_fails_big": sum(1 for p in preds_big_per[i] if p is None),
                    "greedy": gk,
                    "gibbs_sc_k": sc_k_key,
                    "gibbs_sc_16": sc_16_key,
                    "gibbs_sc_big": sc_big_key,
                    "critic_only_random_k": cr_key,
                    "critic_only_all_2n": c2n_key,
                    "argmin_e": argmin_key,
                    "gibbs_matched": gibbs_matched_key,
                    "toi_droplet_pure": toi_pure_key,
                    "n_unique": len(cands_per[i]),
                    "n_extinct": n_ext,
                    "re_evolved": re_evolved_per[i],
                    "min_scrutiny_e": min_e if math.isfinite(min_e) else None,
                    "chain_answers": all_chain_keys,
                    "chain_energies": [round(x, 4) for x in chain_e],
                    "cand_energies": {k: round(v, 4) for k, v in cand_e_map.items()},
                    "preds_k": [assignment_to_key(p) for p in preds_k_per[i]],
                    "preds_big": [assignment_to_key(p) for p in preds_big_per[i]],
                    "child_preds": child_keys_per[i],
                    "arm_stats": {
                        "greedy": greedy_metas[i],
                        "sc_k": stats_k_per[i],
                        "sc_big_extra": stats_ex_per[i],
                        "critic_only_random_k": stats_cr_per[i],
                        "critic_only_all_2n": stats_c2n_per[i],
                        "toi_verify_extra": stats_toi_per[i],
                    },
                }
            )
        return records

    def solve_puzzle(self, item_id: int, puzzle: KnavesPuzzle, seed: int = 42) -> dict:
        chat_p = self.backend.format_chat(puzzle.prompt_text, self.SYS_SOLVER)
        gold_key = assignment_to_key(puzzle.gold_assignment)
        n = puzzle.n_agents
        chance_prob = 1.0 / float((1 << n) - 2)

        # 1. Greedy baseline (max_new_tokens=512 so N=6 is not unfairly truncated!)
        s_gr = self.backend.snapshot_counters()
        greedy_txt = self.backend.generate_batch([chat_p], max_new_tokens=512, temperature=0.0)[0]
        stats_greedy = self.backend.delta_counters(s_gr)
        greedy_ans = extract_knaves_assignment(greedy_txt, puzzle.names)
        greedy_key = assignment_to_key(greedy_ans)

        # 2. Sample K observers (shared by SC@K & TOI), then remaining K_big - K for SC@K_big!
        s_k = self.backend.snapshot_counters()
        txts_k = self.backend.generate_batch(
            [chat_p] * self.k, max_new_tokens=512, temperature=0.78, top_p=0.92, seed=seed
        )
        stats_k = self.backend.delta_counters(s_k)

        extra_n = self.k_big - self.k
        s_ex = self.backend.snapshot_counters()
        txts_extra = (
            self.backend.generate_batch(
                [chat_p] * extra_n, max_new_tokens=512, temperature=0.78, top_p=0.92, seed=seed + 10007
            )
            if extra_n > 0
            else []
        )
        stats_extra = self.backend.delta_counters(s_ex)

        txts_big = txts_k + txts_extra
        preds_k = [extract_knaves_assignment(t, puzzle.names) for t in txts_k]
        preds_big = [extract_knaves_assignment(t, puzzle.names) for t in txts_big]
        parse_fails_k = sum(1 for p in preds_k if p is None)
        parse_fails_big = sum(1 for p in preds_big if p is None)

        # Equal parse-failure fallback across ALL arms (Referee Report §3!)
        def _maj_equal(ps: Sequence[Optional[Tuple[Tuple[str, bool], ...]]]) -> Optional[str]:
            valid = [assignment_to_key(p) for p in ps if p is not None]
            return Counter(valid).most_common(1)[0][0] if valid else greedy_key

        sc_k_key = _maj_equal(preds_k)
        sc_16_key = _maj_equal(preds_big[: min(16, len(preds_big))])
        sc_big_key = _maj_equal(preds_big)

        # --- CRITIC-ONLY CONTROLS (Referee Report §4.3!) ---
        # (a) Critic-Only on K random non-trivial assignments (zero LLM solver rollouts!)
        rng = np.random.default_rng(seed + 5555)
        all_nontrivial: List[Tuple[Tuple[str, bool], ...]] = [
            tuple((puzzle.names[b], bool((mask >> b) & 1)) for b in range(n))
            for mask in range(1, (1 << n) - 1)
        ]
        rand_idx = rng.choice(len(all_nontrivial), size=min(self.k, len(all_nontrivial)), replace=False)
        rand_cands = [all_nontrivial[int(i)] for i in rand_idx]

        s_cr = self.backend.snapshot_counters()
        e_rand, _ = self._verify_candidates_pure_qwen(puzzle, rand_cands)
        stats_critic_rand = self.backend.delta_counters(s_cr)
        critic_rand_key = assignment_to_key(rand_cands[int(np.argmin(e_rand))])

        # (b) Critic-Only exhaustive over all 2^N - 2 non-trivial assignments when N <= 4!
        critic_all2n_key: Optional[str] = None
        stats_critic_all2n = {"fwd_tokens": 0, "gen_tokens": 0, "n_truncated": 0, "elapsed_s": 0.0}
        # Cache already-evaluated assignments to avoid wasting redundant critic passes!
        eval_cache: Dict[Tuple[Tuple[str, bool], ...], Tuple[float, List[Tuple[str, str, float]]]] = {}
        for c, e in zip(rand_cands, e_rand):
            eval_cache[c] = (e, [])

        if n <= 4:
            s_c2n = self.backend.snapshot_counters()
            missing_2n = [c for c in all_nontrivial if c not in eval_cache]
            if missing_2n:
                e_m, d_m = self._verify_candidates_pure_qwen(puzzle, missing_2n)
                for c, e, d in zip(missing_2n, e_m, d_m):
                    eval_cache[c] = (e, d)
            stats_critic_all2n = self.backend.delta_counters(s_c2n)
            best_2n = min(all_nontrivial, key=lambda c: eval_cache[c][0])
            critic_all2n_key = assignment_to_key(best_2n)

        # --- COMPETING OBSERVERS + CRITIC + RE-EVOLUTION ---
        s_toi = self.backend.snapshot_counters()
        vote_counts: Counter = Counter(p for p in preds_k if p is not None)
        if not vote_counts and greedy_ans is not None:
            vote_counts[greedy_ans] = 1

        if not vote_counts:
            stats_toi_extra = self.backend.delta_counters(s_toi)
            return {
                "item_id": item_id,
                "n_agents": n,
                "seed": seed,
                "gold_key": gold_key,
                "fallback_key": greedy_key,
                "chance_prob": round(chance_prob, 5),
                "parse_fails_k": parse_fails_k,
                "parse_fails_big": parse_fails_big,
                "greedy": greedy_key,
                "gibbs_sc_k": sc_k_key,
                "gibbs_sc_16": sc_16_key,
                "gibbs_sc_big": sc_big_key,
                "critic_only_random_k": critic_rand_key,
                "critic_only_all_2n": critic_all2n_key,
                "argmin_e": greedy_key,
                "gibbs_matched": greedy_key,
                "toi_droplet_pure": greedy_key,
                "n_unique": 0,
                "n_extinct": 0,
                "re_evolved": False,
                "chain_answers": [],
                "chain_energies": [],
                "cand_energies": {},
                "preds_k": [assignment_to_key(p) for p in preds_k],
                "arm_stats": {
                    "greedy": stats_greedy,
                    "sc_k": stats_k,
                    "sc_big_extra": stats_extra,
                    "critic_only_random_k": stats_critic_rand,
                    "critic_only_all_2n": stats_critic_all2n,
                    "toi_verify_extra": stats_toi_extra,
                },
            }

        cands = [a for a, _ in vote_counts.most_common(6)]
        e_scrutiny, details = self._verify_candidates_pure_qwen(puzzle, cands)

        re_evolved = False
        child_keys: List[Optional[str]] = []
        ext_thresh = FROZEN_PHASE8_CONFIG["knaves_re_evol_per_agent"] * float(n)
        if min(e_scrutiny) > ext_thresh:
            re_evolved = True
            best_idx = int(np.argmin(e_scrutiny))
            best_cand = cands[best_idx]
            worst_checks = sorted(details[best_idx], key=lambda x: -x[2])[:2]
            critique_lines = "\n".join(
                f"- Contradiction on {sp} (energy={en:.2f}): {msg}" for sp, msg, en in worst_checks
            )
            child_prompt = self.backend.format_chat(
                f"{puzzle.prompt_text}\n\n"
                f"Previous Observer Hypothesis:\n{format_assignment_str(best_cand)}\n\n"
                f"Peer Critic Report (why that hypothesis failed):\n{critique_lines}\n\n"
                f"Use this contradiction to deduce the EXACT corrected assignment where EVERY speaker is consistent. "
                f"End with one line per person (`Name: Knight` or `Name: Knave`).",
                self.SYS_SOLVER,
            )
            child_txts = self.backend.generate_batch(
                [child_prompt] * 4, max_new_tokens=512, temperature=0.68, top_p=0.92, seed=seed + 777
            )
            new_cands = []
            for ct in child_txts:
                ca = extract_knaves_assignment(ct, puzzle.names)
                child_keys.append(assignment_to_key(ca))
                if ca is not None:
                    vote_counts[ca] += 1
                    if ca not in cands and ca not in new_cands:
                        new_cands.append(ca)
            if new_cands:
                e_new, d_new = self._verify_candidates_pure_qwen(puzzle, new_cands)
                cands.extend(new_cands)
                e_scrutiny.extend(e_new)
                details.extend(d_new)

        stats_toi_extra = self.backend.delta_counters(s_toi)

        # Pure per-chain critic energies (no duplicate vote prior — votes enter strictly via chain multiplicity!)
        cand_e_map = {assignment_to_key(c): float(e) for c, e in zip(cands, e_scrutiny)}
        all_chain_keys = [assignment_to_key(p) for p in preds_k if p is not None and assignment_to_key(p) in cand_e_map]
        if re_evolved:
            for ck in child_keys:
                if ck is not None and ck in cand_e_map:
                    all_chain_keys.append(ck)
        if not all_chain_keys and greedy_key in cand_e_map:
            all_chain_keys = [greedy_key]

        chain_e = [cand_e_map[k] for k in all_chain_keys]
        beta_m = FROZEN_PHASE8_CONFIG["knaves_beta_matched"]

        argmin_key = score_weighting_rule_on_item(all_chain_keys, chain_e, "argmin")
        gibbs_matched_key = score_weighting_rule_on_item(all_chain_keys, chain_e, "gibbs", beta=beta_m)
        w_toi, diag_toi = toi_droplet_weights(chain_e, beta=beta_m, nu=0.5)
        mass_toi: Dict[str, float] = defaultdict(float)
        for k_ans, wt in zip(all_chain_keys, w_toi):
            mass_toi[k_ans] += float(wt)
        toi_pure_key = max(mass_toi.items(), key=lambda kv: kv[1])[0]

        return {
            "item_id": item_id,
            "n_agents": n,
            "seed": seed,
            "gold_key": gold_key,
            "fallback_key": greedy_key,
            "chance_prob": round(chance_prob, 5),
            "parse_fails_k": parse_fails_k,
            "parse_fails_big": parse_fails_big,
            "greedy": greedy_key,
            "gibbs_sc_k": sc_k_key,
            "gibbs_sc_16": sc_16_key,
            "gibbs_sc_big": sc_big_key,
            "critic_only_random_k": critic_rand_key,
            "critic_only_all_2n": critic_all2n_key,
            "argmin_e": argmin_key,
            "gibbs_matched": gibbs_matched_key,
            "toi_droplet_pure": toi_pure_key,
            "n_unique": len(cands),
            "n_extinct": diag_toi["n_extinct"],
            "re_evolved": re_evolved,
            "min_scrutiny_e": round(float(min(e_scrutiny)), 4),
            "chain_answers": all_chain_keys,
            "chain_energies": [round(x, 4) for x in chain_e],
            "cand_energies": {k: round(v, 4) for k, v in cand_e_map.items()},
            "preds_k": [assignment_to_key(p) for p in preds_k],
            "preds_big": [assignment_to_key(p) for p in preds_big],
            "child_preds": child_keys,
            "arm_stats": {
                "greedy": stats_greedy,
                "sc_k": stats_k,
                "sc_big_extra": stats_extra,
                "critic_only_random_k": stats_critic_rand,
                "critic_only_all_2n": stats_critic_all2n,
                "toi_verify_extra": stats_toi_extra,
            },
        }


# =============================================================================
# 4. MODULE C: LONG-CONTEXT MULTI-HOP BLACKBOARD WITH ALL 7 REFEREE ARMS
# =============================================================================

@dataclass
class BabiLongExample:
    target_tokens: int
    actual_tokens: int
    n_hops: int
    passage: str
    question: str
    target_object: str
    gold_location: str
    candidate_locations: Tuple[str, ...]


def make_babilong_sherlock_suite(
    sherlock_chapters: Sequence[str],
    tokenizer,
    token_lengths: Sequence[int] = (1024, 2048, 4096, 8192),
    examples_per_length: int = 12,
    seed: int = 42,
) -> List[BabiLongExample]:
    rng = np.random.default_rng(seed)
    all_sents: List[str] = []
    for ch in sherlock_chapters:
        for s in re.split(r"(?<=[.!?])\s+", ch.replace("\n", " ")):
            s = s.strip()
            if 35 <= len(s) <= 220:
                all_sents.append(s)

    people = [
        "Clara", "Beatrice", "Edmund", "Victor", "Margaret",
        "Oswald", "Evelyn", "Julian", "Nadia", "Felix",
    ]
    objects = [
        "silver compass", "brass lantern", "ivory violin", "emerald brooch",
        "leather ledger", "gold pocketwatch", "amber vial", "crimson seal",
    ]
    rooms = [
        "conservatory", "observatory", "cellar", "library",
        "attic", "courtyard", "gallery", "boathouse", "greenhouse", "pantry",
    ]

    examples: List[BabiLongExample] = []
    for t_len in token_lengths:
        for _ in range(examples_per_length):
            p_sel = [people[int(i)] for i in rng.choice(len(people), size=4, replace=False)]
            o_sel = [objects[int(i)] for i in rng.choice(len(objects), size=3, replace=False)]
            r_sel = [rooms[int(i)] for i in rng.choice(len(rooms), size=6, replace=False)]

            pA, pB, pC, pD = p_sel
            obj_target, obj_dec1, obj_dec2 = o_sel
            r1, r2, r3, r4, r5, r6 = r_sel

            chain_facts = [
                f"Earlier that day, {pA} picked up the {obj_target} inside the {r1}.",
                f"Afterward, {pA} walked briskly from the {r1} to the {r2}.",
                f"Upon reaching the {r2}, {pA} handed the {obj_target} over to {pB}.",
                f"Later that evening, {pB} left the {r2} and carried everything into the {r3}.",
            ]
            decoy_facts = [
                f"Meanwhile, {pC} collected the {obj_dec1} in the {r4} and brought it to the {r5}.",
                f"Not long after, {pD} carried the {obj_dec2} from the {r5} down to the {r6}.",
                f"Before midnight, {pA} returned alone to the {r4} without any luggage.",
            ]

            start_idx = int(rng.integers(0, max(1, len(all_sents) - 450)))
            bg_sents: List[str] = []
            tok_budget = t_len - 160
            cur_toks = 0
            idx = start_idx
            while cur_toks < tok_budget:
                s = all_sents[idx % len(all_sents)]
                bg_sents.append(s)
                cur_toks += max(8, len(s) // 4)
                idx += 1

            n_bg = len(bg_sents)
            fracs = [0.10, 0.34, 0.62, 0.88]
            dec_fracs = [0.22, 0.50, 0.78]
            inserts: List[Tuple[int, str]] = []
            for f_pos, f_txt in zip(fracs, chain_facts):
                jitter = float(rng.uniform(-0.04, 0.04))
                pos = max(1, min(n_bg - 1, int((f_pos + jitter) * n_bg)))
                inserts.append((pos, f_txt))
            for d_pos, d_txt in zip(dec_fracs, decoy_facts):
                pos = max(1, min(n_bg - 1, int(d_pos * n_bg)))
                inserts.append((pos, d_txt))

            out_sents = list(bg_sents)
            for pos, txt in sorted(inserts, key=lambda x: x[0], reverse=True):
                out_sents.insert(pos, txt)

            passage = " ".join(out_sents)
            actual_toks = len(tokenizer.encode(passage, add_special_tokens=False))
            question = (
                f"At the very end of the passage, which room or location is the {obj_target} in? "
                f"Answer with the location name clearly (e.g., `ANSWER: <location>`)."
            )
            examples.append(
                BabiLongExample(
                    target_tokens=int(t_len),
                    actual_tokens=int(actual_toks),
                    n_hops=4,
                    passage=passage,
                    question=question,
                    target_object=obj_target,
                    gold_location=r3,
                    candidate_locations=tuple(r_sel),
                )
            )
    return examples


def _bm25_top_k(sentences: Sequence[str], query: str, k: int = 10) -> List[int]:
    tok_re = re.compile(r"[a-z]+")
    q_terms = tok_re.findall(query.lower())
    docs = [tok_re.findall(s.lower()) for s in sentences]
    n_docs = len(docs)
    if n_docs == 0:
        return []
    avg_dl = sum(len(d) for d in docs) / float(n_docs)
    df: Counter = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1

    scores = np.zeros(n_docs, dtype=np.float64)
    k1, b = 1.5, 0.75
    for qi in q_terms:
        n_q = df.get(qi, 0)
        if n_q == 0:
            continue
        idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
        for di, d in enumerate(docs):
            tf = d.count(qi)
            if tf > 0:
                dl = len(d)
                scores[di] += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(avg_dl, 1.0)))

    top_idx = np.argsort(-scores)[: min(k, n_docs)]
    return sorted(int(i) for i in top_idx if scores[i] > 0.0)


def _match_location(pred_text: str, gold_loc: str, cand_locs: Sequence[str]) -> bool:
    if not pred_text:
        return False
    low = pred_text.lower()
    m = re.findall(r"answer\s*:\s*([^\n\.]+)", low)
    target_span = m[-1] if m else low[-120:]
    if re.search(rf"\b{re.escape(gold_loc.lower())}\b", target_span):
        hits = [r for r in cand_locs if re.search(rf"\b{re.escape(r.lower())}\b", target_span)]
        return len(hits) == 1
    return False


def _zero_llm_lexical_filter(sents: Sequence[str], target_object: str) -> List[int]:
    """Referee Report Appendix A.2 zero-LLM sentence filter control!

    Keeps sentences containing `target_object`, plus sentences naming any mid-sentence
    capitalized proper noun mentioned in those object sentences (100% deterministic, zero LLM calls).
    """
    t_low = target_object.lower()
    p_idx = [i for i, x in enumerate(sents) if t_low in x.lower()]
    names = {
        w
        for i in p_idx
        for w in re.findall(r"(?<=[a-z,] )[A-Z][a-z]{3,}\b", sents[i])
    }
    p_set = set(p_idx)
    kept = [
        i
        for i, x in enumerate(sents)
        if i in p_set or any(re.search(rf"\b{re.escape(nm)}\b", x) for nm in names)
    ]
    return kept


class QwenTOIEpistemicBlackboard:
    """Sentence-level dynamic entity-frontier filter + prompted state-update Blackboard.

    Evaluates ALL 7 arms required by Referee Report §4.1 with per-arm token counts:
      1. `direct`: full passage + generic `SYS_QA`
      2. `direct_sbs`: full passage + step-by-step tracking prompt
      3. `bm25_1hop`: 1-hop BM25 top-10 sentences (on `target_object`, no boilerplate!)
      4. `bm25_2hop_fixed`: repaired 2-hop BM25 (extracts mid-sentence entities from hop-1
         by frequency/rarity without alphabetical truncation, querying strictly `target + entities`!)
      5. `lex_filter_generic`: zero-LLM lexical filter (Appendix A.2) + generic `SYS_QA` (1 call!)
      6. `lex_filter_rules`: zero-LLM lexical filter + Blackboard's exact 4 rules (1 call!)
      7. `toi_blackboard`: chronological sentence-by-sentence Blackboard state updates!
    """

    SYS_QA = (
        "You are a precise reading-comprehension reasoner. Track ownership, handoffs, "
        "and movements chronologically. End with `ANSWER: <location>`."
    )
    SYS_BB = (
        "You maintain a tiny, ultra-precise Epistemic Blackboard while reading selected "
        "sentences in chronological order. Ignore unrelated story text completely."
    )
    _TRACKING_RULES = (
        "Tracking rules:\n"
        "1. If someone picks up the target object in a room, they become the Holder in that room.\n"
        "2. If someone hands/gives the target object to another person, the recipient becomes the new Holder.\n"
        "3. If the CURRENT Holder moves/travels/carries things to a new room, the object moves with them.\n"
        "4. Ignore unrelated text or later movements by a former holder who no longer has the object."
    )

    def __init__(self, backend: QwenBackend) -> None:
        self.backend = backend

    def evaluate_example(self, item_id: int, ex: BabiLongExample) -> dict:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ex.passage) if s.strip()]
        arm_stats: Dict[str, dict] = {}

        # 1. Direct (generic prompt)
        s0 = self.backend.snapshot_counters()
        p_direct = self.backend.format_chat(f"Passage:\n{ex.passage}\n\nQuestion:\n{ex.question}", self.SYS_QA)
        out_direct = self.backend.generate_batch([p_direct], max_new_tokens=160, temperature=0.0)[0]
        arm_stats["direct"] = self.backend.delta_counters(s0)
        ok_direct = _match_location(out_direct, ex.gold_location, ex.candidate_locations)

        # 2. Direct + Step-by-Step tracking prompt
        s0 = self.backend.snapshot_counters()
        p_dsbs = self.backend.format_chat(
            f"Passage:\n{ex.passage}\n\nQuestion:\n{ex.question}\n\n"
            f"First trace every pickup, handoff, and movement of the {ex.target_object} step by step "
            f"(ignoring unrelated characters and former holders), then end with `ANSWER: <location>`.",
            self.SYS_QA,
        )
        out_dsbs = self.backend.generate_batch([p_dsbs], max_new_tokens=220, temperature=0.0)[0]
        arm_stats["direct_sbs"] = self.backend.delta_counters(s0)
        ok_dsbs = _match_location(out_dsbs, ex.gold_location, ex.candidate_locations)

        if ex.actual_tokens >= 3500 and torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 3. 1-Hop BM25 (queried cleanly on target object without boilerplate!)
        s0 = self.backend.snapshot_counters()
        idx_1hop = _bm25_top_k(sents, ex.target_object, k=10)
        ctx_1hop = "\n".join(f"- {sents[i]}" for i in idx_1hop)
        p_rag1 = self.backend.format_chat(
            f"Retrieved Excerpts (in chronological order):\n{ctx_1hop}\n\nQuestion:\n{ex.question}",
            self.SYS_QA,
        )
        out_rag1 = self.backend.generate_batch([p_rag1], max_new_tokens=160, temperature=0.0)[0]
        arm_stats["bm25_1hop"] = self.backend.delta_counters(s0)
        ok_rag1 = _match_location(out_rag1, ex.gold_location, ex.candidate_locations)

        # 4. Repaired 2-Hop Iterative BM25 (Referee Report §4.1: no alphabetical cap, no boilerplate!)
        s0 = self.backend.snapshot_counters()
        # Prioritize sentences actually containing the target object phrase if present in top-10
        obj_hits = [i for i in idx_1hop if ex.target_object.lower() in sents[i].lower()] or idx_1hop[:4]
        ent_counts = Counter(
            w
            for i in obj_hits
            for w in re.findall(r"(?<=[a-z,] )[A-Z][a-z]{3,}\b", sents[i])
        )
        # Keep ALL discovered entities ordered by frequency (not alphabetically truncated!)
        hop2_entities = [w for w, _ in ent_counts.most_common(12)]
        q_hop2 = " ".join(hop2_entities) if hop2_entities else ex.target_object
        idx_2hop = sorted(set(obj_hits) | set(_bm25_top_k(sents, q_hop2, k=12)))
        ctx_2hop = "\n".join(f"- {sents[i]}" for i in idx_2hop)
        p_rag2 = self.backend.format_chat(
            f"Retrieved Excerpts (in chronological order):\n{ctx_2hop}\n\nQuestion:\n{ex.question}",
            self.SYS_QA,
        )
        out_rag2 = self.backend.generate_batch([p_rag2], max_new_tokens=160, temperature=0.0)[0]
        arm_stats["bm25_2hop_fixed"] = self.backend.delta_counters(s0)
        ok_rag2 = _match_location(out_rag2, ex.gold_location, ex.candidate_locations)

        # 5. Zero-LLM Lexical Filter + Generic Prompt (1 call — Referee Report §4.1 Appendix A.2!)
        s0 = self.backend.snapshot_counters()
        idx_lex = _zero_llm_lexical_filter(sents, ex.target_object)
        ctx_lex = "\n".join(f"- {sents[i]}" for i in idx_lex)
        p_lex_gen = self.backend.format_chat(
            f"Retrieved Excerpts (in chronological order):\n{ctx_lex}\n\nQuestion:\n{ex.question}",
            self.SYS_QA,
        )
        out_lex_gen = self.backend.generate_batch([p_lex_gen], max_new_tokens=160, temperature=0.0)[0]
        arm_stats["lex_filter_generic"] = self.backend.delta_counters(s0)
        ok_lex_gen = _match_location(out_lex_gen, ex.gold_location, ex.candidate_locations)

        # 6. Zero-LLM Lexical Filter + Blackboard Rules (1 call — Referee Report §4.1!)
        s0 = self.backend.snapshot_counters()
        p_lex_rules = self.backend.format_chat(
            f"Retrieved Excerpts (in chronological order):\n{ctx_lex}\n\n"
            f"{self._TRACKING_RULES}\n\nQuestion:\n{ex.question}",
            self.SYS_QA,
        )
        out_lex_rules = self.backend.generate_batch([p_lex_rules], max_new_tokens=160, temperature=0.0)[0]
        arm_stats["lex_filter_rules"] = self.backend.delta_counters(s0)
        ok_lex_rules = _match_location(out_lex_rules, ex.gold_location, ex.candidate_locations)

        # 7. Sentence-level dynamic entity-frontier filter + prompted state-update Blackboard
        s0 = self.backend.snapshot_counters()
        blackboard = f"Tracking: {ex.target_object}\nHolder: unknown\nLocation: unknown\nLog: (none yet)"
        target_phrase = ex.target_object.lower()
        active_holder_terms: Set[str] = set()
        n_extinct_sents = 0
        n_total_sents = len(sents)

        for sent in sents:
            s_low = sent.lower()
            hits_target = target_phrase in s_low
            hits_holder = bool(
                active_holder_terms
                and any(re.search(rf"\b{re.escape(h)}\b", s_low) for h in active_holder_terms)
            )
            if not (hits_target or hits_holder):
                n_extinct_sents += 1
                continue

            bb_prompt = self.backend.format_chat(
                f"You track ONE object: {ex.target_object}.\n"
                f"Current Blackboard:\n{blackboard}\n\n"
                f"New Sentence:\n{sent}\n\n"
                f"Update the Blackboard based ONLY on the New Sentence:\n"
                f"1. If someone picks up the {ex.target_object} in a room, set Holder to that person and Location to that room.\n"
                f"2. If someone hands/gives the {ex.target_object} to another person, change Holder to the recipient (keep Location unless they moved).\n"
                f"3. If the CURRENT Holder moves/travels/carries things to a new room, update Location to the new room (keep Holder the same).\n"
                f"4. Otherwise (unrelated text, or a DIFFERENT person who is not the current Holder), copy the EXACT same Holder and Location unchanged.\n\n"
                f"Reply with ONLY these 3 lines:\n"
                f"Holder: <single person name or unknown>\n"
                f"Location: <single room/location name or unknown>\n"
                f"Log: <1 short line>",
                self.SYS_BB,
            )
            upd = self.backend.generate_batch([bb_prompt], max_new_tokens=80, temperature=0.0)[0].strip()
            up_upper = upd.upper()
            if "HOLDER:" not in up_upper or "LOCATION:" not in up_upper:
                n_extinct_sents += 1
            else:
                blackboard = upd[:420]
                m_h = re.search(r"Holder\s*:\s*([^\n]+)", blackboard, flags=re.IGNORECASE)
                if m_h:
                    h_txt = m_h.group(1).strip()
                    if "unknown" not in h_txt.lower() and "none" not in h_txt.lower():
                        h_words = [
                            w.lower()
                            for w in re.findall(r"[A-Za-z]{3,}", h_txt)
                            if w.lower() not in ("the", "and", "with", "from", "holder")
                        ]
                        if h_words:
                            active_holder_terms = set(h_words[:2])

        p_bb_final = self.backend.format_chat(
            f"Epistemic Blackboard Summary:\n{blackboard}\n\nQuestion:\n{ex.question}",
            self.SYS_QA,
        )
        out_bb = self.backend.generate_batch([p_bb_final], max_new_tokens=64, temperature=0.0)[0]
        arm_stats["toi_blackboard"] = self.backend.delta_counters(s0)
        ok_bb = _match_location(out_bb, ex.gold_location, ex.candidate_locations)
        bb_toks = len(self.backend.tokenizer.encode(blackboard, add_special_tokens=False))

        return {
            "item_id": item_id,
            "target_tokens": ex.target_tokens,
            "actual_tokens": ex.actual_tokens,
            "target_object": ex.target_object,
            "gold_location": ex.gold_location,
            "direct_ok": ok_direct,
            "direct_sbs_ok": ok_dsbs,
            "bm25_1hop_ok": ok_rag1,
            "bm25_2hop_fixed_ok": ok_rag2,
            "lex_filter_generic_ok": ok_lex_gen,
            "lex_filter_rules_ok": ok_lex_rules,
            "toi_blackboard_ok": ok_bb,
            "n_sents": n_total_sents,
            "n_extinct_sents": n_extinct_sents,
            "n_lex_filter_sents": len(idx_lex),
            "n_bm25_2hop_sents": len(idx_2hop),
            "blackboard_tokens": bb_toks,
            "compression_ratio": round(ex.actual_tokens / max(bb_toks, 1), 1),
            "final_blackboard": blackboard,
            "raw_outputs": {
                "direct": out_direct,
                "direct_sbs": out_dsbs,
                "bm25_1hop": out_rag1,
                "bm25_2hop_fixed": out_rag2,
                "lex_filter_generic": out_lex_gen,
                "lex_filter_rules": out_lex_rules,
                "toi_blackboard": out_bb,
            },
            "arm_stats": arm_stats,
        }
