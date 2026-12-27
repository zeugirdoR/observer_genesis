"""Un-Handicapped Classical & Neural (PyTorch GPT-nano) Baselines for Raw ASCII Corpora.

Every baseline trains strictly on the exact same `train_bytes` and is evaluated on the
exact same `test_bytes`, reporting:
  - Held-out OOS bits/byte
  - Honest Two-Part MDL = L(Model) + L(train_bytes | Model)
  - Synthetic generated samples for independent external oracle grading!
"""

from __future__ import annotations

import gzip
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BaselineReport:
    name: str
    oos_bits_per_byte: float
    train_data_bits: float
    model_bits: float
    total_two_part_mdl_bits: float
    num_parameters: int
    samples: List[str]


def run_unigram_baseline(train_bytes: bytes, test_bytes: bytes) -> BaselineReport:
    V = 128
    cnt = np.bincount(np.frombuffer(train_bytes, dtype=np.uint8), minlength=V).astype(np.float64)
    active = int(np.sum(cnt > 0))
    p = (cnt + 0.5) / (float(np.sum(cnt)) + 0.5 * active)
    p = np.where(cnt > 0, p, 1e-6)
    p /= np.sum(p)
    tr_arr = np.frombuffer(train_bytes, dtype=np.uint8)
    te_arr = np.frombuffer(test_bytes, dtype=np.uint8)
    tr_bits = float(-np.sum(np.log2(p[tr_arr])))
    te_bits = float(-np.sum(np.log2(p[te_arr])))
    mod_bits = 0.5 * max(0, active - 1) * math.log2(max(len(train_bytes), 2))
    return BaselineReport(
        name="Byte_Unigram_M0",
        oos_bits_per_byte=te_bits / max(len(test_bytes), 1),
        train_data_bits=tr_bits,
        model_bits=mod_bits,
        total_two_part_mdl_bits=mod_bits + tr_bits,
        num_parameters=active,
        samples=[],
    )


def run_gzip_baseline(train_bytes: bytes, test_bytes: bytes) -> BaselineReport:
    # Measure conditional compression of test given train: len(gzip(train+test)) - len(gzip(train))
    c_tr = len(gzip.compress(train_bytes, compresslevel=9)) * 8.0
    c_both = len(gzip.compress(train_bytes + test_bytes, compresslevel=9)) * 8.0
    oos_bpb = max(0.0, c_both - c_tr) / max(len(test_bytes), 1)
    return BaselineReport(
        name="gzip_LZ77_L9",
        oos_bits_per_byte=oos_bpb,
        train_data_bits=c_tr,
        model_bits=0.0,
        total_two_part_mdl_bits=c_tr,
        num_parameters=0,
        samples=[],
    )


def run_ngram_baseline(
    train_bytes: bytes,
    test_bytes: bytes,
    order: int = 5,
    record_delimiter: str = "\n",
    n_samples: int = 100,
    seed: int = 42,
) -> BaselineReport:
    """Interpolated KT/Dirichlet smoothed byte n-gram LM (un-handicapped classical statistical LM)."""
    rng = np.random.default_rng(seed)
    tr = list(train_bytes)
    te = list(test_bytes)
    alphabet = sorted(set(tr))
    V = max(len(alphabet), 2)

    # Count contexts up to length `order`
    ctx_counts: List[Dict[Tuple[int, ...], Counter]] = [defaultdict(Counter) for _ in range(order + 1)]
    ctx_totals: List[Dict[Tuple[int, ...], int]] = [defaultdict(int) for _ in range(order + 1)]
    for i, bt in enumerate(tr):
        for k in range(order + 1):
            if i >= k:
                ctx = tuple(tr[i - k : i])
                ctx_counts[k][ctx][bt] += 1
                ctx_totals[k][ctx] += 1

    def _prob(prefix: Sequence[int], bt: int) -> float:
        # Backoff interpolation (Witten-Bell / Jeffreys style) from highest order down to unigram
        p = 1.0 / V
        for k in range(order + 1):
            if len(prefix) < k:
                break
            ctx = tuple(prefix[-k:]) if k > 0 else ()
            tot = ctx_totals[k].get(ctx, 0)
            if tot > 0:
                c = ctx_counts[k][ctx].get(bt, 0)
                u = len(ctx_counts[k][ctx])
                lam = tot / (tot + 0.5 * u + 1.0)
                p = lam * (c / tot) + (1.0 - lam) * p
        return max(p, 1e-9)

    def _eval_nll(seq: List[int]) -> float:
        bits = 0.0
        for i, bt in enumerate(seq):
            pref = seq[max(0, i - order) : i]
            bits += -math.log2(_prob(pref, bt))
        return bits

    tr_bits = _eval_nll(tr)
    te_bits = _eval_nll(te)
    # Count non-zero transitions across orders as honest model parameters
    n_params = sum(sum(len(c) for c in d.values()) for d in ctx_counts)
    mod_bits = 0.5 * n_params * math.log2(max(len(tr), 2))

    # Generate synthetic records using exact backoff distribution
    delim_b = record_delimiter.encode("ascii")
    samples: List[str] = []
    if n_samples > 0:
        # Prime with delimiter bytes so generation starts cleanly at a record boundary
        for _ in range(n_samples):
            buf = list(delim_b)
            max_chars = 340 if len(delim_b) == 2 else 75
            for _step in range(max_chars):
                pref = buf[max(0, len(buf) - order) :]
                ps = np.array([_prob(pref, bt) for bt in alphabet], dtype=np.float64)
                ps /= np.sum(ps)
                nxt = int(alphabet[int(rng.choice(len(alphabet), p=ps))])
                buf.append(nxt)
                if len(buf) > len(delim_b) + 3 and bytes(buf[-len(delim_b) :]) == delim_b:
                    break
            rec = bytes(buf[len(delim_b) :]).decode("ascii", errors="replace")
            samples.append(rec)

    return BaselineReport(
        name=f"Byte_{order}gram_LM",
        oos_bits_per_byte=te_bits / max(len(te), 1),
        train_data_bits=tr_bits,
        model_bits=mod_bits,
        total_two_part_mdl_bits=mod_bits + tr_bits,
        num_parameters=n_params,
        samples=samples,
    )


class _GPTNano(nn.Module):
    """Genuine PyTorch 2-layer Causal Character-Level Transformer (GPT-nano)."""

    def __init__(self, vocab_size: int, block_size: int = 128, d_model: int = 64, n_head: int = 4, n_layer: int = 2):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=4 * d_model,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=n_layer, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(block_size, block_size, dtype=torch.bool), diagonal=1),
        )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = self.causal_mask[:T, :T]
        x = self.blocks(x, mask=mask, is_causal=True)
        x = self.ln_f(x)
        return self.head(x)


def run_gpt_nano_baseline(
    train_bytes: bytes,
    test_bytes: bytes,
    record_delimiter: str = "\n",
    n_samples: int = 100,
    train_steps: int = 450,
    seed: int = 42,
) -> BaselineReport:
    """Train an un-handicapped PyTorch char-level causal Transformer (`GPT-nano`) on raw ASCII."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    alphabet = sorted(set(train_bytes) | set(test_bytes))
    b2i = {b: i for i, b in enumerate(alphabet)}
    i2b = {i: b for i, b in enumerate(alphabet)}
    V = len(alphabet)

    tr_ids = torch.tensor([b2i[b] for b in train_bytes], dtype=torch.long)
    te_ids = torch.tensor([b2i[b] for b in test_bytes], dtype=torch.long)

    block_size = 320 if len(record_delimiter) == 2 else 96
    n_layer = 3
    model = _GPTNano(vocab_size=V, block_size=block_size, d_model=64, n_head=4, n_layer=n_layer).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=3e-4)

    batch_size = 32
    max_start = len(tr_ids) - block_size - 1
    model.train()
    for _step in range(train_steps):
        starts = torch.randint(0, max(1, max_start), (batch_size,))
        x = torch.stack([tr_ids[s : s + block_size] for s in starts]).to(device)
        y = torch.stack([tr_ids[s + 1 : s + block_size + 1] for s in starts]).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()

    @torch.no_grad()
    def _eval_stream_bits(ids: torch.Tensor) -> float:
        # Overlapping sliding-window exact causal evaluation so every byte after warm-up
        # sees >= 75% of full block_size context (never cold-restarting mid-story!).
        total_nats = 0.0
        n_tok = len(ids)
        step = max(16, block_size // 4)
        pos = 0
        while pos < n_tok - 1:
            end = min(pos + step, n_tok - 1) if pos > 0 else min(block_size, n_tok - 1)
            start = max(0, end - block_size)
            x = ids[start:end].unsqueeze(0).to(device)
            y = ids[start + 1 : end + 1].unsqueeze(0).to(device)
            logits = model(x)
            offset = pos - start
            nll = F.cross_entropy(logits[0, offset:], y[0, offset:], reduction="sum")
            total_nats += float(nll.item())
            pos = end
        # Add first byte uniform cost
        return (total_nats / math.log(2.0)) + math.log2(V)

    tr_bits = _eval_stream_bits(tr_ids)
    te_bits = _eval_stream_bits(te_ids)
    # Even at aggressive 4-bit weight quantization (favorable to Transformer!), model bits = 4 * n_params
    model_bits_4bit = 4.0 * n_params

    # Sample `n_samples` brand-new records from GPT-nano (temperature = 0.9 for clean diversity/quality)
    delim_b = record_delimiter.encode("ascii")
    delim_ids = [b2i[b] for b in delim_b if b in b2i]
    samples: List[str] = []
    if n_samples > 0 and delim_ids:
        max_chars = 320 if len(delim_b) == 2 else 75
        with torch.no_grad():
            # Batch-generate all n_samples in parallel on GPU/CPU!
            ctx = torch.tensor([delim_ids for _ in range(n_samples)], dtype=torch.long, device=device)
            finished = [False] * n_samples
            out_bufs = [[] for _ in range(n_samples)]
            for _step in range(max_chars):
                inp = ctx[:, -block_size:]
                logits = model(inp)[:, -1, :] / 0.85
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)  # (B, 1)
                ctx = torch.cat([ctx, nxt], dim=1)
                nxt_list = nxt.squeeze(1).tolist()
                all_done = True
                for bi, tid in enumerate(nxt_list):
                    if not finished[bi]:
                        out_bufs[bi].append(i2b[tid])
                        if len(out_bufs[bi]) > len(delim_b) + 3 and bytes(out_bufs[bi][-len(delim_b) :]) == delim_b:
                            finished[bi] = True
                        else:
                            all_done = False
                if all_done:
                    break
            samples = [bytes(buf).decode("ascii", errors="replace") for buf in out_bufs]

    return BaselineReport(
        name=f"GPT_nano_{n_layer}L_{n_params//1000}k",
        oos_bits_per_byte=te_bits / max(len(test_bytes), 1),
        train_data_bits=tr_bits,
        model_bits=model_bits_4bit,
        total_two_part_mdl_bits=model_bits_4bit + tr_bits,
        num_parameters=n_params,
        samples=samples,
    )
