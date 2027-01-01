"""Test B, and the transformers of Test A: the Droplet inside attention. The plan and its rules are in ATTENTION_TEST_PLAN.md.

  python experiments/attention_test.py books DIR                    strip the 30 Gutenberg files in DIR, check their fingerprints, write data/novels/
  python experiments/attention_test.py selftest                     entmax against bisection, gradients, no look at later bytes, scoring by windows
  python experiments/attention_test.py train --attn droplet --seed 1 --lr 1.2e-3 --out runs/droplet_s1
                                                                    train one transformer; it scores the settings and test books, byte by byte
  python experiments/attention_test.py tune runs/tune_*.json        the learning rate of each version, from the settings books
  python experiments/attention_test.py report runs/*.json           rules B1 and B2

Three ways to turn the scores s of a head into weights (T = the bytes before, and the byte itself):
  softmax   exp(s) / sum                                              Gibbs
  entmax    (s/2 - tau)^2 with tau such that the weights add up to 1   1.5-entmax (Peters, Niculae and Martins 2019): nu = 1/2, edge set by normalisation
  droplet   (1 - (max - s)/b)^2 where positive, then divided by the sum  nu = 1/2, the smooth cutoff of the GSM8K test; b = 2 exp(beta), beta learned per head
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
BOOKS = {  # Project Gutenberg number: title. Fixed before anything ran.
    1342: "Pride and Prejudice", 161: "Sense and Sensibility", 158: "Emma", 105: "Persuasion", 121: "Northanger Abbey", 2701: "Moby Dick",
    84: "Frankenstein", 345: "Dracula", 98: "A Tale of Two Cities", 1400: "Great Expectations", 730: "Oliver Twist", 786: "Hard Times",
    1260: "Jane Eyre", 768: "Wuthering Heights", 550: "Silas Marner", 174: "The Picture of Dorian Gray", 76: "Adventures of Huckleberry Finn",
    74: "The Adventures of Tom Sawyer", 120: "Treasure Island", 36: "The War of the Worlds", 110: "Tess of the d'Urbervilles", 153: "Jude the Obscure",
    2641: "A Room with a View", 33: "The Scarlet Letter", 64317: "The Great Gatsby", 215: "The Call of the Wild", 910: "White Fang", 514: "Little Women",
    2852: "The Hound of the Baskervilles", 4217: "A Portrait of the Artist as a Young Man"}
SPLIT_SEED = 2027
SHA = {}   # sha256 of each stripped book, filled in by `books` on the first download and then fixed (see novels.json)
D, L, H, WINDOW, BATCH, STEPS, WARMUP, DROP = 384, 6, 6, 512, 32, 6000, 300, 0.1
KINDS = ("softmax", "entmax", "droplet")
LRS = (6e-4, 1.2e-3, 2.4e-3)


def split():
    ids = sorted(BOOKS); p = np.random.default_rng(SPLIT_SEED).permutation(len(ids)); ids = [ids[i] for i in p]; return {"test": ids[:3], "settings": ids[3:6], "train": ids[6:]}


def strip(b):
    """The text between the Gutenberg start and end lines, with Unix line ends. Bytes as they are (UTF-8)."""
    b = b.replace(b"\r\n", b"\n"); s = b.index(b"\n", b.index(b"*** START OF")) + 1; e = b.index(b"*** END OF"); return b[s:e].strip(b"\n") + b"\n"


def books(src):
    out = ROOT / "data" / "novels"; out.mkdir(parents=True, exist_ok=True); sha = {}
    for i, t in BOOKS.items():
        b = strip((Path(src) / f"pg{i}.txt").read_bytes()); (out / f"{i}.txt").write_bytes(b); sha[i] = hashlib.sha256(b).hexdigest(); print(f"{i:6d} {len(b):8d} bytes  {t}")
    S = split(); (out / "novels.json").write_text(json.dumps({"sha256": sha, "split": S}, indent=1)); print({k: [BOOKS[i] for i in v] for k, v in S.items() if k != "train"}); print({k: sum(len((out / f"{i}.txt").read_bytes()) for i in v) for k, v in S.items()})


def load(part):
    d = ROOT / "data" / "novels"; meta = json.loads((d / "novels.json").read_text()); out = []
    for i in split()[part]:
        b = (d / f"{i}.txt").read_bytes(); assert hashlib.sha256(b).hexdigest() == meta["sha256"][str(i)], f"book {i} changed"; out.append(np.frombuffer(b, np.uint8))
    return out


class Entmax15(torch.autograd.Function):
    """Exact 1.5-entmax along the last axis (sorting), with its exact gradient. Masked entries must be very negative (not -inf)."""
    @staticmethod
    def forward(ctx, X):
        X = X / 2; X = X - X.amax(-1, keepdim=True); Xs = X.sort(-1, descending=True)[0]; r = torch.arange(1, X.shape[-1] + 1, device=X.device, dtype=X.dtype)
        m = Xs.cumsum(-1) / r; m2 = (Xs * Xs).cumsum(-1) / r; tau = m - ((1 - r * (m2 - m * m)) / r).clamp(min=0).sqrt(); k = (tau <= Xs).sum(-1, keepdim=True)
        Y = (X - tau.gather(-1, k - 1)).clamp(min=0) ** 2; ctx.save_for_backward(Y); return Y

    @staticmethod
    def backward(ctx, dY):
        Y, = ctx.saved_tensors; g = Y.sqrt(); dX = dY * g; return dX - (dX.sum(-1, keepdim=True) / g.sum(-1, keepdim=True)) * g


class Droplet(torch.autograd.Function):
    """(1 - (max - s)/b)^2 where positive, divided by the sum, along the last axis; b per head (axis 1). Keeps only the weights for the gradient:
    with u = sqrt(P Z), g = (G - sum G P)/Z and a = 2 u g:  dS = a/b, less sum(a)/b at the top score;  d beta = sum a (1 - u)."""
    @staticmethod
    def forward(ctx, S, mask, beta):
        b = 2 * beta.exp().view(1, -1, 1, 1); Sm = S.masked_fill(~mask, float("-inf")); top = Sm.argmax(-1, keepdim=True); m = Sm.gather(-1, top)
        w = ((1 - (m - S) / b).clamp(min=0) ** 2) * mask; Z = w.sum(-1, keepdim=True); P = w / Z; ctx.save_for_backward(P, Z, top, b); return P

    @staticmethod
    def backward(ctx, G):
        P, Z, top, b = ctx.saved_tensors; u = (P * Z).sqrt(); a = 2 * u * (G - (G * P).sum(-1, keepdim=True)) / Z; dS = a / b
        dS.scatter_add_(-1, top, -(a.sum(-1, keepdim=True) / b)); db = (a * (1 - u)).sum((0, 2, 3)); return dS, None, db


def weights(S, mask, kind, beta=None, plain=False):
    """S: scores (..., T, T) in float32; mask: True where the key may be seen. plain: the droplet by ordinary autograd (used only to check the gradient)."""
    if kind == "softmax": return S.masked_fill(~mask, float("-inf")).softmax(-1)
    if kind == "entmax": return Entmax15.apply(S.masked_fill(~mask, -1e5))
    if not plain: return Droplet.apply(S, mask, beta)
    m = S.masked_fill(~mask, float("-inf")).amax(-1, keepdim=True); b = 2 * beta.exp().view(1, -1, 1, 1); w = ((1 - (m - S) / b).clamp(min=0) ** 2) * mask
    return w / w.sum(-1, keepdim=True)


class Block(nn.Module):
    def __init__(s, kind):
        super().__init__(); s.kind = kind; s.l1, s.l2 = nn.LayerNorm(D), nn.LayerNorm(D); s.qkv, s.o = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        s.up, s.down = nn.Linear(D, 4 * D, bias=False), nn.Linear(4 * D, D, bias=False); s.drop = nn.Dropout(DROP)
        if kind == "droplet": s.beta = nn.Parameter(torch.zeros(H))
        s.zeros = None

    def forward(s, x, keep=False):
        B, T, _ = x.shape; q, k, v = s.qkv(s.l1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        if s.kind == "flash": y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril(); S = (q @ k.transpose(-1, -2)).float() / math.sqrt(D // H); P = weights(S, mask, s.kind, getattr(s, "beta", None))
            if keep: s.zeros = float(((P == 0) & mask).sum() / (mask.sum() * B * H))
            y = P.to(v.dtype) @ v
        x = x + s.drop(s.o(y.transpose(1, 2).reshape(B, T, D))); return x + s.drop(s.down(F.gelu(s.up(s.l2(x)))))


class Net(nn.Module):
    def __init__(s, kind, window=WINDOW):
        super().__init__(); s.window = window; s.emb, s.pos = nn.Embedding(256, D), nn.Embedding(window, D); s.blocks = nn.ModuleList(Block(kind) for _ in range(L)); s.ln = nn.LayerNorm(D); s.drop = nn.Dropout(DROP)
        for n, p in s.named_parameters():
            if p.dim() == 2: nn.init.normal_(p, 0, .02 / (math.sqrt(2 * L) if n.endswith(("o.weight", "down.weight")) else 1))

    def forward(s, x, keep=False):
        h = s.drop(s.emb(x) + s.pos(torch.arange(x.shape[1], device=x.device)))
        for b in s.blocks: h = b(h, keep)
        return s.ln(h) @ s.emb.weight.T


def score(net, x, dev, batch=16):
    """log2 of the chance given to every byte of x. Windows of the model's length, half overlapping: every byte after the first window is scored with at least
    half a window before it. The first byte of a book costs 8 bits."""
    T = net.window; s = T // 2; out = np.full(len(x), -8., np.float32); starts = list(range(0, max(1, len(x) - T) + s, s)); starts = sorted({min(a, max(0, len(x) - T)) for a in starts}); done = 1
    net.eval(); X = torch.from_numpy(x.astype(np.int64))
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
        for i in range(0, len(starts), batch):
            st = starts[i:i + batch]; n = min(T, len(x)); w = torch.stack([X[a:a + n] for a in st]).to(dev); lp = net(w).float().log_softmax(-1)[:, :-1].gather(-1, w[:, 1:, None])[..., 0] / math.log(2); lp = lp.cpu().numpy()
            for a, row in zip(st, lp):
                lo = max(done, a + 1); out[lo:a + n] = row[lo - a - 1:]; done = max(done, a + n)
    return out


def train(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.manual_seed(a.seed); window = a.window; batch = BATCH * WINDOW // window
    net = Net(a.attn, window).to(dev); tr = np.concatenate([np.r_[b, np.frombuffer(b"\n\n", np.uint8)] for b in load("train")]); g = np.random.default_rng(a.seed)
    dec = [p for n, p in net.named_parameters() if p.dim() == 2]; rest = [p for n, p in net.named_parameters() if p.dim() != 2]
    opt = torch.optim.AdamW([{"params": dec, "weight_decay": .1}, {"params": rest, "weight_decay": 0.}], lr=a.lr, betas=(.9, .95), fused=dev.type == "cuda")
    steps = a.steps; lr = lambda t: a.lr * (t / WARMUP if t < WARMUP else .1 + .45 * (1 + math.cos(math.pi * (t - WARMUP) / (steps - WARMUP)))); X = torch.from_numpy(tr.astype(np.int64)); t0 = time.time(); log = []
    print(f"{a.attn}, seed {a.seed}, lr {a.lr}, window {window}, {sum(p.numel() for p in net.parameters())} parameters, {len(tr)} training bytes, {steps} steps of {batch} x {window}", flush=True)
    for t in range(steps):
        net.train(); o = g.integers(0, len(tr) - window - 1, batch); w = torch.stack([X[i:i + window + 1] for i in o]).to(dev, non_blocking=True)
        for p in opt.param_groups: p["lr"] = lr(t)
        with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"): loss = F.cross_entropy(net(w[:, :-1]).float().reshape(-1, 256), w[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if t % 250 == 0 or t == steps - 1: log.append((t, float(loss) / math.log(2), time.time() - t0)); print(f"  step {t:5d}  training bits per byte {log[-1][1]:.4f}  {log[-1][2]:6.0f} s", flush=True)
    if dev.type == "cuda": torch.cuda.synchronize()
    sec = time.time() - t0; out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); res = {"attn": a.attn, "seed": a.seed, "lr": a.lr, "window": window, "steps": steps, "seconds": sec, "log": log}
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"): net(torch.from_numpy(load("settings")[0][:window][None].astype(np.int64)).to(dev), keep=True)
    res["exact_zeros"] = [b.zeros for b in net.blocks]; res["budgets"] = [(2 * b.beta.exp()).tolist() for b in net.blocks] if a.attn == "droplet" else None
    for part in ("settings",) + (() if a.tune else ("test",)):
        lp = [score(net, b, dev) for b in load(part)]; res[part] = {"bits": float(-sum(x.sum() for x in lp)), "bytes": int(sum(len(x) for x in lp))}; res[part]["bpb"] = res[part]["bits"] / res[part]["bytes"]
        if not a.tune: np.savez_compressed(str(out) + f".{part}.npz", *lp)
        print(f"  {part}: {res[part]['bpb']:.4f} bits per byte", flush=True)
    Path(str(out) + ".json").write_text(json.dumps(res)); print(f"  exact zeros per layer {res['exact_zeros']}; {sec:.0f} s of training", flush=True)
    if a.save: torch.save(net.state_dict(), str(out) + ".pt")


def tune(files):
    R = [json.loads(Path(f).read_text()) for f in files]; best = {}
    for k in KINDS:
        r = sorted((x["settings"]["bpb"], x["lr"]) for x in R if x["attn"] == k); assert len(r) == len(LRS), (k, len(r)); best[k] = r[0][1]; print(f"{k:8s} " + "  ".join(f"lr {l:g}: {b:.4f}" for b, l in sorted(r, key=lambda z: z[1])) + f"   -> {r[0][1]:g}")
    print(json.dumps(best))


def report(files):
    R = [json.loads(Path(f).read_text()) for f in files]; R = [x for x in R if x["window"] == WINDOW and "test" in x]; by = {k: {x["seed"]: x for x in R if x["attn"] == k} for k in KINDS}; t4 = 2.7764
    for k in KINDS:
        v = [by[k][s]["test"]["bpb"] for s in sorted(by[k])]; print(f"{k:8s} lr {by[k][min(by[k])]['lr']:g}  test bits per byte " + "  ".join(f"{x:.4f}" for x in v) + f"   mean {np.mean(v):.4f}   training {np.mean([by[k][s]['seconds'] for s in by[k]]) / 60:.1f} min   exact zeros {np.mean([np.mean(by[k][s]['exact_zeros']) for s in by[k]]):.3f}")
    for name, a, b in (("RULE B1, droplet minus softmax", "droplet", "softmax"), ("RULE B2, droplet minus entmax", "droplet", "entmax"), ("entmax minus softmax (does not decide)", "entmax", "softmax")):
        s = sorted(set(by[a]) & set(by[b])); d = np.array([by[a][i]["test"]["bpb"] - by[b][i]["test"]["bpb"] for i in s]); assert len(d) == 5, name; e = d.std(ddof=1) / len(d) ** .5
        print(f"{name}: {d.mean():+.4f} bits per byte (95% {d.mean() - t4 * e:+.4f} to {d.mean() + t4 * e:+.4f}), by seed " + " ".join(f"{x:+.4f}" for x in d) + ("" if not name.startswith("RULE") else "   MET" if d.mean() + t4 * e < 0 else "   NOT met"))
    b = [x["budgets"] for x in by["droplet"].values()]; print("droplet budgets b, mean over seeds, per layer: " + "; ".join(" ".join(f"{v:.2f}" for v in layer) for layer in np.mean(b, 0)))


def selftest():
    torch.manual_seed(0); g = torch.Generator().manual_seed(1)
    # 1. entmax against bisection, with masks
    S = torch.randn(64, 37, generator=g, dtype=torch.float64) * 3; mask = torch.rand(64, 37, generator=g) < .7; mask[:, 0] = True; Y = Entmax15.apply(S.masked_fill(~mask, -1e5))
    X = S / 2; lo, hi = X.masked_fill(~mask, -1e9).amax(-1, keepdim=True) - 1, X.masked_fill(~mask, -1e9).amax(-1, keepdim=True)
    for _ in range(200): mid = (lo + hi) / 2; tot = (((X - mid).clamp(min=0) ** 2) * mask).sum(-1, keepdim=True); lo, hi = torch.where(tot > 1, mid, lo), torch.where(tot > 1, hi, mid)
    Yb = ((X - lo).clamp(min=0) ** 2) * mask; print(f"entmax: largest difference from bisection {float((Y - Yb).abs().max()):.2e}, sums {float(Y.sum(-1).min()):.6f} to {float(Y.sum(-1).max()):.6f}, weight on masked {float(Y[~mask].abs().max()):.1e}")
    assert (Y - Yb).abs().max() < 1e-9
    # 2. gradients of entmax and droplet, in double precision
    S = (torch.randn(3, 2, 5, 5, generator=g, dtype=torch.float64) * 2).requires_grad_(); m = torch.ones(5, 5, dtype=torch.bool).tril(); beta = torch.tensor([.1, -.3], dtype=torch.float64, requires_grad=True)
    ok1 = torch.autograd.gradcheck(lambda s: Entmax15.apply(s.masked_fill(~m, -1e5)), (S,)); ok2 = torch.autograd.gradcheck(lambda s, b: weights(s, m, "droplet", b), (S, beta)); print(f"gradients: entmax {ok1}, droplet {ok2}")
    G = torch.randn(3, 2, 5, 5, generator=g, dtype=torch.float64); ga = torch.autograd.grad((weights(S, m, "droplet", beta) * G).sum(), (S, beta)); gb = torch.autograd.grad((weights(S, m, "droplet", beta, plain=True) * G).sum(), (S, beta))
    print(f"droplet: its own gradient against ordinary autograd {max(float((x - y).abs().max()) for x, y in zip(ga, gb)):.1e}"); assert all((x - y).abs().max() < 1e-10 for x, y in zip(ga, gb))
    P = weights(S.detach().float(), m, "droplet", beta.detach().float()); print(f"droplet: sums {float(P.sum(-1).min()):.6f} to {float(P.sum(-1).max()):.6f}, exact zeros {float(((P == 0) & m).sum() / (m.sum() * 6)):.2f}")
    # 3. no look at later bytes; scoring by windows equals scoring in one piece
    global WINDOW
    for kind in KINDS:
        net = Net(kind, 64).eval(); x = torch.randint(0, 256, (1, 64), generator=g); y = x.clone(); y[0, 40] = (y[0, 40] + 1) % 256
        with torch.no_grad(): a, b = net(x), net(y)
        print(f"{kind}: outputs before byte 40 change by {float((a[0, :40] - b[0, :40]).abs().max()):.1e}, at byte 40 by {float((a[0, 40] - b[0, 40]).abs().max()):.1e}"); assert (a[0, :40] - b[0, :40]).abs().max() < 1e-5 and (a[0, 40] - b[0, 40]).abs().max() > 1e-4
    net = Net("softmax", 64).eval(); x = np.random.default_rng(0).integers(0, 256, 64).astype(np.uint8); s = score(net, x, torch.device("cpu"))
    with torch.no_grad(): full = (net(torch.from_numpy(x.astype(np.int64))[None])[0, :-1].log_softmax(-1).gather(-1, torch.from_numpy(x[1:].astype(np.int64))[:, None])[:, 0] / math.log(2)).numpy()
    print(f"scoring: one window equals one piece {np.abs(s[1:] - full).max():.1e}"); assert np.abs(s[1:] - full).max() < 1e-4
    x = np.random.default_rng(1).integers(0, 256, 300).astype(np.uint8); s = score(net, x, torch.device("cpu")); ref = np.full(300, -8.); T, h = 64, 32; seen = []
    with torch.no_grad():
        for j in range(1, 300):     # byte by byte: the earliest window of starts 0, 32, 64, ... (the last one moved back to end at the text's end) that holds j
            a = min(a for a in sorted({min(k, 300 - T) for k in range(0, 300, h)}) if a + T > j); w = torch.from_numpy(x[a:a + T].astype(np.int64))[None]; ref[j] = float(net(w)[0, j - a - 1].log_softmax(-1)[x[j]] / math.log(2)); seen.append(j - a) if j >= T else None
    print(f"scoring by windows: largest difference from byte by byte {np.abs(s - ref).max():.1e}; every byte after the first window sees at least {min(seen)} bytes before it"); assert np.abs(s - ref).max() < 1e-4 and min(seen) >= h


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="do", required=True); s.add_parser("books").add_argument("src"); s.add_parser("selftest")
    r = s.add_parser("train"); r.add_argument("--attn", choices=KINDS + ("flash",), required=True); r.add_argument("--seed", type=int, required=True); r.add_argument("--lr", type=float, required=True); r.add_argument("--out", required=True)
    r.add_argument("--window", type=int, default=WINDOW); r.add_argument("--steps", type=int, default=STEPS); r.add_argument("--tune", action="store_true"); r.add_argument("--save", action="store_true")
    s.add_parser("tune").add_argument("files", nargs="+"); s.add_parser("report").add_argument("files", nargs="+"); a = p.parse_args()
    {"books": lambda: books(a.src), "selftest": selftest, "train": lambda: train(a), "tune": lambda: tune(a.files), "report": lambda: report(a.files)}[a.do]()
