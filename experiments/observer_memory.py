"""Test A: lookup observers as a memory beyond the transformer's window. The plan and its rules are in ATTENTION_TEST_PLAN.md.

  python experiments/observer_memory.py observe --out runs/observers        the observers of commit 80ddba0 (arm both), chosen on the first 2 MB of the
                                                                            training books; what they and a plain word cache propose at every byte of the
                                                                            settings and test books
  python experiments/observer_memory.py selftest                            small observers: changing a byte changes nothing before it; the mixing runs
  python experiments/observer_memory.py report runs/observers runs/softmax_s1 runs/softmax_s2 runs/softmax_s3 [--wide runs/flash_s1 ...]
                                                                            trust learned on the settings books, rules A1 and A2 on the test books

Letter by letter: the observers propose whole words. While the letters of the present word agree with an observer's word, it bets on the next letter
(or, when its word is complete, on a mark, spread as marks are on the training text). The transformer's chance p of the byte that came is mixed as
  (p + sum of w q over the observers that bet) / (1 + sum of their w),   q = the chance the observer gives that byte,
with one weight w per observer and per number of letters already typed (0, 1, 2, 3, 4 or more; a complete word has its own weight).
The plain word cache: the words seen so far in this book, by frequency; among those that begin with the letters typed, the share of each next letter
(or of a mark). One weight per number of letters typed (0 to 5 or more). All weights are learned on the settings books, then frozen.
"""
import argparse, json, math, pickle, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R), str(R / "experiments")]
from attention_test import load, WINDOW
from observer_genesis.lookup_observers import LookupObservers, Text, chunk_values, proposals

CHOOSE_BYTES, BLOCK, DRAWS = 2_000_000, 65536, 10000


def letters(b): return chunk_values(np.unpackbits(np.frombuffer(bytes(b), np.uint8)), 8, 0)


def choose(nbytes=CHOOSE_BYTES, log=print):
    tr = b"".join(bytes(b) + b"\n\n" for b in load("train"))[:nbytes]
    O = LookupObservers(np.unpackbits(np.frombuffer(tr, np.uint8)), log=log, arm="both"); assert O.n == 8 and O.phase == 0, (O.n, O.phase); return O


def arrays(O, books, log=print):
    """For every byte of every book: what each observer bets on (a byte, -2 for a mark, -1 for nothing), the letters typed, the cache's chance of the
    byte that came, the marks' chance of it, and whether it belongs to a word last seen more than a window back."""
    x = np.concatenate([letters(b) for b in books]); it = np.repeat(np.arange(len(books)), [len(b) for b in books])
    T = Text(x, O.slow(x), O.marks, O.ids, it, O.train.marks); log("slow model on the books done")
    if O.kinds is not None: T.set_kinds(*O.kinds.label(T))
    V = proposals(T, O.chosen); log(f"proposals of {len(O.chosen)} observers at {T.n} words")
    inv = {v: np.frombuffer(k, x.dtype).astype(np.int16) for k, v in O.ids.items()}; Lmax = max(len(w) for w in inv.values()) + 1; Wb = np.full((len(inv) + 1, Lmax), -1, np.int16); wl = np.zeros(len(inv) + 1, np.int64)
    for i, w in inv.items(): Wb[i, :len(w)] = w; wl[i] = len(w)
    mk, mc = O.train.marks; markp = np.zeros(256); markp[list(mk)] = [mc[mk[m]] for m in mk]; out = []; base = 0
    for bi, b in enumerate(books):
        n = len(b); xb = b.astype(np.int64); ism = np.isin(xb, O.marks); m = (it[T.start] == bi); st, en = T.start[m] - base, T.end[m] - base; w0 = int(np.flatnonzero(m)[0])
        i = np.arange(n); lastm = np.maximum.accumulate(np.where(ism, i, -1)); ps = np.r_[0, lastm[:-1] + 1]; plen = i - ps; cw = np.searchsorted(en, i, "left")      # letters typed, present word
        pred = np.full((len(O.chosen), n), -1, np.int16)
        for j in range(len(O.chosen)):
            prop = np.where(cw < len(en), V[j, np.minimum(cw, len(en) - 1) + w0], -1); pid = np.where(prop >= 0, prop, len(inv)); L = wl[pid]
            exp = np.where((prop >= 0) & (plen < Lmax), Wb[pid, np.minimum(plen, Lmax - 1)], -1); endw = (prop >= 0) & (plen == L)
            bad = ((prop >= 0) & ~endw & (xb != exp)) | ((prop >= 0) & (plen > L)) | (endw & ~ism); cb = np.r_[0, np.cumsum(bad)]; ok = (prop >= 0) & (cb[i] - cb[ps] == 0)
            pred[j] = np.where(ok & endw, -2, np.where(ok & (plen < L), exp, -1))
        # the plain word cache: counts of next letters after each prefix, over the words completed so far in this book
        cq = np.full(n, np.nan); tab = {}; ends = set(en.tolist()); words = {int(e): bytes(b[s:e]) for s, e in zip(st, en)}
        for k in range(n):
            P = bytes(b[ps[k]:k]); c = tab.get(P)
            if c: tot = sum(c.values()); cq[k] = (c.get(int(b[k]), 0) + (c.get(-1, 0) * markp[b[k]] if ism[k] else 0)) / tot
            if k in ends:
                wd = words[k]
                for r in range(len(wd) + 1): d = tab.setdefault(wd[:r], {}); key = wd[r] if r < len(wd) else -1; d[key] = d.get(key, 0) + 1
        far = np.zeros(n, bool); pv = T.prev[m]; ok = pv >= 0; dist = np.where(ok, st - (T.start[np.maximum(pv, 0)] - base), 0)
        for s, e, f in zip(st, en, ok & (dist > WINDOW)): far[s:e + 1] = f
        out.append(dict(pred=pred, plen=plen, cache=cq, markp=markp[xb] * ism, far=far, x=b)); base += n
        log(f"book {bi}: {n} bytes; observers bet on {100 * (pred >= 0).any(0).mean():.1f}% of the bytes and on {100 * (pred == -2).any(0).mean():.1f}% as a word end; the cache on {100 * (~np.isnan(cq)).mean():.1f}%")
    return out


def observe(a):
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f} s] {s}", flush=True); out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    O = choose(log=log); log(f"words cut at {bytes(O.marks)!r}, {O.kinds.K if O.kinds else 0} kinds, {len(O.chosen)} observers of {O.family_size}")
    for bi, d in enumerate(arrays(O, load("settings") + load("test"), log)): np.savez_compressed(str(out) + f".book{bi}.npz", **d)
    res = {"marks": list(map(int, O.marks)), "kinds": O.kinds.K if O.kinds else 0, "observers": [O.describe(f) for f in O.chosen], "gains": O.gains}
    Path(str(out) + ".json").write_text(json.dumps(res, indent=1)); [log(f"  {s}  (saves {g:.0f} bits on the 2 MB)") for s, g in zip(res["observers"], res["gains"])]


def selftest():
    """Small observers (150 KB); two pieces of the settings books. Changing one byte must leave everything before it as it was."""
    O = choose(150_000); print(f"words cut at {bytes(O.marks)!r}, {len(O.chosen)} observers"); S = [b[:60000].copy() for b in load("settings")[:2]]; A = arrays(O, S)
    for i0 in (31234, 45001):
        S2 = [b.copy() for b in S]; S2[1][i0] = ord("q") if S2[1][i0] != ord("q") else ord("z"); B = arrays(O, S2, log=lambda s: None); d0 = all(np.array_equal(A[0][k], B[0][k], equal_nan=True) for k in ("pred", "cache", "plen"))
        diff = lambda k: np.flatnonzero(np.any(np.atleast_2d((A[1][k] != B[1][k]) & ~(np.isnan(A[1][k]) & np.isnan(B[1][k])) if k == "cache" else A[1][k] != B[1][k]), 0))
        bet, score = min([diff(k)[0] for k in ("pred", "plen") if len(diff(k))] or [len(S[1])]), (diff("cache")[:1].tolist() or [len(S[1])])[0]
        print(f"byte {i0} of book 2 changed: book 1 unchanged {d0}; in book 2 the bets first change at byte {bet}, the cache's chance of the byte that came at byte {score}"); assert d0 and bet > i0 and score >= i0
    lp = [np.full(len(b), -8.) for b in S]; W = {k: np.concatenate([a[k] for a in A], -1) for k in ("pred", "plen", "cache", "markp", "x")}
    for kind in ("obs", "cache"): w = mix(np.concatenate(lp), W, kind); print(f"{kind}: 8 bits per byte alone, {float(-mix(np.concatenate(lp), W, kind, w).mean()):.4f} mixed")


def mix(lp, B, kind, w=None):
    """log2 chance of every byte after mixing. lp: log2 chance from the transformer. Returns bits per byte, or fits the weights if w is None."""
    import torch
    p = torch.tensor(2. ** lp, dtype=torch.float64)
    if kind == "obs":
        pred = torch.tensor(B["pred"].astype(np.int64)); x = torch.tensor(B["x"].astype(np.int64)); pl = torch.tensor(np.minimum(B["plen"], 4)); bucket = torch.where(pred == -2, 5, pl[None].expand_as(pred)); act = pred != -1
        q = torch.where(pred == -2, torch.tensor(B["markp"])[None].expand_as(pred).double(), (pred == x[None]).double()); idx = torch.arange(len(pred))[:, None] * 6 + bucket; npar = len(pred) * 6
        f = lambda W: ((p + (W[idx] * q * act).sum(0)) / (1 + (W[idx] * act).sum(0))).log2()
    else:
        c = torch.tensor(B["cache"]); act = ~torch.isnan(c); q = torch.nan_to_num(c); idx = torch.tensor(np.minimum(B["plen"], 5)); npar = 6
        f = lambda W: ((p + W[idx] * q * act) / (1 + W[idx] * act)).log2()
    if w is not None: return f(torch.tensor(w).exp())
    th = torch.full((npar,), -3., dtype=torch.float64, requires_grad=True); opt = torch.optim.LBFGS([th], max_iter=200, line_search_fn="strong_wolfe")
    def closure(): opt.zero_grad(); loss = -f(th.exp()).mean(); loss.backward(); return loss
    opt.step(closure); return th.detach().numpy()


def boot(d, nb, seed=0):
    """d: difference in bits at every byte of the test books (concatenated); blocks of 64 KB inside each book."""
    e = np.cumsum(nb); s = np.r_[0, e[:-1]]; blocks = [(a + k, min(a + k + BLOCK, b)) for a, b in zip(s, e) for k in range(0, b - a, BLOCK)]; S = np.array([d[a:b].sum() for a, b in blocks]); N = np.array([b - a for a, b in blocks])
    g = np.random.default_rng(seed); I = g.integers(0, len(blocks), (DRAWS, len(blocks))); v = S[I].sum(1) / N[I].sum(1); return d.sum() / len(d), np.quantile(v, [.025, .975])


def report(a):
    meta = json.loads(Path(a.obs + ".json").read_text()); B = [dict(np.load(a.obs + f".book{i}.npz")) for i in range(6)]; cat = lambda key, I: np.concatenate([B[i][key] for i in I], -1)
    S, Tt = range(3), range(3, 6); nb = [len(B[i]["x"]) for i in Tt]; D = {"obs": [], "cache": []}; far = cat("far", Tt)
    print("observers:"); [print(f"  {s}") for s in meta["observers"]]
    for run in a.runs:
        lpS = np.concatenate([np.load(run + ".settings.npz")[f"arr_{i}"] for i in range(3)]); lpT = np.concatenate([np.load(run + ".test.npz")[f"arr_{i}"] for i in range(3)]); alone = -lpT
        BS = {k: cat(k, S) for k in ("pred", "plen", "cache", "markp", "x")}; BT = {k: cat(k, Tt) for k in ("pred", "plen", "cache", "markp", "x")}; line = f"{Path(run).name}: alone {alone.mean():.4f}"
        for kind in ("obs", "cache"):
            w = mix(lpS, BS, kind); bits = -mix(lpT, BT, kind, w).numpy(); D[kind].append(bits - alone); line += f", with {kind} {bits.mean():.4f} ({(bits - alone).mean():+.4f}; on words last seen beyond the window {(bits - alone)[far].mean():+.4f} per byte, {far.mean() * 100:.1f}% of bytes)"
        print(line)
    for name, d, seeds in (("RULE A1, observers minus alone", np.mean(D["obs"], 0), [x.mean() for x in D["obs"]]), ("RULE A2, observers minus cache", np.mean(D["obs"], 0) - np.mean(D["cache"], 0), [(x - y).mean() for x, y in zip(D["obs"], D["cache"])]), ("cache minus alone (does not decide)", np.mean(D["cache"], 0), [x.mean() for x in D["cache"]])):
        m, (lo, hi) = boot(d, nb); met = hi < 0 and (not name.startswith("RULE A1") or all(s < 0 for s in seeds))
        print(f"{name}: {m:+.5f} bits per byte (95% {lo:+.5f} to {hi:+.5f}), by seed " + " ".join(f"{s:+.5f}" for s in seeds) + ("" if not name.startswith("RULE") else "   MET" if met else "   NOT met"))
    if a.wide:
        w = [json.loads(Path(r + ".json").read_text())["test"]["bpb"] for r in a.wide]; n = [json.loads(Path(r + ".json").read_text())["test"]["bpb"] for r in a.runs]; print(f"a window of {4 * WINDOW} bytes instead (does not decide): {np.mean(w) - np.mean(n):+.4f} bits per byte")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="do", required=True); s.add_parser("observe").add_argument("--out", required=True); s.add_parser("selftest")
    r = s.add_parser("report"); r.add_argument("obs"); r.add_argument("runs", nargs="+"); r.add_argument("--wide", nargs="*"); a = p.parse_args()
    {"observe": lambda: observe(a), "report": lambda: report(a), "selftest": selftest}[a.do]()
