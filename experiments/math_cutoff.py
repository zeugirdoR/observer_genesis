"""The smooth cutoff against an equally random sharp one, on MATH. The plan is in MATH_CUTOFF_PLAN.md. The generation loop is the one of smooth_cutoff.py.

Only problems whose published answer is a plain number or fraction are used (math_answers.py), so right and wrong are exact.
  smooth    (1 - dE/2T)^2 for dE < 2T                    matched   exp(-dE/T') for dE < 2T', T' < T, as random as smooth
  sharp     exp(-dE/T) for dE < 2T                       nu=x      (1 - x dE/T)^(1/x) for dE < T/x     (a cutoff of another width, p = e^(-1/x))

  python experiments/math_cutoff.py trial --model M --temp T --out F.json      training problems: finds T', measures the spread, tries the widths
  python experiments/math_cutoff.py trial-report F1.json F2.json               never says whether smooth or matched is ahead
  python experiments/math_cutoff.py main --model M --temp T --matched T' --part i/n --out F.json       test problems (every n-th from the i-th)
  python experiments/math_cutoff.py report F*.json                             the verdict (NumPy only)
  python experiments/math_cutoff.py selftest                                   the verdict on made-up data with a known truth
"""
import argparse, gzip, hashlib, json, math, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import smooth_cutoff as sc, math_answers as ma

ROOT, SEED, PICK, K, SHARP, TOKENS = sc.ROOT, 5151, 99, 8, 4061, 300000; sc.MAX_NEW = 2048
SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
_weights = sc.weights
def weights(gap, kind, T):
    """`nu=x` is called with T/(2x) in place of T, so that the loop's reach 2T is the reach of the cutoff."""
    import torch
    return torch.clamp(1 - gap / (2 * T), min=0) ** (1 / float(kind[3:])) if kind.startswith("nu=") else _weights(gap, kind, T)
sc.weights = weights


def problems(which, n=None):
    """(id, text, answer). The training problems are in a random order, the test problems too, so that the first 1,000 are a fair sample."""
    R = json.loads((ROOT / "data" / f"math_{which}.json").read_text()); P = [(i + 100000 * (which == "train"), r["problem"], a) for i, r in enumerate(R) if (a := ma.answer(r["solution"])) is not None]
    return [P[i] for i in np.random.default_rng([PICK, which == "train"]).permutation(len(P))[:n]]


class Crowd:
    """Answers of one model, batch by batch, kept in a file so that a stopped run goes on where it was."""
    def __init__(self, a):
        self.t0, self.out = time.time(), Path(a.out); self.parts = self.out.with_suffix(".parts.json"); self.have = json.loads(self.parts.read_text()) if self.parts.exists() else {}
        for f in ("math_cutoff.py", "math_answers.py", "smooth_cutoff.py", "../MATH_CUTOFF_PLAN.md", "../data/math_train.json", "../data/math_test.json"): p = ROOT / "experiments" / f; self.log(f"sha256 {hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else 'none'}  {p.name}")
        self.m = sc.Model(a.model, a.batch); self.log(f"{a.model} on {self.m.torch.cuda.get_device_name()}")

    def log(self, s): print(f"[{time.time() - self.t0:7.0f} s] {s}", flush=True)

    def save(self): t = self.parts.with_suffix(".tmp"); t.write_text(json.dumps(self.have)); t.replace(self.parts)

    def run(self, name, probs, kind, T, k=K, grid=None):
        """k answers to every problem: texts, and per answer tokens, entropy, tokens alive, cut short, and the entropies sharp would have on a grid."""
        m, torch = self.m, self.m.torch; own = self.have.setdefault(name, {"kind": kind, "T": T, "a": {}})["a"]; Te = T / (2 * float(kind[3:])) if kind.startswith("nu=") else T
        text = {p[0]: m.tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p[1]}], tokenize=False, add_generation_prompt=True) for p in probs}; size = {i: len(m.tok(s)["input_ids"]) for i, s in text.items()}
        jobs = sorted(((p[0], r) for p in probs for r in range(k) if f"{p[0]} {r}" not in own), key=lambda j: (-size[j[0]], j)); most = m.batch
        while jobs:
            part = jobs[:max(1, min(most, m.batch, TOKENS // size[jobs[0][0]]))]; e = m.tok([text[i] for i, _ in part], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); U = torch.tensor(np.stack([np.random.default_rng([SEED, i, r]).random(sc.MAX_NEW) for i, r in part]), device="cuda")
            try: out, s = m.generate(e["input_ids"], e["attention_mask"], kind, Te, U, grid)
            except torch.OutOfMemoryError: out = None
            if out is None: most = max(1, len(part) // 2); torch.cuda.empty_cache(); self.log(f"out of memory with {len(part)} answers, now {most}"); assert len(part) > 1; continue
            for (i, r), o, v in zip(part, m.tok.batch_decode(out, skip_special_tokens=True), s): own[f"{i} {r}"] = [o, [float(f"{x:.6g}") for x in v]]
            jobs = jobs[len(part):]; self.save(); self.log(f"{name}: {len(part)} answers of up to {size[part[0][0]]} + {int(s[:, 0].max())} tokens, {len(jobs)} to go")
        return np.array([[own[f"{p[0]} {r}"][1] for r in range(k)] for p in probs])

    def write(self, probs, d, k=K):
        """The result file: answers as fractions, right or wrong, tokens and entropy, without the texts, which go into a separate file."""
        d["arms"] = {}
        for name, v in self.have.items():
            P = [p for p in probs if all(f"{p[0]} {r}" in v["a"] for r in range(k))]; A = [[ma.answer(v["a"][f"{p[0]} {r}"][0]) for r in range(k)] for p in P]; st = np.array([[v["a"][f"{p[0]} {r}"][1] for r in range(k)] for p in P])
            d["arms"][name] = {"kind": v["kind"], "T": v["T"], "entropy": sc.rate(st), "tokens": float(st[..., 0].mean()), "cut_short": float(st[..., 3].mean()), "no_answer": float(np.mean([x is None for a in A for x in a])), "ids": [p[0] for p in P], "gold": [str(p[2]) for p in P], "answers": [[str(x) if x is not None else None if (b := ma.boxed(v["a"][f"{p[0]} {r}"][0])) is None else "~" + "".join(b.split()) for r, x in enumerate(a)] for p, a in zip(P, A)],
                               "hits": [[int(x == p[2]) for x in a] for p, a in zip(P, A)], "entropy_sum": st[..., 1].round(4).tolist(), "n_tokens": st[..., 0].astype(int).tolist()}
        self.out.write_text(json.dumps(d))
        with gzip.open(self.out.with_suffix(".texts.gz"), "wt") as f: json.dump({n: {i: x[0] for i, x in v["a"].items()} for n, v in self.have.items()}, f)


def trial(a):
    c = Crowd(a); P = problems("train", a.limit); T = a.temp; grid = T * np.linspace(.4, 1, 61); s = c.run("smooth", P, "smooth", T, grid=grid)
    h = sc.rate(s); hs = s[..., 4:].sum((0, 1)) / s[..., 0].sum(); t = float(np.interp(h, hs, grid)); slope = float(np.interp(t, (grid[1:] * grid[:-1]) ** .5, np.diff(np.log(hs)) / np.diff(np.log(grid)))); first = sc.rate(c.run("matched_first", P, "sharp", t)); t2 = t * math.exp(math.log(h / first) / slope)
    c.log(f"T {T}: smooth has entropy {h:.5f}; sharp at {t:.4f} has it in the same places and {first:.5f} in its own; corrected T' {t2:.4f}"); d = {"model": a.model, "T": T, "calibration": {"smooth": h, "same_places": t, "own_places": first, "slope": slope, "matched": t2}}
    for nu in (.35, .7): c.run(f"nu={nu}", P, f"nu={nu}", T)
    c.write(P, d); [c.log(f"{n}: entropy {v['entropy']:.5f}, tokens {v['tokens']:.0f}, cut short {100 * v['cut_short']:.2f}%, no answer {100 * v['no_answer']:.2f}%") for n, v in d["arms"].items()]; c.log("done")


def trial_report(files):
    """The spread of smooth minus matched between problems, without its mean, and what the widths do for sure and unsure problems."""
    D = [json.loads(Path(f).read_text()) for f in files]; n = len(D[0]["arms"]["smooth"]["ids"]); H = lambda d, a: 100 * np.array(d["arms"][a]["hits"], float); N = len(problems("test")); Phi = lambda x: .5 * (1 + math.erf(x / 2 ** .5))
    def var(k): return np.mean([np.var(np.mean([H(d, "smooth")[:, q].mean(1) - H(d, "matched_first")[:, q].mean(1) for d in D], 0), ddof=1) for q in ([list(range(8))] if k == 8 else [[0, 1, 2, 3], [4, 5, 6, 7], [0, 2, 4, 6], [1, 3, 5, 7]])])
    v4, v8 = var(4), var(8); v = {8: v8, 16: max(1.5 * v8 - .5 * v4, v8 / 2)}; print(f"{n} training problems, both temperatures; {N} test problems")
    for k, x in v.items(): e = (x / N) ** .5; print(f"  {k:2d} answers: spread {x ** .5:.2f} points, error {e:.3f}, chance to see an edge of 0.33 points {Phi(.33 / e - 1.96):.2f}")
    ent = np.array(D[0]["arms"]["smooth"]["entropy_sum"]).sum(1) / np.array(D[0]["arms"]["smooth"]["n_tokens"]).sum(1); g = np.argsort(np.argsort(ent)) * 3 // n
    for d in D:
        c = d["calibration"]; print(f"T {d['T']}: T' {c['matched']:.4f} (first {c['same_places']:.4f}); entropies: " + ", ".join(f"{a} {x['entropy']:.4f}" for a, x in d["arms"].items()) + "; cut short: " + ", ".join(f"{100 * x['cut_short']:.2f}%" for x in d["arms"].values()))
        for k, name in enumerate(("sure third", "middle third", "unsure third")): r = {a: H(d, a)[g == k].mean(1) for a in ("nu=0.35", "smooth", "nu=0.7")}; b = [r[a] - r["smooth"] for a in ("nu=0.35", "nu=0.7")]; print(f"   {name:12s} right at nu 0.35, 0.5, 0.7: " + "  ".join(f"{x.mean():5.1f}" for x in r.values()) + "   against 0.5: " + "  ".join(f"{x.mean():+.2f} +- {x.std(ddof=1) / len(x) ** .5:.2f}" for x in b))


def main(a):
    c = Crowd(a); i, n = map(int, a.part.split("/")); P = problems("test")[:a.limit]; Q = P[i::n]
    c.run("smooth", Q, "smooth", a.temp, a.k); c.run("matched", Q, "sharp", a.matched, a.k); c.run("sharp", P[:SHARP][i::n], "sharp", a.temp, a.k)
    d = {"model": a.model, "T": a.temp, "matched": a.matched, "part": a.part, "k": a.k}; c.write(Q, d, a.k); [c.log(f"{x}: {len(v['ids'])} problems, entropy {v['entropy']:.5f}, tokens {v['tokens']:.0f}, cut short {100 * v['cut_short']:.2f}%, no answer {100 * v['no_answer']:.2f}%") for x, v in d["arms"].items()]; c.log("done")


def gather(files):
    """All parts together, per temperature and arm: right answers, different answers, votes, entropy and tokens of every problem, in one order."""
    G = {}
    for f in files:
        d = json.loads(Path(f).read_text())
        for name, v in d["arms"].items():
            g = G.setdefault(d["T"], {}).setdefault(name, {})
            for i, gold, a, h, e, t, in zip(v["ids"], v["gold"], v["answers"], v["hits"], v["entropy_sum"], v["n_tokens"]):
                c = {}; [c.__setitem__(x, c.get(x, 0) + 1) for x in a if x is not None]; top = [x for x, m in c.items() if m == max(c.values())] if c else []; assert i not in g
                g[i] = (100 * np.mean(h), len(c), 100 * (gold in top) / len(top) if top else 0., 100. * max(h), sum(e), sum(t))
    out = {}
    for T, g in sorted(G.items()): ids = sorted(g["smooth"]); assert ids == sorted(g["matched"]); sub = np.array([i in g["sharp"] for i in ids]); out[T] = {"sub": sub, **{n: np.array([g[n].get(i, (np.nan,) * 6) for i in ids]) for n in ("smooth", "matched", "sharp")}}
    return out


def verdict(D, draws=4000, seed=1):
    """Smooth minus matched, moved along the sharp family until (1) the entropy per token or (2) the number of different answers is equal. The slope of
    that family comes from the problems that also have the sharp arm. Averaged over temperatures. 95% intervals from drawing problems again."""
    n = len(next(iter(D.values()))["sub"]); sub = next(iter(D.values()))["sub"]; S, R = np.flatnonzero(sub), np.flatnonzero(~sub); assert all((d["sub"] == sub).all() for d in D.values())
    def value(W):                                     # W: how often every problem was drawn, one row per draw
        w, ws = W / W.sum(1, keepdims=True), W[:, S] / W[:, S].sum(1, keepdims=True); o = np.zeros((4, len(W)))
        for d in D.values():
            s, m, h, ms = d["smooth"], d["matched"], d["sharp"][S], d["matched"][S]; ent = lambda W, x: (W @ x[:, 4]) / (W @ x[:, 5]); gain = w @ (s[:, 0] - m[:, 0]); step = ws @ (h[:, 0] - ms[:, 0])
            f1 = (ent(w, s) - ent(w, m)) / (ent(ws, h) - ent(ws, ms)); f2 = (w @ (s[:, 1] - m[:, 1])) / (ws @ (h[:, 1] - ms[:, 1])); o += np.array([gain - f1 * step, gain - f2 * step, gain, w @ (s[:, 2] - m[:, 2])]) / len(D)
        return o
    g = np.random.default_rng(seed); point = value(np.ones((1, n)))[:, 0]; W = np.zeros((draws, n)); W[:, S] = g.multinomial(len(S), np.full(len(S), 1 / len(S)), draws); W[:, R] = g.multinomial(len(R), np.full(len(R), 1 / len(R)), draws) if len(R) else 0
    B = np.concatenate([value(W[i:i + 500]) for i in range(0, draws, 500)], 1); return point, B.std(1), np.quantile(B, [.025, .975], axis=1).T


def report(files):
    D = gather(files); d0 = next(iter(D.values())); print(f"{len(d0['sub'])} MATH test problems, {int(d0['sub'].sum())} of them also with plain sharp"); assert len(d0["sub"]) == len(problems("test")) and d0["sub"].sum() == SHARP
    for T, d in D.items():
        for a in ("smooth", "matched", "sharp"): x = d[a][~np.isnan(d[a][:, 0])]; print(f"  T {T} {a:8s} right {x[:, 0].mean():6.2f}  vote {x[:, 2].mean():6.2f}  any {x[:, 3].mean():6.2f}  different {x[:, 1].mean():.3f}  entropy {x[:, 4].sum() / x[:, 5].sum():.5f}")
    p, s, q = verdict(D, 20000)
    for name, x, e, (l, h) in zip(("RULE 1, equal entropy", "RULE 2, equal number of different answers", "without any correction", "vote (does not decide)"), p, s, q): print(f"{name}: smooth minus matched {x:+.3f} +- {e:.3f} (95% {l:+.3f} to {h:+.3f})" + ("" if not name.startswith("RULE") else "   MET" if l > 0 else "   NOT met" + ("; sharp is better" if h < 0 else "")))
    for T, d in D.items(): x = d["smooth"][:, 0] - d["matched"][:, 0]; print(f"  T {T}: {x.mean():+.3f} +- {x.std(ddof=1) / len(x) ** .5:.3f}")
    a, b = np.array([.321, p[0]]), np.array([.146, s[0]]) ** -2.; m, e = (a * b).sum() / b.sum(), b.sum() ** -.5; print(f"GSM8K and MATH together, weighted by precision (does not decide): {m:+.3f} +- {e:.3f} (95% {m - 1.96 * e:+.3f} to {m + 1.96 * e:+.3f})")


def selftest(only=None, seed=None):
    """Made-up problems: skill differs between them, cooling raises the score a little, smooth has a gift of `edge` points. How often is each rule met?"""
    g = np.random.default_rng(seed if seed is not None else 0 if only is None else only); n, runs = 4061, 150
    def make(edge, cool):
        D = {}; u, spread = g.beta(2.2, .6, n), g.gamma(2, .05, n)
        for T in (1.4, 1.8):
            d = {"sub": np.arange(n) < SHARP}; noise = g.normal(0, 4, n)
            for a, h, e in (("smooth", 1., edge), ("matched", cool, 0.), ("sharp", 1.4, 0.)): p = np.clip(u + e / 100 - .02 * (h - 1), 0, 1); r = 100 * g.binomial(8, p) / 8; t = g.normal(4000, 300, n); d[a] = np.stack([r, 1 + g.poisson(.8 * h * (1 - p) * 2 + .02), r, r, t * h * (.1 + spread), t], 1)
            d["sharp"][SHARP:] = np.nan; D[T] = d
        return D
    for j, (edge, cool) in enumerate(((0, 1.), (0, 1.03), (0, .95), (.8, 1.03), (.33, 1.03))):
        if only is not None and j != only: continue
        V = [verdict(make(edge, cool), 400, k) for k in range(runs)]; P = np.array([v[0] for v in V]); print(f"plain sharp on {SHARP} problems; true edge {edge}, matched entropy {cool}: rule 1 mean {P[:, 0].mean():+.3f}, spread {P[:, 0].std():.3f}, claimed error {np.mean([v[1][0] for v in V]):.3f}, met {np.mean([v[2][0, 0] > 0 for v in V]):.3f}; rule 2 mean {P[:, 1].mean():+.3f}, spread {P[:, 1].std():.3f}, claimed error {np.mean([v[1][1] for v in V]):.3f}, met {np.mean([v[2][1, 0] > 0 for v in V]):.3f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="do", required=True); r = s.add_parser("trial"); r.add_argument("--model", required=True); r.add_argument("--temp", type=float, required=True); r.add_argument("--out", required=True); r.add_argument("--batch", type=int, default=768); r.add_argument("--limit", type=int, default=600)
    r = s.add_parser("main"); r.add_argument("--model", required=True); r.add_argument("--temp", type=float, required=True); r.add_argument("--matched", type=float, required=True); r.add_argument("--part", default="0/1"); r.add_argument("--k", type=int, default=K); r.add_argument("--out", required=True); r.add_argument("--batch", type=int, default=768); r.add_argument("--limit", type=int)
    s.add_parser("trial-report").add_argument("files", nargs="+"); s.add_parser("report").add_argument("files", nargs="+"); r = s.add_parser("selftest"); r.add_argument("--sharp", type=int, default=SHARP); r.add_argument("--only", type=int); r.add_argument("--seed", type=int); a = p.parse_args()
    {"trial": lambda: trial(a), "main": lambda: main(a), "trial-report": lambda: trial_report(a.files), "report": lambda: report(a.files), "selftest": lambda: (globals().__setitem__("SHARP", a.sharp), selftest(a.only, a.seed))}[a.do]()
