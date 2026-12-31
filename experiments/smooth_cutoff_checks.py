"""Checks of the smooth cutoff test, written after the run. They do not change its verdict.

  python experiments/smooth_cutoff_checks.py results             other ways to look at the saved results (NumPy only)
  python experiments/smooth_cutoff_checks.py rescore FOLDER      scores the saved texts again with a separate answer reader
  python experiments/smooth_cutoff_checks.py loop MODEL N        greedy texts of our loop against Hugging Face: where they part, how far
                                                                 apart the two tokens were. Rounding can only flip near ties.
"""
import gzip, json, re, sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; TT = ("1.0", "1.4", "1.8"); n = 1119


def load(): return {T: json.loads((HERE / f"smooth_cutoff_7B_T{T}.json").read_text())["arms"] for T in TT}


def results():
    J, A, rng = load(), ("smooth", "sharp", "matched"), np.random.default_rng(2); I = rng.integers(0, n, (20000, n))
    right = lambda a, TT=TT: 100 * np.mean([[np.mean(i["hits"]) for i in J[T][a]["items"]] for T in TT], 0)
    u = {a: np.mean([[len({y for y in i["answers"] if y is not None}) for i in J[T][a]["items"]] for T in TT], 0) for a in A}; p = {a: right(a) for a in A}
    for o in ("sharp", "matched"):
        x = p["smooth"] - p[o]; f = rng.choice([-1, 1], (20000, n)) @ x / n; print(f"smooth minus {o}: {x.mean():+.3f}, chance by random sign flips {np.mean(abs(f) >= abs(x.mean())):.4f}; better on {(x > 0).sum()} problems, worse on {(x < 0).sum()}, level on {(x == 0).sum()}")
    def equal(w, i): f = (w["smooth"][i].mean() - w["matched"][i].mean()) / (w["sharp"][i].mean() - w["matched"][i].mean()); return p["smooth"][i].mean() - (1 - f) * p["matched"][i].mean() - f * p["sharp"][i].mean()
    b = np.array([equal(u, i) for i in I]); print("at an equal number of different answers instead of equal entropy: %+.3f, 95%% %+.3f to %+.3f" % (equal(u, np.arange(n)), *np.quantile(b, [.025, .975])))
    x = p["smooth"] - p["matched"]; s = x.std(ddof=1); print("spread of the difference between problems, all temperatures %.2f points, T = 1.4 and 1.8 only %.2f" % (s, (right("smooth", TT[1:]) - right("matched", TT[1:])).std(ddof=1)))
    g = 100 * np.array([i["hits"][0] for i in J["1.0"]["greedy"]["items"]])
    for T in TT: x = g - right("smooth", (T,)); print(f"greedy minus smooth at T = {T}: {x.mean():+.2f} +- {x.std(ddof=1) / n ** .5:.2f}")


def rescore(folder):
    rows = json.loads((HERE.parent / "data" / "gsm8k_test.json").read_text()); num = re.compile(r"-?\d[\d,]*(?:\.\d+)?"); J = load(); tot = dif = 0; R = {}
    def last(s):
        m = num.findall(s)
        try: return Decimal(m[-1].replace(",", "")) if m else None
        except InvalidOperation: return None
    for T in TT:
        for a, v in J[T].items():
            X = json.load(gzip.open(Path(folder) / f"smooth_cutoff_7B_T{T}.{a}.texts.gz", "rt")); h = [[last(t.split("####")[-1]) == last(rows[i["id"]]["answer"].split("####")[1]) for t in x] for i, x in zip(v["items"], X, strict=True)]
            R[T, a] = np.mean(np.array(h, float), 1); h0 = [i["hits"] for i in v["items"]]; tot += sum(map(len, h)); dif += sum(int(p) != q for x, y in zip(h, h0) for p, q in zip(x, y))
    print(f"{tot} answers, {dif} scored differently")
    for o in ("sharp", "matched"): x = 100 * np.mean([R[T, "smooth"] - R[T, o] for T in TT], 0); m, s = x.mean(), x.std(ddof=1) / n ** .5; print(f"smooth minus {o}: {m:+.3f} +- {s:.3f} ({m - 1.962 * s:+.3f} to {m + 1.962 * s:+.3f})")


def loop(name, count):
    import torch; sys.path.insert(0, str(HERE)); import smooth_cutoff as c
    m = c.Model(name, 8); P = c.problems("old")[:count]; enc = lambda P: m.tok([m.prompt(q) for _, q, _ in P], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    def cut(x): return x[:next((i + 1 for i, t in enumerate(x) if t in c.STOP), len(x))]
    def hf(P): e = enc(P); return [cut(x.tolist()) for x in m.net.generate(**e, max_new_tokens=c.MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.)[:, e["input_ids"].shape[1]:]]
    def ours(P): e = enc(P); return [cut(x) for x in m.generate(e["input_ids"], e["attention_mask"], "greedy", 1., None, None)[0].tolist()]
    same, gaps = {}, {}
    for b in range(0, count, 8):
        p = P[b:b + 8]; A, B, C = ours(p), hf(p), [hf([q])[0] for q in p]
        for q, x, y, z in zip(p, A, B, C):
            for k, u, v in (("our loop against Hugging Face", x, y), ("Hugging Face, one by one against in a batch", z, y)):
                gaps.setdefault(k, []); same[k] = same.get(k, 0) + (u == v)
                if u == v: continue
                i = next(i for i, (s, t) in enumerate(zip(u, v)) if s != t); ids = m.tok(m.prompt(q[1]), add_special_tokens=False)["input_ids"] + u[:i]
                with torch.inference_mode(): l = m.net(input_ids=torch.tensor([ids], device="cuda")).logits[0, -1].float()
                gaps[k].append(float(l.max() - min(l[u[i]], l[v[i]])))
    for k in same: print(f"{k}: same text {same[k]} of {count}; at the first difference the two tokens were apart by: " + (" ".join("%.3f" % g for g in sorted(gaps[k])) or "-"))


if __name__ == "__main__": results() if sys.argv[1] == "results" else rescore(sys.argv[2]) if sys.argv[1] == "rescore" else loop(sys.argv[2], int(sys.argv[3]))
