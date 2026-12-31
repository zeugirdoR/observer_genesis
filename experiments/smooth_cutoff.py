"""Does the smooth TOI cutoff help a language model, or is it only less random? The plan is in SMOOTH_CUTOFF_PLAN.md.

Three ways to draw the next token, from the energy gaps dE = (largest logit) - (logit), at temperature T:
  smooth   weight (1 - dE/2T)^2 for dE < 2T                       (TOI, nu = 1/2)
  sharp    weight exp(-dE/T)    for dE < 2T                       (min-p with p = e^-2: the same tokens, the same slope at dE = 0)
  matched  weight exp(-dE/T')   for dE < 2T'                      (min-p again, cooled to T' < T until it is as random as smooth)
"As random" means the same average entropy per generated token. T' is found on the 200 problems that Phase 9A already used.
All arms of a problem use the same random numbers, which makes their differences less noisy.

  python experiments/smooth_cutoff.py run --model M --temp T --out F.json     calibration, then the arms, with checkpoints
  python experiments/smooth_cutoff.py report F1.json F2.json F3.json          the verdict (NumPy only)
  python experiments/smooth_cutoff.py check --model M                         tests of the sampler
"""
import argparse, gzip, hashlib, json, math, sys, time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
OLD_SEED, OLD, SEED, K, MAX_NEW, STOP = 2026, 200, 4242, 8, 768, (151645, 151643)
SYSTEM = "You are a careful mathematics problem solver. Solve step by step, showing each arithmetic calculation clearly, and end your response with `#### <number>` on the final line."
USER = "Problem:\n{}\n\nSolve step by step and end with `#### <final_number>`."


def problems(which):
    """old: the 200 problems of Phase 9A. new: the other 1,119 of the official GSM8K test set."""
    rows = json.loads((ROOT / "data" / "gsm8k_test.json").read_text()); p = np.random.default_rng(OLD_SEED).permutation(len(rows))
    return [(int(i), rows[i]["question"], rows[i]["answer"]) for i in (p[:OLD] if which == "old" else np.sort(p[OLD:]))]


def weights(gap, kind, T):
    """gap: sorted energy gaps, smallest first."""
    import torch
    u = gap / (2 * T); return torch.clamp(1 - u, min=0) ** 2 if kind == "smooth" else torch.exp(-gap / T) * (u < 1)


def entropy(w):
    import torch
    p = w / w.sum(-1, keepdim=True); return -torch.xlogy(p, p).sum(-1)


class Model:
    def __init__(self, name, batch):
        import torch, transformers
        self.torch, self.batch = torch, batch; self.tok = transformers.AutoTokenizer.from_pretrained(name); self.tok.padding_side = "left"
        self.cache = transformers.DynamicCache; self.net = transformers.AutoModelForCausalLM.from_pretrained(name, **{"dtype" if int(transformers.__version__.split(".")[0]) > 4 else "torch_dtype": torch.bfloat16}).cuda().eval(); self.name = name

    def prompt(self, q): return self.tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(q)}], tokenize=False, add_generation_prompt=True)

    def run(self, probs, kind, T, k, grid=None):
        """k answers to every problem. Returns the texts and, per answer, the number of tokens, the summed entropy, the summed number of
        tokens left alive, and with a grid of temperatures the summed entropies that `sharp` would have had in the same places."""
        torch = self.torch; jobs = [(i, r) for i in range(len(probs)) for r in range(k)]; text = {i: [None] * k for i in range(len(probs))}
        length = [len(self.tok(self.prompt(q))["input_ids"]) for _, q, _ in probs]; jobs.sort(key=lambda j: (length[j[0]], j)); stats = np.zeros((len(probs), k, 4 + (0 if grid is None else len(grid))))
        for b in range(0, len(jobs), self.batch):
            part = jobs[b:b + self.batch]; enc = self.tok([self.prompt(probs[i][1]) for i, _ in part], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            U = torch.tensor(np.stack([np.random.default_rng([SEED, probs[i][0], r]).random(MAX_NEW) for i, r in part]), device="cuda")
            out, st = self.generate(enc["input_ids"], enc["attention_mask"], kind, T, U, grid)
            for (i, r), o, s in zip(part, self.tok.batch_decode(out, skip_special_tokens=True), st): text[i][r] = o; stats[i, r] = s
        return text, stats

    def generate(self, ids, mask, kind, T, U, grid):
        """Finished answers leave the batch whenever half of it is done."""
        torch = self.torch; B = len(ids); at = torch.arange(B, device="cuda"); done = torch.zeros(B, dtype=torch.bool, device="cuda"); st = torch.zeros(B, 4 + (0 if grid is None else len(grid)), dtype=torch.float64, device="cuda"); st[:, 3] = 1
        past = self.cache(); stop = torch.tensor(STOP, device="cuda"); toks = torch.full((B, MAX_NEW), STOP[1], device="cuda"); pos = (mask.cumsum(-1) - 1).clamp(min=0); g = None if grid is None else torch.tensor(grid, device="cuda", dtype=torch.float64)[:, None, None]
        with torch.inference_mode():
            for s in range(MAX_NEW):
                x = self.net(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=past, use_cache=True, **self.last()).logits[:, -1].float(); live = (~done).double()
                if kind == "greedy": new = x.argmax(-1)
                else:
                    n = int((x.max(-1, keepdim=True).values - x < 2 * T).sum(-1)[~done].max()); top, idx = x.topk(min(max(n, 64), x.shape[-1]), -1); gap = (top[:, :1] - top).double()
                    w = weights(gap, kind, T); c = w.cumsum(-1); new = idx.gather(-1, (c <= U[at, s:s + 1] * c[:, -1:]).sum(-1, keepdim=True).clamp(max=idx.shape[-1] - 1))[:, 0]
                    st[at, 1] += live * entropy(w); st[at, 2] += live * (w > 0).sum(-1)
                    if g is not None: st[at, 4:] += (live[None] * entropy(weights(gap[None], "sharp", g))).T
                st[at, 0] += live; new = torch.where(done, stop[1], new); toks[at, s] = new; done = done | torch.isin(new, stop); st[at, 3] = (~done).double()
                if bool(done.all()): break
                ids = new[:, None]; mask = torch.cat([mask, mask.new_ones(len(mask), 1)], 1); pos = pos[:, -1:] + 1
                if int(done.sum()) * 2 >= len(done): keep = (~done).nonzero()[:, 0]; past.batch_select_indices(keep); ids, mask, pos, at, done = ids[keep], mask[keep], pos[keep], at[keep], done[keep]
        return toks, st.cpu().numpy()

    def last(self):
        """Ask only for the logits of the last place. The name of the option changed between versions."""
        import inspect
        if not hasattr(self, "_last"): p = inspect.signature(self.net.forward).parameters; self._last = {k: 1 for k in ("logits_to_keep", "num_logits_to_keep") if k in p}
        return self._last


def grade(probs, text):
    from observer_genesis.qwen_toi import extract_gsm8k_pred as answer, gsm8k_matches as right
    out = []
    for i, (pid, _, sol) in enumerate(probs): gold = answer(sol); a = [answer(t) for t in text[i]]; out.append({"id": pid, "gold": gold, "answers": a, "hits": [int(right(x, gold)) for x in a]})
    return out


def rate(st): return float(st[..., 1].sum() / st[..., 0].sum())


def calibrate(m, T, probs, k, log):
    """The temperature at which the sharp cutoff has the entropy per token of the smooth one."""
    grid = T * np.linspace(.4, 1, 61); _, s = m.run(probs, "smooth", T, k, grid); h = rate(s); hs = s[..., 4:].sum((0, 1)) / s[..., 0].sum(); t = float(np.interp(h, hs, grid)); slope = float(np.interp(t, (grid[1:] * grid[:-1]) ** .5, np.diff(np.log(hs)) / np.diff(np.log(grid))))
    _, a = m.run(probs, "sharp", t, k); first = rate(a); c = {"T": T, "smooth": h, "same_places": t, "own_places": first, "slope": slope, "corrected": abs(math.log(first / h)) > .02}
    if c["corrected"]: t *= math.exp(math.log(h / first) / slope)
    c["matched"] = t; log(f"calibration {c}"); return c


def run(a):
    out = Path(a.out); d = json.loads(out.read_text()) if out.exists() else {}; t0 = time.time()
    def log(s): print(f"[{time.time() - t0:7.0f} s] {s}", flush=True)
    for f in (Path(__file__), ROOT / "SMOOTH_CUTOFF_PLAN.md"): log(f"sha256 {hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
    m = Model(a.model, a.batch); log(f"{a.model} on {m.torch.cuda.get_device_name()}"); d.update(model=a.model, T=a.temp, k=a.k, seed=SEED, max_new=MAX_NEW, arms=d.get("arms", {})); save = lambda: out.write_text(json.dumps(d))
    old, new = problems("old")[:a.old], problems("old" if a.dev else "new")[:a.limit]
    if "calibration" not in d: d["calibration"] = calibrate(m, a.temp, old, a.k, log); save()
    arms = {"smooth": ("smooth", a.temp), "sharp": ("sharp", a.temp), "matched": ("sharp", d["calibration"]["matched"])}
    if a.greedy: arms["greedy"] = ("greedy", 1.)
    for name, (kind, T) in arms.items():
        if name in d["arms"]: continue
        text, st = m.run(new, kind, T, 1 if kind == "greedy" else a.k); r = grade(new, text)
        d["arms"][name] = {"kind": kind, "T": T, "entropy": rate(st), "alive": float(st[..., 2].sum() / st[..., 0].sum()), "tokens": float(st[..., 0].mean()), "cut_short": float(st[..., 3].mean()), "items": r, "entropy_sum": st[..., 1].round(4).tolist(), "n_tokens": st[..., 0].astype(int).tolist()}; save()
        with gzip.open(out.with_suffix(f".{name}.texts.gz"), "wt") as f: json.dump([text[i] for i in range(len(new))], f)
        log(f"{name:8s} T {T:.4f}  right {np.mean([x['hits'] for x in r]):.4f}  entropy {d['arms'][name]['entropy']:.5f}  alive {d['arms'][name]['alive']:.3f}  tokens {d['arms'][name]['tokens']:.0f}  cut short {d['arms'][name]['cut_short']:.4f}")
    log("done")


def measures(arm):
    """Per problem: share of right answers, right by majority, any right, number of different answers."""
    o = []
    for x in arm["items"]: v = [y for y in x["answers"] if y is not None]; best = Counter(v).most_common(1)[0][0] if v else None; o.append((np.mean(x["hits"]), float(best is not None and abs(float(best) - float(x["gold"])) < 1e-4), max(x["hits"]), len(set(v))))
    return np.array(o, float)


def interval(x): m, s = x.mean(), x.std(ddof=1) / len(x) ** .5; return m, s, m - 1.962 * s, m + 1.962 * s


def report(files):
    D = [json.loads(Path(f).read_text()) for f in files]; M = [{k: measures(v) for k, v in d["arms"].items()} for d in D]; n = len(M[0]["smooth"]); names = ("right answers", "right by majority", "any right", "different answers")
    print(f"{D[0]['model']}, {n} problems, {D[0]['k']} answers each\n   T  arm       own T   right  majority  any   different  entropy/token  alive  cut short")
    for d, m in zip(D, M):
        for k, v in m.items(): a = d["arms"][k]; print(f"{d['T']:4.1f}  {k:8s} {a['T']:6.3f}  {100 * v[:, 0].mean():5.2f}  {100 * v[:, 1].mean():6.2f}  {100 * v[:, 2].mean():5.2f}  {v[:, 3].mean():8.3f}  {a['entropy']:11.5f}  {a['alive']:6.2f}  {100 * a['cut_short']:5.2f}%")
    res = {}
    for other in ("sharp", "matched"):
        print(f"\nsmooth minus {other}, in points, with 95% interval (each problem is one observation)")
        for j, name in enumerate(names):
            s = 1 if j == 3 else 100; per = [s * (m["smooth"][:, j] - m[other][:, j]) for m in M]; r = interval(np.mean(per, 0)); res[other, j] = r
            print(f"  {name:18s} {r[0]:+.3f} +- {r[1]:.3f}  ({r[2]:+.3f} to {r[3]:+.3f})   by temperature " + "  ".join("%+.2f" % x.mean() for x in per))
    off, adj = [], []
    for d, m in zip(D, M):
        h = {k: d["arms"][k]["entropy"] for k in ("smooth", "sharp", "matched")}; off.append(h["matched"] / h["smooth"] - 1); f = (h["smooth"] - h["matched"]) / (h["sharp"] - h["matched"]); adj.append(100 * (m["smooth"][:, 0] - (1 - f) * m["matched"][:, 0] - f * m["sharp"][:, 0]))
    print("\nentropy of matched against smooth: " + ", ".join(f"{100 * x:+.2f}%" for x in off)); A = interval(np.mean(adj, 0)); print("smooth minus matched, moved along the sharp family to exactly equal entropy: %+.3f +- %.3f  (%+.3f to %+.3f)" % A)
    r1, r2 = res["sharp", 0], res["matched", 0] if max(map(abs, off)) <= .02 else A
    print(f"\nrule 1, better than the sharp cutoff at the same temperature: {'MET' if r1[2] > 0 else 'NOT met'}")
    print(f"rule 2, better than the sharp cutoff that is equally random:  {'MET' if r2[2] > 0 else 'NOT met'}" + ("" if r2[2] > 0 else "; the sharp cutoff is better" if r2[3] < 0 else f"; a gain of one point or more is {'ruled out' if r2[3] < 1 else 'not ruled out'}"))


def check(a):
    """The sampler against exact laws, the loop against Hugging Face, and the hidden repetition penalty."""
    import torch
    rng = torch.Generator().manual_seed(0); gap = (torch.randn(1, 3000, generator=rng, dtype=torch.float64) * 2).sort(descending=True).values; gap = gap[:, :1] - gap
    for kind in ("smooth", "sharp"):
        w = weights(gap, kind, 1.4)[0]; c = w.cumsum(-1); u = torch.rand(400000, generator=rng, dtype=torch.float64); i = torch.searchsorted(c, u * c[-1], right=True); f = torch.bincount(i, minlength=3000) / len(u); p = w / w.sum(); k = p * len(u) > 5
        print(f"{kind}: chi2 {float((len(u) * (f - p) ** 2 / p)[k].sum()):.0f} for {int(k.sum()) - 1} degrees of freedom, slope at 0 {float((weights(torch.tensor([1e-6], dtype=torch.float64), kind, 1.4).log() / 1e-6)):.5f} (wanted {-1 / 1.4:.5f}), tokens alive {int((w > 0).sum())}")
    m = Model(a.model, 8); P = problems("old")[:8]; t, _ = m.run(P, "greedy", 1., 1); enc = m.tok([m.prompt(q) for _, q, _ in P], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    for pen in (1., None):
        kw = {} if pen is None else {"repetition_penalty": pen}; g = m.net.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None, **kw); s = m.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print("greedy texts equal to Hugging Face with", "its own default settings" if pen is None else "no repetition penalty", sum(s[i] == t[i][0] for i in range(8)), "of 8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="do", required=True); r = s.add_parser("run"); r.add_argument("--model", required=True); r.add_argument("--temp", type=float, required=True); r.add_argument("--out", required=True); r.add_argument("--batch", type=int, default=256); r.add_argument("--k", type=int, default=K); r.add_argument("--old", type=int, default=OLD); r.add_argument("--limit", type=int); r.add_argument("--dev", action="store_true", help="use the old problems for the arms too"); r.add_argument("--greedy", action="store_true")
    s.add_parser("report").add_argument("files", nargs="+"); s.add_parser("check").add_argument("--model", required=True); a = p.parse_args(); report(a.files) if a.do == "report" else check(a) if a.do == "check" else run(a)
