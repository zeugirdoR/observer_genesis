"""Do observers with different priors vote better than observers who share one prior? The plan is in DIVERSE_OBSERVERS_PLAN.md.

A crowd is 8 answers to a problem by the same model at the same temperature. An observer's prior is something it is told before the problem:
  examples   4 solved problems, drawn from the GSM8K training set with the observer's own Dirichlet(1/2) weights
  methods    one of 8 ways to go about a problem
In a `different` crowd every observer has its own prior. In a `same` crowd all 8 have the prior of one of those observers, picked at random for every
problem. So an answer is as good on average in both crowds, and only the diversity differs. Random numbers are shared between the crowds.

  python experiments/diverse_observers.py run --model M --kind examples --out F.json [--pilot]
  python experiments/diverse_observers.py report F_examples.json F_methods.json         the verdict (NumPy only)
  python experiments/diverse_observers.py show                                          two prompts, and tests of the draws
"""
import argparse, gzip, hashlib, json, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import smooth_cutoff as sc

ROOT, K, T, SHOTS, SEED, Z = sc.ROOT, 8, 1.4, 4, 777, 2.2414   # Z: two-sided 97.5%, because there are two kinds of prior
sc.MAX_NEW = 1024; TOKENS = 300000      # prompt tokens in a batch, for memory
METHODS = ("First list every quantity in the problem with its unit. Then combine them one operation at a time.",
           "Name the unknown quantities with letters, write equations for them, and solve the equations.",
           "Start from what the question asks for and work backwards until you reach the given facts. Then calculate.",
           "First restate the problem in your own words, and say which facts matter and which do not. Then calculate.",
           "Go through the story in the order in which things happen, and keep a running total after every event.",
           "Break the problem into smaller questions, and answer them one after the other.",
           "First estimate roughly how large the answer should be. Then calculate it exactly and compare the two.",
           "Solve the problem. Then check the answer by putting it back into the problem, and correct it if something does not fit.")


def pool():
    """The solved problems, without the calculator marks."""
    rows = [json.loads(l) for l in (ROOT / "data" / "gsm8k_train.jsonl").read_text().splitlines()]
    return [f"Problem: {r['question'].strip()}\nSolution: {re.sub(r'<<.*?>>', '', r['answer']).replace('####', 'The answer is').strip()}." for r in rows]


def priors(kind, pid, P):
    """The priors of the 8 observers of a problem, and the observer whose prior the `same` crowd shares."""
    g = np.random.default_rng([SEED, pid, kind == "methods"]); j = int(g.integers(K))
    if kind == "methods": return [METHODS[m] for m in g.permutation(K)], j
    def draw(): w = np.maximum(g.gamma(.5, size=len(P)), 1e-300); return g.choice(len(P), SHOTS, replace=False, p=w / w.sum())
    return ["Here are some solved problems.\n\n" + "\n\n".join(P[i] for i in draw()) + "\n\nNow solve a new one." for _ in range(K)], j


def ask(kind, prior, q): return f"{prior}\n\n{sc.USER.format(q)}" if kind == "examples" else sc.USER.format(q) + f"\n\nHow to go about it: {prior}"


def crowd(m, kind, arm, probs, P, part_file, log):
    """All answers of a crowd, with the tested loop of smooth_cutoff.py. Finished batches are kept in part_file. The observer whose prior the `same`
    crowd shares has the same prompt and random numbers in both crowds, so its answer is taken from the `different` crowd."""
    have = json.loads(part_file.read_text()) if part_file.exists() else {}; have.setdefault(arm, {}); own = have[arm]
    if arm == "same":
        for i, (pid, *_) in enumerate(probs): j = priors(kind, pid, P)[1]; own[f"{i} {j}"] = have["different"][f"{i} {j}"]
    chat = lambda u: m.tok.apply_chat_template([{"role": "system", "content": sc.SYSTEM}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True); torch = m.torch; jobs = []
    for i, (pid, q, _) in enumerate(probs): w, j = priors(kind, pid, P); jobs += [(i, r, chat(ask(kind, w[j if arm == "same" else r], q))) for r in range(K)]
    size = {(i, r): len(m.tok(s)["input_ids"]) for i, r, s in jobs}; jobs = sorted((x for x in jobs if f"{x[0]} {x[1]}" not in own), key=lambda x: (-size[x[:2]], x[:2])); most = m.batch
    while jobs:
        part = jobs[:max(1, min(most, m.batch, TOKENS // size[jobs[0][:2]]))]; e = m.tok([s for *_, s in part], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        U = torch.tensor(np.stack([np.random.default_rng([sc.SEED, probs[i][0], r]).random(sc.MAX_NEW) for i, r, _ in part]), device="cuda")
        try: out, s = m.generate(e["input_ids"], e["attention_mask"], "smooth", T, U, None)
        except torch.OutOfMemoryError: out = None
        if out is None: most = max(1, len(part) // 2); torch.cuda.empty_cache(); log(f"out of memory with {len(part)} answers, now {most}"); assert len(part) > 1; continue
        for (i, r, _), o, v in zip(part, m.tok.batch_decode(out, skip_special_tokens=True), s): own[f"{i} {r}"] = [o, v.tolist()]
        jobs = jobs[len(part):]; part_file.write_text(json.dumps(have)); log(f"{arm}: {len(part)} answers of up to {size[part[0][:2]]} + {int(s[:, 0].max())} tokens, {len(jobs)} to go")
    return [[own[f"{i} {r}"][0] for r in range(K)] for i in range(len(probs))], np.array([[own[f"{i} {r}"][1] for r in range(K)] for i in range(len(probs))])


def run(a):
    out = Path(a.out); d = json.loads(out.read_text()) if out.exists() else {"arms": {}}; t0 = time.time()
    def log(s): print(f"[{time.time() - t0:7.0f} s] {s}", flush=True)
    for f in (Path(__file__), ROOT / "DIVERSE_OBSERVERS_PLAN.md", ROOT / "experiments" / "smooth_cutoff.py", ROOT / "data" / "gsm8k_train.jsonl"): log(f"sha256 {hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else 'none'}  {f.name}")
    m = sc.Model(a.model, a.batch); P = pool(); log(f"{a.model} on {m.torch.cuda.get_device_name()}, {len(P)} solved problems"); probs = sc.problems("old" if a.pilot else "new")[:a.limit]; d.update(model=a.model, kind=a.kind, T=T, k=K, max_new=sc.MAX_NEW, pilot=a.pilot)
    for arm in ("different",) if a.pilot else ("different", "same"):          # the pilot cannot compare the crowds
        if arm in d["arms"]: continue
        text, st = crowd(m, a.kind, arm, probs, P, out.with_suffix(".parts.json"), log); r = sc.grade(probs, text); d["arms"][arm] = {"entropy": sc.rate(st), "tokens": float(st[..., 0].mean()), "cut_short": float(st[..., 3].mean()), "items": r}; out.write_text(json.dumps(d))
        with gzip.open(out.with_suffix(f".{arm}.texts.gz"), "wt") as f: json.dump(text, f)
        log(f"{a.kind}, {arm}: right {np.mean([x['hits'] for x in r]):.4f}  no answer {np.mean([y is None for x in r for y in x['answers']]):.4f}  tokens {st[..., 0].mean():.0f}  cut short {st[..., 3].mean():.4f}")
        if a.kind == "methods" and arm == "different": h = {q: [] for q in METHODS}; [h[w].append(v) for (pid, *_), x in zip(probs, r) for w, v in zip(priors("methods", pid, P)[0], x["hits"])]; [log(f"   {np.mean(v):.3f}  {q}") for q, v in h.items()]
    log("done")


def vote(x):
    """Chance that the crowd is right if a tie is broken at random."""
    c = Counter(y for y in x["answers"] if y is not None); top = [y for y, n in c.items() if n == max(c.values())] if c else []; return sum(abs(float(y) - float(x["gold"])) < 1e-4 for y in top) / len(top) if top else 0.


def alike(items):
    """Correlation between the errors of two observers of a crowd, over problems."""
    h = np.array([x["hits"] for x in items], float); p = h.mean(); s = h.sum(1); return float((((s * s - s) / (K * (K - 1))).mean() - p * p) / (p * (1 - p)))


def interval(x): m, s = x.mean(), x.std(ddof=1) / len(x) ** .5; return m, s, m - Z * s, m + Z * s


def report(files):
    plain = json.loads((ROOT / "experiments" / "smooth_cutoff_7B_T1.4.json").read_text())["arms"]["smooth"]["items"]; ent = json.loads((ROOT / "experiments" / "smooth_cutoff_7B_T1.0.json").read_text())["arms"]["smooth"]; e = np.array(ent["entropy_sum"]).sum(1) / np.array(ent["n_tokens"]).sum(1); unsure = np.argsort(np.argsort(e)) >= 2 * len(e) // 3
    def row(name, it, a=None): h = np.array([x["hits"] for x in it]); print(f"  {name:22s} vote {100 * np.mean([vote(x) for x in it]):6.2f}  one answer {100 * h.mean():6.2f}  any of 8 {100 * h.max(1).mean():6.2f}  different answers {np.mean([len({y for y in x['answers'] if y is not None}) for x in it]):.3f}  errors alike {alike(it):.3f}" + (f"  tokens {a['tokens']:.0f}  cut short {100 * a['cut_short']:.2f}%" if a else ""))
    row("no prior (saved run)", plain); V0 = 100 * np.array([vote(x) for x in plain])
    for f in files:
        d = json.loads(Path(f).read_text()); A = d["arms"]; assert not d["pilot"] and [x["id"] for x in A["same"]["items"]] == [x["id"] for x in A["different"]["items"]] == [x["id"] for x in plain]; print(f"\n{d['kind']}, {len(plain)} problems"); [row(k, A[k]["items"], A[k]) for k in ("same", "different")]
        v = {k: 100 * np.array([vote(x) for x in A[k]["items"]]) for k in A}; one = {k: 100 * np.array([np.mean(x["hits"]) for x in A[k]["items"]]) for k in A}
        r1, r2, c = interval(v["different"] - v["same"]), interval(v["different"] - V0), interval(one["different"] - one["same"]); u = interval((v["different"] - v["same"])[unsure]); s = "%+.2f +- %.2f  (97.5%% interval %+.2f to %+.2f)"
        print("  control, one answer, different minus same (should be near 0): " + s % c); print("  vote, different minus same:     " + s % r1); print("  vote, different minus no prior: " + s % r2); print("  vote, different minus same, unsure third of the problems (does not decide): " + s % u)
        print(f"  RULE 1, diversity helps: {'MET' if r1[2] > 0 else 'NOT met'}" + ("" if r1[2] > 0 else "; diversity hurts" if r1[3] < 0 else f"; a gain of {np.ceil(10 * r1[3]) / 10:.1f} points or more is ruled out") + f"\n  RULE 2, better than no prior: {'MET' if r2[2] > 0 else 'NOT met'}" + ("; no prior is better" if r2[3] < 0 else ""))


def show():
    P = pool(); q = sc.problems("old")[0][1]
    for k in ("methods", "examples"): w, j = priors(k, 5, P); print(f"--- {k}, observer 0 of problem 5 (the same crowd shares observer {j})\n{ask(k, w[0], q)}\n")
    J = [priors("methods", i, P) for i in range(4000)]; c = Counter(w[j] for w, j in J); d = Counter(w[0] for w, _ in J); print("a method in the same crowd, times out of 4000:", sorted(c.values()), " at place 0 of the different crowd:", sorted(d.values())); assert all(len(set(w)) == K for w, _ in J)
    assert priors("examples", 9, P) == priors("examples", 9, P); print("repeatable; sets of examples that differ among 8 observers:", len(set(priors("examples", 9, P)[0])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="do", required=True); r = s.add_parser("run"); r.add_argument("--model", required=True); r.add_argument("--kind", choices=("examples", "methods"), required=True); r.add_argument("--out", required=True); r.add_argument("--batch", type=int, default=768); r.add_argument("--limit", type=int); r.add_argument("--pilot", action="store_true", help="old problems, different crowd only")
    s.add_parser("report").add_argument("files", nargs="+"); s.add_parser("show"); a = p.parse_args(); report(a.files) if a.do == "report" else show() if a.do == "show" else run(a)
