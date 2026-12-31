"""Who holds what, without a hand-made memory: observers that pick their own questions.

python experiments/run_lookup_observers.py --seed 101 --stories fair --arm kind [--test 9203] [--enc 7bit]
  stories   original: the FactBind stories of Phase 10 (the far question is always about the first person and the late one about the second, so the order
                      of the story gives the answer away)
            fair:     in every later paragraph a coin decides which of the two people it is about
            varied:   fair, and 0 to 3 words put after every name, so that no distance is fixed (training and test)
            variedtest: varied in the test stories only
            shuffled: training words in random order (control)
  arm       position: questions and readings by counting words; kind: by kinds of words found from the training text, nothing counted;
            kind1: kind, and also the last word that comes right after a word of kind k (one step of position, measured from content);
            both: position and kind1, chosen by bits; handmade: the relational memory of Phase 10 (M_rel)
  test      seed of the test stories: 9203 was looked at while the code was written; 5821 is kept for the final run.
python experiments/run_lookup_observers.py --stories aesop --arm kind: blocks 1-2 of Aesop teach, blocks 3-6 are scored with everything frozen.
python experiments/run_lookup_observers.py --stories random: coin flips instead of text (control)."""
import argparse, multiprocessing as mp, re, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R), str(R / "experiments")]
import run_phase10_exact_volume_synthesis as r
from observer_genesis import prose_corpora as pc
from observer_genesis.lookup_observers import LookupObservers, chunk_values, proposals, trace

NAMES = re.compile(r"\b(" + "|".join(h[0] for h in list(pc._CH_HEROES_TRAIN) + list(pc._CH_HEROES_OOV)) + r")\b")     # used only to make the varied stories
P1 = re.compile(r"^Before dawn, (\w+) carried the (\w+ \w+) up to the ([a-z ]+?) and locked .*? At the same hour, (\w+) brought the (\w+ \w+) across town to the ([a-z ]+?) for safekeeping\.$")
def vary(b, seed): g = np.random.default_rng(seed); return NAMES.sub(lambda m: m[1] + str(g.choice(["", " slowly", " at last", " with great care"])), b.decode()).encode()
def swap(x, pairs):
    for i, (a, b) in enumerate(pairs): x = x.replace(a, f"\0{i}\1").replace(b, a).replace(f"\0{i}\1", b)
    return x

def stories(chapters, seed, fair):
    """The chapters (made fair if asked) and their questions: (text before, right ending, wrong ending, asked about the first person?)."""
    g = np.random.default_rng(seed); out, Q = [], {"far": [], "late": []}
    for ch in chapters:
        x = ch.split("\n"); h1, a1, p1, h2, a2, p2 = P1.match(x[0]).groups(); coin = (g.random(8) < .5) & fair
        for i in (1, 3, 5, 7): x[i] = swap(x[i], [(h1, h2), (a1, a2), (p1, p2)]) if coin[i] else x[i]
        for k, i in (("far", 5), ("late", 7)): Q[k].append((("\n".join(x[:i]) + "\n").encode(), x[i].encode(), swap(x[i], [(a1, a2), (p1, p2)]).encode(), (i == 5) != bool(coin[i])))
        out.append("\n".join(x))
    return out, Q

def report(tag, name, d, Q):
    d = np.array(d); n = len(d); ok = d > 0; known = np.arange(n) < n // 2; first = np.array([q[3] for q in Q]); f = lambda m: f"{100 * ok[m].mean():5.1f}%" if m.any() else "  -  "
    print(f"   {name:4s} {tag:17s} {ok.sum():3d} of {n} = {100 * ok.mean():5.1f}%   known names {f(known)} (about the first person {f(known & first)}, the second {f(known & ~first)}), new names {f(~known)}   margin {d.mean():+5.1f} bits", flush=True)

def place(p, g, b):
    k = next(j for j, (x, y) in enumerate(zip(g.split(), b.split())) if x != y); return len(p) + (len(b" ".join(g.split()[:k])) + 1 if k else 0)

def fact(a):
    t0 = time.time(); fair = a.stories != "original"; tr = r.make_long_chapter_memory_corpus(n_train_chapters=96, n_test_known=4, n_test_oov=4, seed=a.seed).train_stories; tr = stories(tr, a.seed, fair and a.stories != "variedtest")[0]
    te, Q = stories(r.make_long_chapter_memory_corpus(n_train_chapters=8, n_test_known=64, n_test_oov=64, seed=a.test).test_stories, a.test + 1, fair); tb = ("\n\n".join(tr) + "\n\n").encode(); xb = ("\n\n".join(te) + "\n\n").encode()[:40000]
    if a.stories == "shuffled": w = tb.split(b" "); np.random.default_rng(1).shuffle(w); tb = b" ".join(w)
    if a.stories in ("varied", "variedtest"):
        tb = vary(tb, 5) if a.stories == "varied" else tb; xb = vary(xb, 6); Q = {k: [(vary(p, i), vary(g, 10 ** 6 + i), vary(b, 10 ** 6 + i), f) for i, (p, g, b, f) in enumerate(v)] for k, v in Q.items()}
    if a.enc == "7bit": bits = r.bytes_to_shifted_7bit(tb, shift_bits=3, seed=999)[0]; enc = lambda b: chunk_values(r.bytes_to_shifted_7bit(b, 0)[0], 7, 0); ench = lambda b: r.bytes_to_shifted_7bit(b, 0)[0]
    else: bits = r.bytes_to_bits_8(tb); enc = lambda b: chunk_values(r.bytes_to_bits_8(b), 8, 0); ench = r.bytes_to_bits_8
    print(f"seed {a.seed}, {a.stories} stories, test stories {a.test}, arm {a.arm}, {a.enc}", flush=True)
    if a.arm == "handmade":
        O, _ = r.evolve_exact_volume_relational_observer(bits); global one
        def one(q): return O.score_continuation_raw_bits(ench(q[0]), ench(q[2])) - O.score_continuation_raw_bits(ench(q[0]), ench(q[1]))
        with mp.get_context("fork").Pool(8) as P: [report("hand-made memory", k, P.map(one, Q[k], chunksize=2), Q[k]) for k in Q]
        print(f"   ({time.time() - t0:.0f} s)"); return
    O = LookupObservers(bits, log=lambda s: print("   " + s, flush=True), arm=a.arm)
    print(f"   letters of {O.n} bits from bit {O.phase}, words cut at {''.join(map(chr, O.marks))!r}, " + (f"kinds tried {{{', '.join(f'{K}: {g:.0f} bits' for K, (g, _) in O.kinds_tried.items())}}}, chose {O.kinds.K}, " if O.kinds else "") + f"{len(O.chosen)} observers joined of {O.family_size}, price {O.price:.1f} bits, {time.time() - t0:.0f} s", flush=True)
    if O.kinds:
        for k in range(O.kinds.K): print(f"   kind {k:2d}: {O.kind_name(k)}")
        # diagnostic only, never seen by the method: the kinds of the words that carry the facts
        idx = {O.word(i): i for i in range(O.kinds.V)}; G = {"names": [h[0] for h in pc._CH_HEROES_TRAIN], "places": list(pc._CH_PLACES_TRAIN), "first words of treasures": [x.split()[0] for x in pc._CH_ARTIFACTS_TRAIN], "second words of treasures": [x.split()[1] for x in pc._CH_ARTIFACTS_TRAIN]}
        print("   (diagnostic) " + "; ".join(f"{g} in kinds " + str(sorted({int(O.kinds.kind[idx[w]]) for w in ws if w in idx})) for g, ws in G.items()))
    if not O.chosen: return
    for k in Q:
        items = [enc(p + x + b"\n") for p, g, b, _ in Q[k] for x in (g, b)]; T, slow, fast = O.score(items); d = lambda c: (lambda y: y[:, 1] - y[:, 0])(np.bincount(T.item, c, 2 * len(Q[k])).reshape(-1, 2)); report("slow model alone", k, d(slow), Q[k]); report("with lookups", k, d(fast), Q[k])
        # who answers? at the place where the right and wrong endings first differ
        at = np.r_[0, np.cumsum([len(x) for x in items])][0::2][:len(Q[k])] + np.array([place(p, g, b) for p, g, b, _ in Q[k]]); q = np.searchsorted(T.start, at); V = proposals(T, O.chosen); h = sorted(((int((V[j, q] == T.w[q]).sum()), j) for j in range(len(O.chosen))), reverse=True)[:2]
        print(f"        the place costs {slow[q].mean():.2f} bits alone and {fast[q].mean():.2f} with lookups; right most often: " + "; ".join(f"{O.describe(O.chosen[j])} ({n} of {len(q)})" for n, j in h))
        jq, jm, jx = trace(T, O.chosen[h[0][1]]); W = lambda i: O.word(T.w[i]) if i >= 0 else "-"; ctx = lambda i: " ".join(W(x) for x in range(max(T.lo[i], i - 3), min(i + 4, T.n))) if i >= 0 else "-"
        for e in (q[0], q[len(q) // 2 + 1]): print(f"        e.g. before '{W(e)}': asks about '{W(jq[e])}', finds it in '... {ctx(jm[e])} ...', reads '{W(jx[e])}'")
    T, slow, fast = O.score([enc(xb)]); L = (T.end - T.start + 1).sum(); print(f"   unseen stories: slow model {slow.sum() / L:.4f}, with lookups {fast.sum() / L:.4f} bits per letter   ({time.time() - t0:.0f} s)")

def aesop(a):
    t0 = time.time(); s = r.load_aesops_fables_corpus(seed=42).train_stories; B = [("\n\n".join(s[(k * len(s)) // 6:((k + 1) * len(s)) // 6]) + "\n\n").encode("ascii") for k in range(6)]; full = b"".join(B); cut = len(B[0]) + len(B[1])
    O = LookupObservers(r.bytes_to_bits_8(full[:cut]), log=lambda s: print("   " + s, flush=True), arm=a.arm); T, slow, fast = O.score([chunk_values(r.bytes_to_bits_8(full), 8, 0)]); m = T.start >= cut; L = len(full) - cut
    print(f"Aesop, arm {a.arm}: words cut at {''.join(map(chr, O.marks))!r}, " + (f"{O.kinds.K} kinds, " if O.kinds else "") + f"{len(O.chosen)} lookups; blocks 3-6, everything frozen: slow model {slow[m].sum() / L:.4f}, with lookups {fast[m].sum() / L:.4f} bits per letter, saved {slow[m].sum() - fast[m].sum():.0f} bits   ({time.time() - t0:.0f} s)")
    if O.kinds:
        for k in range(O.kinds.K): print(f"   kind {k:2d}: {O.kind_name(k)}")

def coin(a): O = LookupObservers(np.random.default_rng(1).integers(0, 2, 400_000).astype(np.uint8), arm=a.arm); print(f"coin flips, arm {a.arm}: structure found: {O.structured}, letters of {O.n} bits, {len(O.chosen)} lookups")

if __name__ == "__main__":
    A = argparse.ArgumentParser(); A.add_argument("--seed", type=int, default=101); A.add_argument("--stories", default="fair"); A.add_argument("--arm", default="position"); A.add_argument("--test", type=int, default=9203); A.add_argument("--enc", default="8bit"); a = A.parse_args()
    {"aesop": aesop, "random": coin}.get(a.stories, fact)(a)
