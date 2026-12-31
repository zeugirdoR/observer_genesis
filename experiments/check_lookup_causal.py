"""Check: what an observer proposes at place t must not depend on the word at t, or on anything after it.
Every observer of the largest family (both, 16 kinds) is run on 40 test stories; then, at one random place in every story (10 rounds), the word there and every later word of its
story are replaced by new words, kinds are given again, and every proposal at that place must stay the same."""
import sys; from pathlib import Path; import numpy as np
R = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R), str(R / "experiments")]
import run_phase10_exact_volume_synthesis as r; from observer_genesis import lookup_observers as L

def rebuild(T):
    prev, last = np.full(T.n, -1), {}
    for t in range(T.n):
        if T.first[t]: last = {}
        prev[t] = last.get(T.w[t], -1); last[T.w[t]] = t
    T.prev = prev; T.prev2 = np.where(prev >= 0, prev[prev], -1)

tr = r.make_long_chapter_memory_corpus(n_train_chapters=24, n_test_known=4, n_test_oov=4, seed=7).train_bytes; te = r.make_long_chapter_memory_corpus(n_train_chapters=8, n_test_known=20, n_test_oov=20, seed=8).test_stories
v = L.chunk_values(r.bytes_to_bits_8(tr), 8, 0); ids = {}; T0 = L.Text(v, np.ones(len(v)), [32, 63], ids); kd = L.Kinds(T0, 16)
items = [L.chunk_values(r.bytes_to_bits_8(s.encode()), 8, 0) for s in te]; x = np.concatenate(items); it = np.repeat(np.arange(len(items)), [len(i) for i in items])
T = L.Text(x, np.ones(len(x)), [32, 63], ids, it, T0.marks); T.set_kinds(*kd.label(T)); F = L.family("both", 16); base = L.proposals(T, F)
g = np.random.default_rng(0); bad = 0; checked = 0
for rnd in range(10):                                   # one place in every story at once: an observer sees only its own story
    w0 = T.w.copy(); P = []
    for i in range(len(items)):
        m = np.flatnonzero(T.item == i); t = int(g.choice(m)); P.append(t); T.w[t:m[-1] + 1] = 10 ** 6 + g.integers(0, 50, m[-1] + 1 - t)
    rebuild(T); T.set_kinds(*kd.label(T)); new = L.proposals(T, F); bad += int((new[:, P] != base[:, P]).sum()); checked += new[:, P].size; T.w = w0; rebuild(T); T.set_kinds(*kd.label(T))
print(f"{len(F)} observers x {10 * len(items)} places = {checked} proposals checked; changed by the word predicted or later words: {bad}")
assert bad == 0
