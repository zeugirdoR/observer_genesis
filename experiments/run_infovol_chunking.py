"""Information volume decides the chunks: all tests, from raw bits. See INFOVOL_CHUNKING.md.

    python3 experiments/run_infovol_chunking.py --part paper|encodings|societies|text|regimes|sparse|all

Seeds here (>= 2000) were not used while the agents were being designed.
"""
import argparse, gzip, io, json, sys, time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np

from observer_genesis import meta_simmy as M
from observer_genesis.ascii_corpora import make_micro_english_corpus
from observer_genesis.bitstreams import make_ca_1d, make_spatial_lattice_2d, make_spatial_lattice_3d
from observer_genesis.chunk_ladder import discover_ladder, look_back_keys, pooled_code
from observer_genesis.clocked_society import ClockedAgent, Fitted, SocietyConfig, evolve
from observer_genesis.infovol import choose_chunking, choose_clock, chunk_values, score_chunking, segment_stream, society_code
from observer_genesis import prose_corpora as P

SEED = 2000
bytes_to_bits = lambda x: np.unpackbits(np.frombuffer(x, dtype=np.uint8))


def pack(v, n):
    return ((np.asarray(v)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.uint8).ravel()


# ---- 1. The 2005 experiment: which chunk size generated the bits? -------------------------------
def _paper(a):
    n, N, law = a
    r = np.random.default_rng([SEED, n, N])
    hit = dict.fromkeys(("aic", "bic", "cic", "exact"), 0)
    wide = dict(hit)
    for _ in range(100):
        if law == "uniform conditionals":
            p = np.ones(1)
            for _i in range(n):
                q = r.random(len(p))
                p = np.stack([p * (1 - q), p * q], 1).ravel()
        else:
            p = r.dirichlet(np.full(2 ** n, 0.5))
        b = pack(r.choice(2 ** n, size=N, p=p), n)
        T = {j: score_chunking(b, j) for j in range(1, 13)}
        for m in hit:
            hit[m] += min(range(2, 10), key=lambda j: getattr(T[j], m)) == n
            wide[m] += min(range(1, 13), key=lambda j: getattr(T[j], m)) == n
    return dict(n=n, N=N, law=law, correct_of_100_sizes_2_to_9=hit, correct_of_100_sizes_1_to_12=wide)


def paper(pool):
    R = pool.map(_paper, [(n, N, l) for l in ("uniform conditionals", "uniform in volume") for n in range(2, 10) for N in (50, 100, 200, 800)], chunksize=1)
    for r in R:
        if r["n"] in (3, 6, 9) and r["N"] in (100, 800):
            print(f"  n={r['n']} N={r['N']:4d} {r['law']:22s} sizes 2-9 {r['correct_of_100_sizes_2_to_9']}  sizes 1-12 {r['correct_of_100_sizes_1_to_12']}")
    return R


# ---- 2. Finding the chunk size and starting point of many encodings ------------------------------
KINDS = ["8-bit text", "7-bit text", "5-bit letters", "8-bit text, bits shuffled", "11-bit symbols", "2-bit symbols", "fair coin"]


def _encoding(a):
    kind, B, s = a
    r = np.random.default_rng([SEED, s, B])
    A = P.load_aesops_fables_corpus().train_bytes
    o = int(r.integers(0, len(A) - B))
    t = np.frombuffer(A[o : o + B], dtype=np.uint8)
    if kind == "8-bit text": x, n = pack(t, 8), 8
    elif kind == "7-bit text": x, n = pack(t, 7), 7
    elif kind == "5-bit letters": x, n = pack([c & 31 for c in t if chr(c).isalpha()], 5), 5
    elif kind == "8-bit text, bits shuffled": x, n = pack(t, 8).reshape(-1, 8)[:, r.permutation(8)].ravel(), 8
    elif kind == "11-bit symbols": x, n = pack(r.choice(2048, size=B * 8 // 11, p=r.dirichlet(np.full(2048, 0.05))), 11), 11
    elif kind == "2-bit symbols": x, n = pack(r.choice(4, size=B * 4, p=(0.4, 0.1, 0.2, 0.3)), 2), 2
    else: x, n = r.integers(0, 2, size=B * 8).astype(np.uint8), 1
    cut = int(r.integers(n))
    x, ph = x[cut:], (-cut) % n
    c = choose_chunking(x, range(1, 17))[0]
    k = choose_clock(x)
    return dict(kind=kind, bytes=B, seed=s, volume_size_ok=c.n == n, volume_start_ok=(c.n, c.phase) == (n, ph),
                society_size_ok=k[0] == n, society_start_ok=k[:2] == (n, ph), volume_pick=c.n, society_pick=k[0])


def encodings(pool):
    R = pool.map(_encoding, [(k, B, s) for k in KINDS for B in (200, 1000, 5000, 20000) for s in range(20)], chunksize=2)
    for k in KINDS:
        for B in (200, 1000, 5000, 20000):
            q = [r for r in R if r["kind"] == k and r["bytes"] == B]
            print(f"  {k:26s} {B:6d} bytes: volume alone size {sum(r['volume_size_ok'] for r in q):2d}/20 start {sum(r['volume_start_ok'] for r in q):2d}/20"
                  f" | with look-backs size {sum(r['society_size_ok'] for r in q):2d}/20 start {sum(r['society_start_ok'] for r in q):2d}/20 picks {sorted({r['society_pick'] for r in q})}")
    return R


# ---- 3. Evolving societies, with and without a clock ---------------------------------------------
WORLDS = ["independent chunks of 4", "2-bit cells: sum of 1,7", "3-bit cells: xor of 2,5", "2-bit cells: arbitrary rule 1,7",
          "3-bit cells: noisy copy of 3", "no chunks: clues 10,12", "no chunks: clues 1,7", "no chunks: clues 1,4,16", "fair coin"]
ARMS = {"clock": {}, "no clock, same effort": dict(clock=False), "clock, no clue": dict(clue=False), "clock, BIC judge": dict(judge="bic"), "phase 1 society": None}


def world(w, s):
    r = np.random.default_rng([SEED, s])

    def cells(n, lags, f, p=0.9):
        K, L = 2 ** n, 9200 // n + 40
        v = list(r.integers(0, K, 40))
        for t in range(40, L):
            v.append(int(f([v[t - l] for l in lags])) if r.random() < p else int(r.integers(K)))
        cut = int(r.integers(n))
        return pack(v, n)[40 * n + cut :][:9000], ClockedAgent(n, (-cut) % n, tuple(lags))

    if w == "independent chunks of 4":
        c = int(r.integers(4))
        return pack(r.choice(16, size=2400, p=r.dirichlet(np.full(16, 0.5))), 4)[c:][:9000], ClockedAgent(4, (-c) % 4)
    if w == "2-bit cells: sum of 1,7": return cells(2, (1, 7), lambda a: sum(a) % 4)
    if w == "3-bit cells: xor of 2,5": return cells(3, (2, 5), lambda a: a[0] ^ a[1])
    if w == "2-bit cells: arbitrary rule 1,7":
        a, b, c = (r.permutation(4) for _ in range(3))      # scrambled Latin square: neither clue helps alone
        return cells(2, (1, 7), lambda q: c[(a[q[0]] + b[q[1]]) % 4])
    if w == "3-bit cells: noisy copy of 3": return cells(3, (3,), lambda a: a[0], p=0.6)
    if w == "no chunks: clues 10,12": return make_ca_1d(90, n=9000, seed=SEED + s).bits, ClockedAgent(1, 0, (10, 12))
    if w == "no chunks: clues 1,7": return make_spatial_lattice_2d(n=9000, seed=SEED + s).bits, ClockedAgent(1, 0, (1, 7))
    if w == "no chunks: clues 1,4,16": return make_spatial_lattice_3d(n=9000, mode="xor3", seed=SEED + s).bits, ClockedAgent(1, 0, (1, 4, 16))
    return r.integers(0, 2, 9000).astype(np.uint8), ClockedAgent()


def _society(a):
    w, arm, s = a
    b, truth = world(w, s)
    tr, te = b[:6000], b[6000:]
    ref = Fitted(truth, tr).heldout_bits_per_bit(tr, te)
    t = time.time()
    if arm == "phase 1 society":
        c = M.EvolutionConfig.preset("full_mutual_meta_simmy", n_islands=4, n_replicas=4, n_epochs=12, sweeps_per_epoch=18, max_lag=48, eval_start=48, seed=s)
        r = M.run_observer_genesis(tr, te, c)
        h, d = r.oos_bits_per_bit, r.best_observer.dag.describe()
    else:
        r = evolve(tr, te, SocietyConfig(seed=s, **ARMS[arm]))
        h, d = r.heldout, r.best.describe()
    return dict(world=w, arm=arm, seed=s, heldout=h, true_theory=ref, solved=bool(h < ref + 0.02), theory=d, secs=time.time() - t)


def societies(pool, n=20):
    R = pool.map(_society, [(w, a, s) for w in WORLDS for a in ARMS for s in range(n)], chunksize=1)
    for w in WORLDS:
        print(f"  {w} (true theory {np.mean([r['true_theory'] for r in R if r['world'] == w]):.3f})")
        for a in ARMS:
            q = [r for r in R if r["world"] == w and r["arm"] == a]
            print(f"      {a:24s} solved {sum(r['solved'] for r in q):2d}/{n}  held-out {np.mean([r['heldout'] for r in q]):.3f}  {np.mean([r['secs'] for r in q]):.1f}s  {q[0]['theory'][:90]}")
    return R


# ---- 4. Text from raw bits: nothing is told about bytes, letters or words ------------------------
CORPORA = {"MicroWorld": make_micro_english_corpus, "Aesop": P.load_aesops_fables_corpus, "Noisy": P.make_noisy_narrative_corpus,
           "Grimm": P.load_grimms_fairy_tales_corpus, "Sherlock": P.load_sherlock_holmes_corpus}


def _text(a):
    name, arm, code = a
    s = CORPORA[name]()
    A, B = s.train_bytes, s.test_bytes
    w = 7 if code == "7-bit, first 3 bits missing" else 8
    cut = 3 if w == 7 else 0
    x = pack(np.frombuffer(A + B, dtype=np.uint8), w)[cut:]
    split = len(A) * w - cut
    t = time.time()
    n, ph, table = choose_clock(x[:split]) if arm != "no clock" else (1, 0, [])
    levels = []
    if arm == "clock + words":
        whole = x[: ph + (len(x) - ph) // n * n]
        v = chunk_values(whole, n, ph)
        L = (split - ph) // n
        lad = discover_ladder(v[:L])
        levels = [[chr(m & 127) if n in (7, 8) else m for m in l.marks] for l in lad]
        keys = look_back_keys(v, [l.marks for l in lad], 8)
        live, used, _ = pooled_code(v, n, keys, lr=0.005)
        froz = pooled_code(v, n, keys, learn_chunks=L, lr=0.005)[0]
        at = split - ph
    else:
        D = max(1, round(48 / n))
        live, used = society_code(x, n, ph, D)
        froz = society_code(x, n, ph, D, learn_until=split)[0]
        at = split
    return dict(corpus=name, code=code, arm=arm, clock=[n, ph], marks=levels, frozen=froz[at:].sum() / len(B),
                learning=live[at:].sum() / len(B), contexts=used, secs=time.time() - t)


def text(pool):
    J = [(c, a, "8-bit") for c in ("Grimm", "Sherlock", "Aesop", "Noisy", "MicroWorld") for a in ("no clock", "clock", "clock + words")]
    J += [("Aesop", "clock + words", "7-bit, first 3 bits missing")]
    R = pool.map(_text, J, chunksize=1)
    for r in R:
        print(f"  {r['corpus']:10s} {r['code']:28s} {r['arm']:14s} clock {r['clock']} bits/letter: frozen {r['frozen']:.4f} learning {r['learning']:.4f}  {r['secs']:.0f}s {r['marks']}")
    return R


# ---- 5. Cutting a mixed stream into regimes (cf. Figure 2 of the paper) --------------------------
def _regimes(s):
    from PIL import Image

    r = np.random.default_rng([SEED, s])
    t = np.arange(5000)
    snd = (6000 * np.sin(t / 17 + r.random()) + 2500 * np.sin(t / 5.3) + r.normal(0, 300, 5000)).astype(">i2").tobytes()
    y, x = np.mgrid[0:300, 0:400]
    f = io.BytesIO()
    Image.fromarray((127 + 80 * np.sin(x / 37 + r.random()) * np.cos(y / 29) + r.normal(0, 14, (300, 400))).clip(0, 255).astype(np.uint8)).save(f, "JPEG", quality=85)
    A = P.load_aesops_fables_corpus().train_bytes
    o = int(r.integers(0, len(A) - 20000))
    parts = [snd, f.getvalue()[1000:21000], A[o : o + 5000], gzip.compress(A[o : o + 16000], 9)[20:5020]]
    true = [int(c) for c in np.cumsum([len(p) for p in parts])[:-1]]
    g = segment_stream(bytes_to_bits(b"".join(parts)), sizes=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16))
    found = [q.start // 8 for q in g[1:]]
    return dict(true=true, found=found, sizes=[q.n for q in g], worst_miss=max(min(abs(c - q) for q in found) for c in true), extra=len(found) - len(true))


def regimes(pool):
    R = pool.map(_regimes, range(20))
    print(f"  20 streams: every true boundary found within {max(r['worst_miss'] for r in R)} bytes (block = 256); extra cuts per stream {[r['extra'] for r in R]}")
    print("  example", R[0])
    return R


# ---- 6. Dense and sparse agents compete on sound, pictures and text -------------------------------
def _streams():
    from glob import glob
    S = [("sound", f) for f in sorted(glob("/usr/share/sounds/alsa/*.wav")) + sorted(glob("/usr/lib/libreoffice/share/gallery/sounds/*.wav")) + ["/usr/share/sounds/sound-icons/xylofon.wav"] if Path(f).exists() and Path(f).stat().st_size > 60000]
    S += [("picture", f) for f in sorted(glob("/usr/share/backgrounds/**/*System76*.*g", recursive=True)) if not f.endswith("svg") and Path(f).stat().st_size > 50000][:12]
    return S + [("text", c) for c in ("Aesop", "Grimm", "Sherlock", "Noisy", "MicroWorld")] + [("coin", "coin")]


def _sparse(a):
    import lzma, wave
    from observer_genesis.sparse_bitnet import choose_agent
    kind, f = a
    true_n = {"sound": 16, "picture": 24, "text": 8, "coin": 1}[kind]
    if kind == "sound":
        w = wave.open(f)
        if w.getsampwidth() != 2: return None
        unit, raw = 2 * w.getnchannels(), w.readframes(w.getnframes())[:200000]
        true_n = 8 * unit
    elif kind == "picture":
        from PIL import Image
        im = Image.open(f).convert("RGB"); q = max(1, im.width // 640); im = im.resize((im.width // q, im.height // q))
        x, y, unit = (im.width - 180) // 2, (im.height - 120) // 2, 540
        raw = np.asarray(im.crop((x, y, x + 180, y + 120))).tobytes()
    elif kind == "text":
        c = CORPORA[f](); raw, unit = c.train_bytes[:60000] + c.test_bytes[:20000], 1
    else:
        raw, unit = np.random.default_rng(SEED).bytes(60000), 1
    raw = raw[: len(raw) // unit * unit]; S = int(len(raw) * 0.75) // unit * unit
    b = bytes_to_bits(raw); t = time.time(); k = choose_agent(b[: 8 * S]); T = len(b) - 8 * S
    far = sorted({l // k.n for q in k.net.lags for l in q if l > 3 * k.n}) if k.net else []
    return dict(kind=kind, file=Path(f).name, true_chunk=true_n, chunk=k.n, family=k.family, training_bills={q: v / min(8 * S, 400000) for q, v in k.table.items()},
                learning=float(k.code(b)[8 * S :].sum()) / T, frozen=float(k.code(b, 8 * S)[8 * S :].sum()) / T, far_look_backs=far,
                xz=8 * (len(lzma.compress(raw, preset=9)) - len(lzma.compress(raw[:S], preset=9))) / T, secs=time.time() - t)


def sparse(pool):
    R = [r for r in pool.map(_sparse, _streams(), chunksize=1) if r]
    for r in R:
        print(f"  {r['kind']:7s} {r['file'][:34]:34s} true chunk {r['true_chunk']:2d} found {r['chunk']:2d} {r['family']:26s} learning {r['learning']:.4f} frozen {r['frozen']:.4f} xz {r['xz']:.4f} bills { {q[:12] + q[-4:]: round(v, 4) for q, v in r['training_bills'].items()} } {r['far_look_backs'][:8]} {r['secs']:.0f}s")
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    parts = dict(paper=paper, encodings=encodings, societies=societies, text=text, regimes=regimes, sparse=sparse)
    for name in parts if a.part == "all" else [a.part]:
        t = time.time()
        print(f"== {name}")
        with Pool(a.procs) as pool:
            res = parts[name](pool)
        (ROOT / "experiments" / f"infovol_{name}_results.json").write_text(json.dumps(res, indent=1))
        print(f"  [{time.time() - t:.0f}s]")
