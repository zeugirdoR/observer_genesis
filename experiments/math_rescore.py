"""Second reading of every MATH answer by math-verify (gold = the published solution), written into copies of the result files; nothing else changes.
  python experiments/math_rescore.py DIR OUT data/math_test.json     DIR holds the result files with their .texts.gz (needs math-verify)"""
import gzip, json, sys
from multiprocessing import Pool
from pathlib import Path
from math_verify import parse, verify
SRC, DST, TEST = map(Path, sys.argv[1:4]); R = json.loads(TEST.read_text()); GOLD = {}
def judge(job):
    i, text = job
    try:
        if i not in GOLD: GOLD[i] = parse(R[i]["solution"])
        return int(bool(verify(GOLD[i], parse(text))))
    except Exception: return 0
if __name__ == "__main__":
    same = tot = 0
    with Pool(16) as P:
        for f in sorted(SRC.glob("math_main_7B_T1.*_p?.json")):
            d = json.loads(f.read_text()); t = json.load(gzip.open(str(f)[:-5] + ".texts.gz", "rt"))
            for name, v in d["arms"].items():
                jobs = [(i, t[name][f"{i} {r}"]) for i in v["ids"] for r in range(d["k"])]; h = P.map(judge, jobs, chunksize=64); k = d["k"]
                new = [h[j * k:(j + 1) * k] for j in range(len(v["ids"]))]; same += sum(a == b for x, y in zip(new, v["hits"]) for a, b in zip(x, y)); tot += len(h); v["hits"] = new
            (DST / f.name).write_text(json.dumps(d)); print(f.name, f"agreement so far {100 * same / tot:.2f}% of {tot}", flush=True)
