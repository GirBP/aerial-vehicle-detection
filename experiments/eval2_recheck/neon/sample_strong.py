"""A random sample of the better supported boxes nearer than 400 m: 60 seen by two families of the ensemble and 30 seen by three or four."""
import json, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from run_eval2 import one
from sheets import sheet
R = load_json(ROOT / "data/review/recheck/eval2.json"); st = review(); two, more = [], []
for n, bs in R["frames"].items():
    now = {tuple(round(v, 1) for v in b["b"]) for b in st[n]["boxes"]}
    for b, z in zip(bs, distances([x["b"] for x in bs], view_of("eval2", n))):
        if z < 400 and len(b["voices"]) >= 2 and tuple(round(v, 1) for v in b["b"]) in now: (two if len(b["voices"]) == 2 else more).append({"frame": n, "b": b["b"], "d": round(float(z), 1), "how": b["how"], "voices": b["voices"]})
random.seed(5); L = [{**o, "kind": "two"} for o in random.sample(two, 60)] + [{**o, "kind": "more"} for o in random.sample(more, 30)]; random.shuffle(L)
for i, o in enumerate(L): o["n"] = i + 1
json.dump(L, open(HERE / "list_strong.json", "w")); calls = []
for k in range(3):
    files = []
    for j in range(3):
        f = HERE / f"sheets/st_{k}_{j}.jpg"; sheet([(o["n"], [(o["frame"], o["b"])]) for o in L[30 * k + 10 * j:30 * k + 10 * j + 10]], f, 5 * 340 + 4, 1, 330); files.append(f)
    calls.append((f"st_{k}", files, [o["n"] for o in L[30 * k:30 * k + 30]], "gemini-4-neon", "medium"))
if __name__ == "__main__":
    print("two families:", len(two), "three or four:", len(more)); t = time.time()
    with ThreadPoolExecutor(3) as ex: Q = list(ex.map(one, calls))
    print("seconds", round(time.time() - t), [q.get("error", q["seconds"]) for q in Q])
    import collections; A = {a["n"]: a["what"] for q in Q if "answer" in q for a in q["answer"]["answers"]}
    for kind in ("two", "more"): print(kind, collections.Counter(A.get(o["n"]) for o in L if o["kind"] == kind))
    print("not one:", [(o["n"], A[o["n"]], o["frame"][:5], round(o["d"])) for o in L if A.get(o["n"]) != "one"])
