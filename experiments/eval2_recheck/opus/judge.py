"""Neon as the second voice: every real box an Opus reader has doubted, and every place where they miss a box. Cheap questions (low effort)."""
import collections, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "neon")]
from common2 import *
from run_eval2 import one
from sheets import sheet
D = json.load(open(HERE / "said.json")); L = [{**x, "kind": "doubt"} for x in D["real"]] + [{**x, "kind": "gap"} for x in D["gaps"]]
for i, o in enumerate(L): o["i"] = i + 1
json.dump(L, open(HERE / "list.json", "w")); (HERE / "sheets").mkdir(exist_ok=True); calls = []; PER = int(sys.argv[1]) if len(sys.argv) > 1 else 30
for k in range(0, len(L), PER):
    files = []
    for j in range(k, min(k + PER, len(L)), 10): f = HERE / f"sheets/j_{j:03d}.jpg"; sheet([(o["i"], [(o["frame"], o["b"])]) for o in L[j:j + 10]], f, 5 * 340 + 4, 1, 330); files.append(f)
    calls.append((f"judge_{k:03d}", files, [o["i"] for o in L[k:k + PER]], "gemini-4-neon", "low"))
if __name__ == "__main__":
    from trial import quota
    print("to judge", len(L), "questions", len(calls), "quota", quota())
    with ThreadPoolExecutor(6) as ex: Q = list(ex.map(one, calls))
    A = {a["n"]: a["what"] for q in Q if "answer" in q for a in q["answer"]["answers"]}; print([q.get("error", q["seconds"]) for q in Q], "quota", quota())
    for kind in ("doubt", "gap"): print(kind, collections.Counter(A.get(o["i"], "no answer") for o in L if o["kind"] == kind))
    json.dump(A, open(HERE / "neon_judge.json", "w"))
