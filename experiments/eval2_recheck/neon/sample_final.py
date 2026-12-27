"""90 boxes drawn at random from the final set, nearer than 400 m, judged by Neon exactly like the samples of the set before."""
import collections, json, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from run_eval2 import one
from sheets import sheet
out = json.load(open(HERE / "final_set2.json"))["out"]; pop = []
for n in FR:
    B = [b for b in out[n] if b["how"] != "person"]; pop += [{"frame": n, "b": b["b"], "d": round(float(z), 1), "how": b["how"], "voices": b["voices"]} for b, z in zip(B, distances([b["b"] for b in B], view_of("eval2", n))) if z < 400]
random.seed(21); L = random.sample(pop, 90)
for i, o in enumerate(L): o["n"] = i + 1
json.dump(L, open(HERE / "list_final.json", "w")); calls = []
for k in range(3):
    files = []
    for j in range(3): f = HERE / f"sheets/fi_{k}_{j}.jpg"; sheet([(o["n"], [(o["frame"], o["b"])]) for o in L[30 * k + 10 * j:30 * k + 10 * j + 10]], f, 5 * 340 + 4, 1, 330); files.append(f)
    calls.append((f"fi_{k}", files, [o["n"] for o in L[30 * k:30 * k + 30]], "gemini-4-neon", "medium"))
if __name__ == "__main__":
    print("population", len(pop))
    with ThreadPoolExecutor(3) as ex: Q = list(ex.map(one, calls))
    print([q.get("error", q["seconds"]) for q in Q]); A = {a["n"]: a["what"] for q in Q if "answer" in q for a in q["answer"]["answers"]}; print(collections.Counter(A.values())); print("not one:", [(o["n"], A.get(o["n"]), o["how"], len(o["voices"]), o["frame"][3:5], round(o["d"])) for o in L if A.get(o["n"]) != "one"])
