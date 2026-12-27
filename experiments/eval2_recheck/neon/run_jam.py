"""Boxes placed by Neon in every window with three or more doubtful boxes. Many questions at a time; no new ones once the five-hour quota is below 17%."""
import json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from jam import draw
from run_eval2 import FIND, MANY, one
from trial import quota
done = {tuple(o["core"]) for o in load_json(HERE / "jam_w.json")}; W = [o for o in load_json(HERE / "cover.json") if o["doubtful"] >= 3 and not (o["frame"] == "00011.jpg" and tuple(o["core"]) in done)]
W.sort(key=lambda o: -o["known"]); G = []      # dense and sparse windows share a question, so that the questions take about the same time
N = -(-len(W) // 5); G = [[] for _ in range(max(N, -(-sum(o["known"] for o in W) // 105)))]
for o in W:
    g = min((g for g in G if len(g) < 5), key=lambda g: sum(q["known"] for q in g)); g.append(o)
json.dump(G, open(HERE / "jam_groups.json", "w")); low = threading.Event()
def go(k):
    if low.is_set(): return {"name": f"jam_{k:02d}", "error": "not asked: quota", "seconds": 0}
    F = []
    for i, o in enumerate(G[k]): F.append(HERE / f"sheets/jam_{k:02d}_{i}.jpg"); F[-1].exists() or draw(o, F[-1])
    r = one((f"jam_{k:02d}", F, None, "gemini-4-neon", "medium", FIND, MANY))
    try:
        if quota()[1] < .17: low.set()
    except Exception as e: print("quota?", str(e)[:80])
    return r
if __name__ == "__main__":
    print("windows", len(W), "questions", len(G), "known vehicles per question", sorted(sum(o["known"] for o in g) for g in G), flush=True); q = quota(); t = time.time()
    for k in range(len(G)):
        for i, o in enumerate(G[k]): draw(o, HERE / f"sheets/jam_{k:02d}_{i}.jpg")
    with ThreadPoolExecutor(int(sys.argv[1])) as ex: R = list(ex.map(go, range(len(G))))
    print("seconds", round(time.time() - t), "quota", q, "->", quota()); [print("failed", r["name"], r["error"]) for r in R if "error" in r]; print("boxes", sum(len(p["vehicles"]) for r in R if "answer" in r for p in r["answer"]["pictures"]))
