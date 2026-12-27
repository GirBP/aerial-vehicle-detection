"""Boxes nearer than 400 m in which one and the same teacher sees two separate vehicles that together fill the box."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from finish import clean
from merge import EV, iou, ios
from eyes import grid, CY, MA, YE
def pairs(b, X):
    A = (b[2] - b[0]) * (b[3] - b[1]); P = [x for x in X if abs(x[0] - b[0]) < 260 and x[4] >= .22 and ios(b, x) >= .82 and .22 * A <= (x[2] - x[0]) * (x[3] - x[1]) <= .74 * A]; best = None
    for i, p in enumerate(P):
        for q in P[i + 1:]:
            if iou(p, q) >= .3 or max(ios(p, q), ios(q, p)) >= .55: continue
            u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - iou(p, q) / (1 + iou(p, q)) * ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]))
            if u >= .62 * A and (best is None or p[4] + q[4] > best[0]): best = (p[4] + q[4], [round(v, 1) for v in p[:4]], [round(v, 1) for v in q[:4]])
    return best
if __name__ == "__main__":
    out, _, _ = clean(load_json(HERE / "merged.json")); E = {s: load_json(HERE.parent / f) for s, (f, _) in EV.items()}; seen = {(e["frame"], tuple(e["show"][0][0])) for e in json.load(open(HERE / "eyes.json"))} | {(e["frame"], tuple(e["show"][1][0])) for e in json.load(open(HERE / "eyes.json")) if len(e["show"]) > 1}; L = []
    for n in FR:
        d = distances([b["b"] for b in out[n]], view_of("eval2", n))
        for b, z in zip(out[n], d):
            if z >= 400 or b["how"] == "person" or (n, tuple(b["b"])) in seen: continue
            r = [(s, pairs(b["b"], E[s][f"eval2/{n}"])) for s in EV]; r = [(s, x) for s, x in r if x]
            if r: s, (c, p, q) = max(r, key=lambda x: x[1][0]); L.append({"frame": n, "b": b["b"], "p": p, "q": q, "d": round(float(z)), "voices": b["voices"], "by": [s for s, _ in r], "conf": round(c, 2), "show": [(b["b"], YE), (p, CY), (q, MA)]})
    L.sort(key=lambda x: x["d"]); [x.update(i=i, tag=f"{i} {x['d']}m {len(x['voices'])}v {len(x['by'])}t {x['conf']}") for i, x in enumerate(L)]; json.dump(L, open(HERE / "doubles.json", "w")); print(len(L), "below 200 m:", sum(x["d"] < 200 for x in L))
    for k in range(0, len(L), 40): grid(L[k:k + 40], HERE / f"sheets/dbl_{k // 40}.jpg")
