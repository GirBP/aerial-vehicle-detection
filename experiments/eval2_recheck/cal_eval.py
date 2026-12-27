"""Teachers against the boxes a person confirmed on clip A, by distance band. IoU 0.5, one to one."""
from common2 import *
from avd.common import LABELS
gt = load_json(LABELS / "A.json")
bn = lambda d: "0-200" if d < 200 else "200-400" if d < 400 else "far"
def match(P, G, t=0.5):
    if not len(P) or not len(G): return []
    m = iou_matrix(np.array([p[:4] for p in P], float), np.array(G, float)); out, used = [], set()
    for i in np.argsort([-p[4] for p in P]):
        j = max((j for j in range(len(G)) if j not in used), key=lambda j: m[i, j], default=None)
        if j is not None and m[i, j] >= t: used.add(j); out.append((int(i), j, float(m[i, j])))
    return out
files = sorted(S.glob("cal_*.json"))
print("A: boxes confirmed by a person:", {b: sum(bn(d) == b for n in gt for d in distances(gt[n], view_of('A', n))) for b in ("0-200", "200-400", "far")})
for f in files:
    D = json.loads(f.read_text())
    if len(D) < 6: print(f.stem, "not complete", len(D)); continue
    line = []
    for c in (.1, .15, .2, .3, .4, .5):
        tp = {"0-200": 0, "200-400": 0}; fp = dict(tp); tot = dict(tp); ious = []
        for key, P in D.items():
            n = key.split("/")[1]; v = view_of("A", n); G = [g[:4] for g in gt[n]]; P = [p for p in P if p[4] >= c]
            gb, pb = [bn(d) for d in distances(G, v)], [bn(d) for d in distances(P, v)] if P else []
            M = match(P, G); hit = {i for i, _, _ in M}; ious += [x for _, j, x in M if gb[j] == "200-400"]
            for _, j, _ in M:
                if gb[j] in tp: tp[gb[j]] += 1
            for i, b in enumerate(pb):
                if i not in hit and b in fp: fp[b] += 1
            for b in gb:
                if b in tot: tot[b] += 1
        r, p = tp["200-400"] / tot["200-400"], tp["200-400"] / max(1, tp["200-400"] + fp["200-400"])
        line.append(f"{c}: R {r:.2f} P {p:.2f}")
    print(f"{f.stem[4:]:28}", " | ".join(line), f"| IoU {np.median(ious) if ious else 0:.2f}")
