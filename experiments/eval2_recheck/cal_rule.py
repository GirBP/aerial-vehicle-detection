"""How often is a candidate a real vehicle, depending on which families of models saw it? Clip A, boxes confirmed by a person."""
from common2 import *
import collections
from avd.common import LABELS
import fuse
from cal_eval import match
gt = load_json(LABELS / "A.json"); src = {"rtdetr1": "cal_rtdetr-x_pt_1_640.json", "rtdetr2": "cal_rtdetr-x_pt_2_640.json", "yolo2": "cal_yolo26x_pt_2_1280.json", "owl2": "cal_owlv2-base_2_960.json"}
new = {k: json.loads((S / f).read_text()) for k, f in src.items()}
rows, miss = [], 0
for n in gt:
    cl = load_json(ROOT / f"results/workflow/clusters/A_{n[:5]}.json")["clusters"]
    r = [(s, b[:4], b[4]) for s, D in new.items() for b in D[f"A/{n}"]]
    for q in cl:
        for s, c in q["conf"].items(): r.append(("yolo1" if s == "yolo26x" else "owl1", q["b"], c))
        if q["haiku"]: r.append(("haiku", q["b"], sum(v in YES for v in q["votes"]) / 3))
    out = []
    for s, b, c in sorted(r, key=lambda x: (fuse.PRIOR.index(x[0]), -x[2])):
        j = -1
        if out:
            m = iou_matrix(np.array([b], float), np.array([o["b"] for o in out], float))[0]
            for k in np.argsort(-m)[:4]:
                if fuse.same(b, out[k]["b"], m[k]): j = int(k); break
        if j < 0: out.append({"b": b, "v": {}}); j = len(out) - 1
        out[j]["v"][s] = max(out[j]["v"].get(s, 0), c)
    v = view_of("A", n); d = distances([o["b"] for o in out], v); G = [g[:4] for g in gt[n]]; gd = distances(G, v)
    hit = {}
    m = iou_matrix(np.array([o["b"] for o in out], float), np.array(G, float))
    used = set()
    for i, j in sorted(((i, j) for i in range(len(out)) for j in range(len(G)) if m[i, j] >= .4), key=lambda t: -m[t]):
        if i not in hit and j not in used: hit[i] = j; used.add(j)
    miss += sum(1 for j, x in enumerate(gd) if x < 400 and j not in used)
    for i, o in enumerate(out):
        if d[i] < 400 or (i in hit and gd[hit[i]] < 400): rows.append((o["v"], i in hit, float(m[i].max())))
print("candidates", len(rows), "real", sum(h for _, h, _ in rows), "| human boxes that no voice proposed:", miss)
def fams(v):
    c = lambda s: v.get(s, 0)
    return {"rtdetr": max(c("rtdetr1"), c("rtdetr2")), "yolo": max(c("yolo1"), c("yolo2")), "owl": max(c("owl1"), c("owl2")), "haiku": c("haiku")}
def show(name, test):
    s = [h for v, h, _ in rows if test(fams(v))]; print(f"{name:66} {len(s):4} candidates, real {sum(s):4} = {np.mean(s) if s else 0:.3f}")
D = lambda f, a=.2, b=.15, c=.2: (f["rtdetr"] >= a) + (f["yolo"] >= b) + (f["owl"] >= c)
if __name__ == "__main__":
    show("three detector families", lambda f: D(f) == 3)
    show("two detector families", lambda f: D(f) == 2)
    show("two detector families and Haiku 3 of 3", lambda f: D(f) == 2 and f["haiku"] > .9)
    show("two detector families, Haiku less", lambda f: D(f) == 2 and f["haiku"] <= .9)
    show("one detector family", lambda f: D(f) == 1)
    show("one detector family and Haiku 3 of 3", lambda f: D(f) == 1 and f["haiku"] > .9)
    show("one detector family, Haiku 0", lambda f: D(f) == 1 and f["haiku"] < .1)
    show("only Haiku 3 of 3", lambda f: D(f) == 0 and f["haiku"] > .9)
    show("nobody above the thresholds, Haiku below 3", lambda f: D(f) == 0 and f["haiku"] <= .9)
    # the unmatched ones with strong support: what are they?
    bad = [(v, round(m, 2)) for v, h, m in rows if not h and D(fams(v)) >= 2]
    print("unmatched with two or more families:", len(bad), "| with overlap 0.2-0.4 (another box on the same car):", sum(.15 < m < .4 for _, m in bad), "| over 0.4 (a repeat):", sum(m >= .4 for _, m in bad))
