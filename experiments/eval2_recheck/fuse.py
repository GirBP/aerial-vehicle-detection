"""All voices of a frame joined into candidates, and candidates of 28 frames joined into tracks (one vehicle = one track)."""
from common2 import *
from flow import links
PRIOR = ["yolo2", "rtdetr2", "yolo1", "rtdetr1", "owl2", "owl1", "haiku"]          # whose geometry is taken first: IoU with a person on clip A
FILES = {"rtdetr1": "ev_rtdetr-x_pt_1_640.json", "yolo2": "ev_yolo26x_pt_1_5_1280.json", "owl2": "ev_owlv2-base_1_5_960.json"}
FAM = {"rtdetr1": "rtdetr", "rtdetr2": "rtdetr", "yolo1": "yolo", "yolo2": "yolo", "owl1": "owl", "owl2": "owl", "haiku": "haiku"}

def inside(a, b): return b[0] <= (a[0] + a[2]) / 2 <= b[2] and b[1] <= (a[1] + a[3]) / 2 <= b[3]

def same(a, b, i):
    """One vehicle: a clear overlap, or a fair one with nearly the same middle. Neighbours in a jam must not be glued together."""
    if i >= 0.5: return True
    w, h = max(a[2] - a[0], b[2] - b[0]), max(a[3] - a[1], b[3] - b[1])
    return i >= 0.3 and abs(a[0] + a[2] - b[0] - b[2]) < 0.4 * w and abs(a[1] + a[3] - b[1] - b[3]) < 0.4 * h

def support(o) -> int:
    f = fams(o["v"]); return sum(f[k] >= t for k, t in THR.items()) + (f["haiku"] > .9) + (o["acc"] is not None)

def groups(B):
    """Boxes that hold two or more supported boxes standing side by side: a piece of a jam, not a vehicle."""
    if not B: return
    b = np.array([o["b"] for o in B], float); area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None); iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy; sup = np.array([support(o) for o in B])
    for k, o in enumerate(B):
        inn = [i for i in range(len(B)) if i != k and sup[i] >= 2 and area[i] < .72 * area[k] and inter[k, i] > .7 * area[i]]
        o["group"] = any(inter[i, j] < .25 * min(area[i], area[j]) for i in inn for j in inn if i < j)

def candidates(n, new) -> list[dict]:
    rows = []
    for src, D in new.items():
        rows += [(src, b[:4], b[4]) for b in D.get(f"eval2/{n}", [])]
    for q in clusters(n):
        for s, c in q["conf"].items(): rows.append(("yolo1" if s == "yolo26x" else "owl1", q["b"], c))
        if q["haiku"]: rows.append(("haiku", q["b"], sum(v in YES for v in q["votes"]) / 3))
    acc = [b["b"] for b in review()[n]["boxes"]]
    out = [{"b": b, "acc": i, "v": {}} for i, b in enumerate(acc)]                 # accepted boxes stay the reference
    for src, b, c in sorted(rows, key=lambda r: (PRIOR.index(r[0]), -r[2])):
        j = -1
        if out:
            m = iou_matrix(np.array([b], float), np.array([o["b"] for o in out], float))[0]
            for k in np.argsort(-m)[:4]:
                if same(b, out[k]["b"], m[k]): j = int(k); break
        if j < 0: out.append({"b": [round(float(v), 1) for v in b], "acc": None, "v": {}}); j = len(out) - 1
        o = out[j]
        if c > o["v"].get(src, (0,))[0]: o["v"][src] = (round(float(c), 3), [round(float(v), 1) for v in b])
    v = view_of("eval2", n)
    for o, d in zip(out, distances([o["b"] for o in out], v)): o["d"] = round(float(d), 1)
    out = [o for o in out if o["acc"] is not None or (o["d"] < 600 and hope(o["v"]))]
    groups(out)
    return out

def hope(v) -> bool:
    """Is there any reason to look at it at all?"""
    c = lambda s: v.get(s, (0,))[0]
    return c("haiku") > 0.3 or max(c("rtdetr1"), c("rtdetr2")) >= 0.15 or max(c("yolo1"), c("yolo2")) >= 0.10 or max(c("owl1"), c("owl2")) >= 0.2

def tracks(C: dict) -> list[list[tuple[int, int]]]:
    L = links({n: [o["b"] for o in C[n]] for n in FR}); up = {}
    for k, (f, b) in L.items():
        A, B = C[FR[k - 1]], C[FR[k]]
        if not A or not B: continue
        F = np.zeros((len(A), len(B)))
        for i, x in enumerate(f):
            if x: F[i] += iou_matrix(np.array([x[:4]]), np.array([o["b"] for o in B], float))[0]
        for j, x in enumerate(b):
            if x: F[:, j] += iou_matrix(np.array([x[:4]]), np.array([o["b"] for o in A], float))[0]
        while True:                                                                   # best pairs first
            i, j = np.unravel_index(np.argmax(F), F.shape)
            if F[i, j] < 0.7: break                                                   # of 2: both directions agree
            up[(k + 1, int(j))] = (k, int(i)); F[i, :] = 0; F[:, j] = 0
        for i, x in enumerate(f): A[i]["to"] = x
        for j, x in enumerate(b): B[j]["from"] = x
    out, at = [], {}
    for k in range(1, 29):
        for i in range(len(C[FR[k - 1]])):
            p = up.get((k, i))
            if p in at: at[(k, i)] = at[p]; out[at[p]].append((k, i))
            else: at[(k, i)] = len(out); out.append([(k, i)])
    return out


THR = {"rtdetr": 0.20, "yolo": 0.15, "owl": 0.20}      # thresholds of cal_rule.py, looked at on clip A only

def fams(v) -> dict:
    c = lambda s: v.get(s, (0,))[0]
    return {"rtdetr": max(c("rtdetr1"), c("rtdetr2")), "yolo": max(c("yolo1"), c("yolo2")), "owl": max(c("owl1"), c("owl2")), "haiku": c("haiku")}

def nfam(v) -> int:
    f = fams(v); return sum(f[k] >= t for k, t in THR.items())
