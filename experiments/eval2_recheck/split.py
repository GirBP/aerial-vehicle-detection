"""At the far end of the zone a box over two cars looks nearer than 400 m. Such boxes are replaced by the single cars that the models proposed inside."""
from final import *
from sheets import sheet
from fuse import FILES
RAW = {k: json.loads((S / f).read_text()) for k, f in FILES.items()}
area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])

def local(F):
    """q["one"]: area of a single car at this place, the median of the nearest boxes with an accurate outline (YOLO26x or RT-DETR)."""
    for n in FR:
        B = np.array([q["b"] for q in F[n]], float); good = np.array([bool({"yolo1", "yolo2", "rtdetr1"} & set(q["v"])) and not q.get("whole") for q in F[n]]); a = area(B); c = np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1)
        for i, q in enumerate(F[n]):
            d = np.hypot(c[:, 0] - c[i, 0], 2.5 * (c[:, 1] - c[i, 1])); near = [j for j in np.argsort(d)[1:40] if good[j] and d[j] < 330][:12]
            q["one"] = float(np.percentile(a[near], 40)) if len(near) >= 5 else None; q["r"] = a[i] / q["one"] if q["one"] else 1.0

def inside(n, b, one):
    """Single-size proposals whose middle lies in the box, the surest first, not on each other."""
    P = []
    for k, D in RAW.items():
        for p in D.get(f"eval2/{n}", []):
            x, y = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2; s = (p[2] - p[0]) * (p[3] - p[1]) / one
            if p[4] >= .1 and b[0] - 2 <= x <= b[2] + 2 and b[1] - 2 <= y <= b[3] + 2 and .5 < s < 1.45: P.append((p[4] + (.1 if k == "yolo2" else 0), p[:4], k))
    keep = []
    for c, p, k in sorted(P, key=lambda v: -v[0]):
        if all(iou_matrix(np.array([p]), np.array([z[1]]))[0, 0] < .3 and ios(p, z[1]) < .5 for z in keep): keep.append((c, p, k))
    return keep

def two_cars(n, q):
    """The single cars that make up an oversized box: each lies in it almost whole, they do not lie on each other, and together they fill most of it."""
    b, one = q["b"], q["one"]
    if not one or q["r"] < 1.45 or q["d"] >= 440 or q["d"] * np.sqrt(q["r"]) <= 345 or q.get("whole"): return []
    a = (b[2] - b[0]) * (b[3] - b[1]); cut = lambda p: max(0, min(p[2], b[2]) - max(p[0], b[0])) * max(0, min(p[3], b[3]) - max(p[1], b[1]))
    S1 = [p for _, p, _ in inside(n, b, one) if cut(p) >= .78 * (p[2] - p[0]) * (p[3] - p[1])]; best = []
    for i, x in enumerate(S1):
        for y in S1[i + 1:]:
            if ios(x, y) < .3 and cut(x) + cut(y) >= .62 * a and (not best or cut(x) + cut(y) > sum(cut(z) for z in best)): best = [x, y]
    return best

if __name__ == "__main__":
    F = pickle.load(open(S / "final.pkl", "rb")); local(F); G = {}
    for n in FR:
        for q in F[n]:
            if q["r"] > 1.3 and q["d"] < 440 and q["one"] and q["d"] * np.sqrt(q["r"]) > 345: G.setdefault(q["t"], []).append((n, q))
    want = sorted(G.items(), key=lambda x: (x[1][0][0], x[1][0][1]["b"][0])); reg = {}
    for i, (t, m) in enumerate(want): reg[i + 1] = [[n, q["b"]] for n, q in m]
    (S / "far.json").write_text(json.dumps(reg)); per = 154; two = lambda m: max(m, key=lambda x: x[1]["r"])
    for s in range(0, len(want), per): sheet([(s + j + 1, [(two(m)[0], two(m)[1]["b"])]) for j, (_, m) in enumerate(want[s:s + per])], S / f"far_{s // per + 1:02}.jpg", 1548, 1, 100)
    print("boxes too large for their place", sum(len(m) for m in G.values()), "tracks", len(want), "| with two or more singles inside", sum(len(inside(n, q["b"], q["one"])) >= 2 for m in G.values() for n, q in m))
