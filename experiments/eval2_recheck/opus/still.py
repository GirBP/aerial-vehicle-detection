"""Vehicles that stand still but have no box on some of the frames. The motion of the ground between neighbouring frames carries every box on; boxes that
land on boxes are one standing thing; where a thing seen on five frames or more is missing, its place is proposed."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "neon")]
from common2 import *
from merge import iou, ios
G = {n: cv2.imread(str(FRAMES / "eval2" / n), cv2.IMREAD_GRAYSCALE) for n in FR}; NX, NY = 13, 8
def feats(n): o = cv2.ORB_create(30000, fastThreshold=9); k, d = o.detectAndCompute(G[n], None); return np.float32([p.pt for p in k]), d
def ground(a, b):
    """Local motion of the ground from frame a to frame b on a grid of 13 by 8 nodes."""
    (P, D), (Q, E) = F[a], F[b]; m = cv2.BFMatcher(cv2.NORM_HAMMING); out = {}
    for j in range(NY):
        for i in range(NX):
            x, y = i * 3840 / (NX - 1), j * 2160 / (NY - 1); I = np.where((abs(P[:, 0] - x) < 260) & (abs(P[:, 1] - y) < 230))[0]; J = np.where((abs(Q[:, 0] - x) < 420) & (abs(Q[:, 1] - y) < 380))[0]
            if len(I) < 30 or len(J) < 30: continue
            M = [p for p, q in (z for z in m.knnMatch(D[I], E[J], k=2) if len(z) == 2) if p.distance < .75 * q.distance]
            if len(M) < 15: continue
            A, ok = cv2.estimateAffinePartial2D(P[I[[z.queryIdx for z in M]]], Q[J[[z.trainIdx for z in M]]], method=cv2.RANSAC, ransacReprojThreshold=4)
            if A is not None and ok.sum() >= 12: out[(i, j)] = (A, int(ok.sum()))
    return out
def carry(b, field):
    x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; best = sorted(field, key=lambda n: (n[0] * 3840 / (NX - 1) - x) ** 2 + (n[1] * 2160 / (NY - 1) - y) ** 2)[:4]
    if not best: return None
    A = max((field[n] for n in best[:2]), key=lambda v: v[1])[0]; c = A @ [x, y, 1]; s = float(np.hypot(A[0, 0], A[1, 0])); w, h = (b[2] - b[0]) * s / 2, (b[3] - b[1]) * s / 2; return [c[0] - w, c[1] - h, c[0] + w, c[1] + h]
if __name__ == "__main__":
    import time; t = time.time(); F = {}
    with ThreadPoolExecutor(6) as ex: F = dict(zip(FR, ex.map(feats, FR))); pairs = [(FR[k], FR[k + 1]) for k in range(27)] + [(FR[k + 1], FR[k]) for k in range(27)]; field = dict(zip(pairs, ex.map(lambda p: ground(*p), pairs)))
    print("motion", round(time.time() - t), "s, nodes per pair", sorted(len(v) for v in field.values())[:5]); st = review(); B = {n: [b["b"] for b in st[n]["boxes"]] for n in FR}; seen, things = set(), []
    def go(n, b, step):
        """Follow a place frame by frame; [(frame, box or None, place)]."""
        out, k, miss = [], FR.index(n), 0
        while 0 <= k + step < 28 and miss < 4:
            p = carry(b, field[(FR[k], FR[k + step])]); k += step
            if p is None or p[0] < 0 or p[1] < 0 or p[2] > 3840 or p[3] > 2160: break
            c = max(range(len(B[FR[k]])), key=lambda i: iou(p, B[FR[k]][i]) if abs(B[FR[k]][i][0] - p[0]) < 200 else 0); hit = iou(p, B[FR[k]][c]) >= .45; out.append((FR[k], c if hit else None, [round(float(v), 1) for v in p])); b = B[FR[k]][c] if hit else p; miss = 0 if hit else miss + 1
        return out
    for n in FR:
        for i, b in enumerate(B[n]):
            if (n, i) in seen: continue
            tr = [(n, i, b)] + go(n, b, 1); back = go(n, b, -1); tr = sorted(back + tr, key=lambda x: x[0]); hits = [(f, c) for f, c, _ in tr if c is not None]; seen |= set(hits)
            if len(hits) >= 5: things.append(tr)
    from still_pick import like
    V = {n: view_of("eval2", n) for n in FR}; picked, T = [], {}
    for q, tr in enumerate(things):
        hit = {f: B[f][c] for f, c, _ in tr if c is not None}; K = sorted(FR.index(f) for f in hit); inner = [f for f, c, _ in tr if K[0] <= FR.index(f) <= K[-1]]; share = len(hit) / len(inner)
        for f, c, p in tr:
            k = FR.index(f)
            if c is not None or st[f]["reviewed"] or distances([p], V[f])[0] >= 400: continue
            near = min(K, key=lambda i: abs(i - k)); inside = K[0] < k < K[-1]
            why = "track full of holes" if share < .55 else "far from a sighting" if abs(near - k) > 3 or (not inside and abs(near - k) > 2) else "another box there" if any(iou(p, o) >= .2 or ios(o, p) >= .35 or ios(p, o) >= .6 for o in B[f] if abs(o[0] - p[0]) < 200) else None
            if not why:
                v, dx, dy = like(FR[near], hit[FR[near]], f, p)
                if v < .8: why = "does not look the same"
                else: picked.append({"thing": q, "frame": f, "b": [round(p[0] + dx, 1), round(p[1] + dy, 1), round(p[2] + dx, 1), round(p[3] + dy, 1)], "like": round(float(v), 2), "seen": len(hit), "from": FR[near]})
            T[why or "taken"] = T.get(why or "taken", 0) + 1
    print("standing things", len(things), T, "things filled", len({x["thing"] for x in picked}), "in", round(time.time() - t), "s"); json.dump(picked, open(HERE / "still.json", "w"))
