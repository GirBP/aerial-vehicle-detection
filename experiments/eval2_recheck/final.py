"""The boxes of every frame: judged vehicles without repeats, then the seconds in which a vehicle was lost are filled from its neighbours in time."""
from assemble import *
from flow import interval
from fuse import support
from multiprocessing import Pool
GEO = ["yolo2", "yolo1", "rtdetr2", "rtdetr1", "owl2", "owl1", "haiku"]

def ios(a, b):
    """Share of the smaller box that lies in the other one."""
    x = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); s = lambda q: (q[2] - q[0]) * (q[3] - q[1]); return x / min(s(a), s(b))

def chosen(C, T, V):
    """{frame: [{b, track, acc, how}]}: own verdict first, then the verdict of the track. Of two boxes on one vehicle the better supported stays."""
    out = {n: [] for n in FR}
    for ti, (t, v) in enumerate(zip(T, V)):
        for k, i in t:
            o = C[FR[k - 1]][i]; me = o.get("me")
            whole = me == "y" and str(o.get("ref"))[:1] in "swq" and o["acc"] is not None      # a lorry or a motorhome that I have seen as one vehicle
            if o.get("group") and not whole: continue
            far = me is None and v is None and o["d"] >= 440 and support(o) >= 2      # beyond the metrics: the agreement of the models is enough
            if me == "y" or (v == "y" and me is None) or far: out[FR[k - 1]].append({"b": o["b"], "t": ti, "acc": o["acc"], "v": o["v"], "d": o["d"], "how": "seen", "whole": whole and bool(o.get("group"))})
    gone = 0
    for n, B in out.items():
        rank = lambda q: (q["whole"], q["acc"] is not None, len({s[:4] for s in q["v"]}), max((c for c, _ in q["v"].values()), default=0)); keep = []
        for q in sorted(B, key=rank, reverse=True):
            if any(iou_matrix(np.array([q["b"]], float), np.array([z["b"]], float))[0, 0] >= .45 or ios(q["b"], z["b"]) >= .75 for z in keep): gone += 1; continue
            keep.append(q)
        out[n] = keep
    return out, gone

def alike(n1, b1, n2, b2) -> float:
    """Correlation of the two pictures, allowing the second box to be a few pixels off."""
    w, h = 40, 28; g = lambda n, b, m: cv2.cvtColor(crop0(n, b, m, w, h), cv2.COLOR_BGR2GRAY)
    return float(cv2.matchTemplate(g(n2, b2, .22), g(n1, b1, 0), cv2.TM_CCOEFF_NORMED).max())
def crop0(n, b, margin, w, h):
    bw, bh = b[2] - b[0], b[3] - b[1]; x1, y1 = b[0] - margin * bw, b[1] - margin * bh; kx, ky = w / bw, h / bh
    return cv2.warpAffine(img(n), np.array([[kx, 0, -kx * x1], [0, ky, -ky * y1]], np.float32), (int(w * (1 + 2 * margin)), int(h * (1 + 2 * margin))), flags=cv2.INTER_AREA if kx < 1 else cv2.INTER_CUBIC)

def fill(F, rounds=3, least=.86):
    """A vehicle of frame k that nobody marked in frame k+1 (or k-1), although it is still there and looks the same."""
    added, src = 0, {n: list(range(len(F[n]))) for n in FR}
    for r in range(rounds):
        jobs = [(k, [F[FR[k - 1]][i]["b"] for i in src[FR[k - 1]]], [F[FR[k]][i]["b"] for i in src[FR[k]]]) for k in range(1, 28)]
        with Pool(4) as p: L = {k: (f, b) for k, f, b in p.imap_unordered(interval, jobs)}
        new = {n: [] for n in FR}
        for k in range(1, 28):
            for a, b, moved in ((FR[k - 1], FR[k], L[k][0]), (FR[k], FR[k - 1], L[k][1])):
                for i, x in zip(src[a], moved):
                    if not x or x[4] < .6: continue
                    q = x[:4]; w, h = q[2] - q[0], q[3] - q[1]
                    vis = max(0, min(q[2], 3840) - max(q[0], 0)) * max(0, min(q[3], 2160) - max(q[1], 0)) / (w * h)
                    if vis < .95: continue
                    B = [z["b"] for z in F[b] + new[b]]
                    if B and any(iou_matrix(np.array([q]), np.array([z], float))[0, 0] >= .3 or ios(q, z) >= .38 for z in B): continue
                    s = alike(a, F[a][i]["b"], b, q)
                    if s >= least: new[b].append({"b": [round(v, 1) for v in q], "t": F[a][i]["t"], "acc": None, "v": {}, "how": "filled", "like": round(s, 2), "from": (a, i)})
        src = {}
        for n in FR:
            v = view_of("eval2", n)
            for z in new[n]: z["d"] = round(float(distances([z["b"]], v)[0]), 1)
            src[n] = list(range(len(F[n]), len(F[n]) + len(new[n]))); F[n] += new[n]; added += len(new[n])
        print("round", r + 1, "filled", sum(map(len, new.values())), flush=True)
        if not any(new.values()): break
    return added

if __name__ == "__main__":
    C, T, A, J = load(); V = judge(C, T, J); F, gone = chosen(C, T, V); n0 = sum(map(len, F.values()))
    print("boxes on judged vehicles", n0, "| repeats removed", gone, "| of them accepted before", sum(q["acc"] is not None for B in F.values() for q in B)); added = fill(F)
    pickle.dump(F, open(S / "final.pkl", "wb")); d = [q["d"] for B in F.values() for q in B]
    print("all", sum(map(len, F.values())), "filled", added, "| 0-200", sum(x < 200 for x in d), "| 200-400", sum(200 <= x < 400 for x in d), "| per frame", [len(F[n]) for n in FR])
