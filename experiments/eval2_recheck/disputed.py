"""The tracks that I could not decide, joined into objects by their place on the ground: one question per object."""
from last import *
from motion import fields
HAND = {"00008.jpg": [2073, 916, 2181, 1025], "00012.jpg": [1437, 1179, 1616, 1317], "00014.jpg": [943, 1366, 1159, 1525], "00015.jpg": [797, 1519, 890, 1592]}
def grounds():
    """H[k]: from frame k to frame 14, through the motion of the background."""
    step = {}
    for k, (p, d) in fields().items(): step[k], _ = cv2.findHomography(p, p + d, cv2.RANSAC, 4.0)
    H = {14: np.eye(3)}
    for k in range(13, 0, -1): H[k] = H[k + 1] @ step[k]
    for k in range(15, 29): H[k] = H[k - 1] @ np.linalg.inv(step[k - 1])
    return H
if __name__ == "__main__":
    C, T, A, J = load(); V = judge(C, T, J); F = pickle.load(open(S / "last.pkl", "rb"))
    for n, b in HAND.items():
        F[n] = [q for q in F[n] if ios(q["b"], b) < .75 or q.get("whole")]; F[n].append({"b": b, "t": -1, "acc": None, "v": {}, "how": "hand", "d": round(float(distances([b], view_of("eval2", n))[0]), 1)})
    pickle.dump(F, open(S / "last2.pkl", "wb")); H = grounds(); L = []
    for t, v in zip(T, V):
        m = []
        for k, i in t:
            o = C[FR[k - 1]][i]
            if o.get("me") == "y" or (o.get("me") != "u" and v != "u"): continue
            B = np.array([q["b"] for q in F[FR[k - 1]]], float)
            if iou_matrix(np.array([o["b"]], float), B).max() >= .35 or any(ios(o["b"], b) >= .55 for b in B): continue
            m.append((k, o["b"], o["d"], o))
        if m and min(x[2] for x in m) < 400: L.append(m)
    pt = lambda k, b: cv2.perspectiveTransform(np.array([[[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]]], np.float32), H[k])[0, 0]; size = lambda k, b: max(b[2] - b[0], b[3] - b[1])
    obj = []
    for m in sorted(L, key=len, reverse=True):
        p = np.median([pt(k, b) for k, b, _, _ in m], 0); s = np.median([size(k, b) for k, b, _, _ in m])
        for g in obj:
            if np.linalg.norm(g["p"] - p) < .8 * max(s, g["s"]) + 6: g["m"] += m; break
        else: obj.append({"p": p, "s": s, "m": list(m)})
    fam = lambda g: max(support(x[3]) for x in g["m"]); pickle.dump(obj, open(S / "objects.pkl", "wb"))
    print("undecided tracks", len(L), "objects", len(obj), "| boxes", sum(len(g["m"]) for g in obj), "| seen on one frame only", sum(len({x[0] for x in g["m"]}) == 1 for g in obj), "| supported by 0/1/2/3+ voices", [sum(fam(g) == i for g in obj) for i in range(3)], sum(fam(g) >= 3 for g in obj))
