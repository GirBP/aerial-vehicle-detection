"""The disputed things stand still: follow each through the frames by the motion of the picture around it, and gather its boxes from every frame."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from merge import iou, ios
G = {n: cv2.imread(str(FRAMES / "eval2" / n), cv2.IMREAD_GRAYSCALE) for n in FR}
def step(a, b, box, r=420):
    """Where a standing thing of frame a is in frame b; None if it cannot be told."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2; x0, y0, x1, y1 = [int(v) for v in (max(0, cx - r), max(0, cy - r), min(3840, cx + r), min(2160, cy + r))]; orb = cv2.ORB_create(2500, fastThreshold=8)
    m = 260; X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(3840, x1 + m), min(2160, y1 + m); k1, d1 = orb.detectAndCompute(G[a][y0:y1, x0:x1], None); k2, d2 = orb.detectAndCompute(G[b][Y0:Y1, X0:X1], None)
    if d1 is None or d2 is None: return None
    M = [p for p, q in (z for z in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2) if len(z) == 2) if p.distance < .78 * q.distance]
    if len(M) < 20: return None
    P, Q = np.float32([k1[m_.queryIdx].pt for m_ in M]) + [x0, y0], np.float32([k2[m_.trainIdx].pt for m_ in M]) + [X0, Y0]; A, ok = cv2.estimateAffinePartial2D(P, Q, method=cv2.RANSAC, ransacReprojThreshold=5)
    if A is None or ok.sum() < 15: return None
    c = A @ [cx, cy, 1]; s = float(np.hypot(A[0, 0], A[1, 0])); w, h = (box[2] - box[0]) * s, (box[3] - box[1]) * s; q = [c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2]
    return [round(float(v), 1) for v in q] if q[2] > 0 and q[0] < 3840 and q[3] > 0 and q[1] < 2160 else None
def everywhere(known):
    """known: [(frame, box)]. The box in every frame: from the nearest known frame, step by step."""
    pos = {f: b for f, b in known}; order = [int(f[:5]) for f in pos]
    for k in range(min(order), 28):
        if f"{k + 1:05d}.jpg" not in pos and f"{k:05d}.jpg" in pos and (b := step(f"{k:05d}.jpg", f"{k + 1:05d}.jpg", pos[f"{k:05d}.jpg"])): pos[f"{k + 1:05d}.jpg"] = b
    for k in range(max(order), 1, -1):
        if f"{k - 1:05d}.jpg" not in pos and f"{k:05d}.jpg" in pos and (b := step(f"{k:05d}.jpg", f"{k - 1:05d}.jpg", pos[f"{k:05d}.jpg"])): pos[f"{k - 1:05d}.jpg"] = b
    return pos
if __name__ == "__main__":
    D = json.load(open(HERE / "final_set.json")); out, ask = D["out"], D["ask"]; from ruler import board
    with ThreadPoolExecutor(6) as ex: Z = dict(zip(ask, ex.map(everywhere, ask.values())))
    L = []
    for q, pos in Z.items():
        kn = {f for f, _ in ask[q]}; found = []
        for f, b in sorted(pos.items()):
            for o in list(out[f]):
                if o["how"] != "person" and (iou(o["b"], b) >= .3 or ios(b, o["b"]) >= .8) and f not in kn: out[f].remove(o); found.append((f, o["b"], len(o["voices"])))
        ask[q] = sorted([[f, list(b)] for f, b in ask[q]] + [[f, list(b)] for f, b, _ in found]); print(q, "known", len(kn), "followed to", len(pos), "frames; more boxes found:", [(f[3:5], v) for f, _, v in found])
        F = sorted(ask[q]); L += [(f, b, [], f"{q} f{f[3:5]}", 372, 2.0, 50) for f, b in ([F[0], F[len(F) // 3], F[2 * len(F) // 3], F[-1]] + F)[:4]]
    board(L, HERE / "sheets/stand.jpg", 4); json.dump({"out": out, "ask": ask}, open(HERE / "final_set2.json", "w")); print(sum(map(len, out.values())))
