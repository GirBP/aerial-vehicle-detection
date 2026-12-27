import sys, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from avd.common import LABELS
from run_eval2 import FIND, MANY, one
from trial import quota
W = json.loads((HERE / "windows_a.json").read_text()); gt = load_json(LABELS / "A.json")
def score(r):
    T = np.zeros(3, int); I = []
    for p, (n, x0, y0, c) in zip(r["answer"]["pictures"], W):
        P = np.array([[b[1] * .64 + x0, b[0] * .4 + y0, b[3] * .64 + x0, b[2] * .4 + y0] for b in p["vehicles"]], float); G = np.array([g[:4] for g in gt[n]], float); cx, cy = (G[:, 0] + G[:, 2]) / 2, (G[:, 1] + G[:, 3]) / 2
        G = G[(cx >= x0) & (cx < x0 + 640) & (cy >= y0) & (cy < y0 + 400)]; m = iou_matrix(P, G); used = set(); k = 0
        for a in np.argsort(-m.max(1)):
            j = int(np.argmax(m[a]))
            if m[a, j] >= .5 and j not in used: used.add(j); k += 1; I.append(m[a, j])
        T += [len(G), len(P), k]
    return "recall %.2f precision %.2f IoU %.2f" % (T[2] / T[0], T[2] / T[1], np.median(I))
q = quota(); F = [HERE / f"sheets/win_a_{i}.jpg" for i in range(4)]
with ThreadPoolExecutor(2) as ex: R = list(ex.map(one, [("win4_a_neon_low", F, None, "gemini-4-neon", "low", FIND, MANY), ("win4_a_hydrogen_medium", F, None, "gemini-4-hydrogen", "medium", FIND, MANY)]))
for r in R: print(r["name"], r.get("error") or (score(r), r["seconds"], r["usage"]))
print("quota", q, quota())
