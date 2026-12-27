"""Does a standing thing have a box on the neighbouring frames? The place is carried by the motion of the ground, up to six frames both ways; also asks the cards the person has answered."""
import json, pickle, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent / "opus"), str(HERE.parent), str(HERE.parent / "neon")]
from common2 import *
from merge import iou, ios
from still import carry
HERE = Path(__file__).parent; key = json.load(open(HERE / "key.json")); st = review(); field = pickle.load(open(HERE / "ground.pkl", "rb"))
items = load_json(ROOT / "data/review/decide_eval2/items.json")["items"]; answers = load_json(ROOT / "data/review/decide_eval2/decisions.json")
def frame(w, r): X, Y, k = key[f"f{w}.jpg"]["geo"]; return [r[0] / k + X, r[1] / k + Y, r[2] / k + X, r[3] / k + Y]
def places(n, b, far=6):
    out = {n: b}
    for step in (1, -1):
        k, p = FR.index(n), b
        for _ in range(far):
            f = field.get((FR[k], FR[k + step])) if 0 <= k + step < 28 else None
            if f is None: break
            p = carry(p, f); k += step
            if p is None or p[2] < 0 or p[3] < 0 or p[0] > 3840 or p[1] > 2160: break
            out[FR[k]] = p
    return dict(sorted(out.items()))
def report(name, n, b):
    P = places(n, b); r = []
    for f, p in P.items():
        q = max((x["b"] for x in st[f]["boxes"]), key=lambda x: iou(x, p)); v = iou(q, p); r.append(f"{f[3:5]}:{v:.2f}" + ("*" if f == n else ""))
    c = [(i["n"], answers.get(str(i["n"]))) for i in items for f, x in i["boxes"] if f in P and (iou(x, P[f]) > .2 or ios(x, P[f]) > .6)]
    d = distances([b], view_of("eval2", n))[0]; print(f"{name:34s} {[round(v) for v in b]} {d:5.0f} m |", " ".join(r), "| cards", sorted(set(c)))
if __name__ == "__main__":
    L = [("17 car behind tower A", "00017.jpg", [2570, 160, 2592, 173]), ("17 car behind tower B", "00017.jpg", [2592, 166, 2613, 179]), ("17 white in the lot C", "00017.jpg", [3680, 287, 3710, 304]), ("17 RV", "00017.jpg", [3475, 2020, 3565, 2150]),
         ("17 blue roof 1", "00017.jpg", [2940, 1533, 3000, 1567]), ("17 blue roof 2", "00017.jpg", [3010, 1538, 3075, 1580]), ("17 white roof", "00017.jpg", [3080, 1545, 3145, 1590]), ("17 dark thing in the lot", "00017.jpg", [3466, 352, 3495, 372]), ("17 debris in the lot", "00017.jpg", [3706, 352, 3745, 375]),
         ("21 roof unit", "00021.jpg", [3361, 470, 3379, 482]), ("21 64 in the lot", "00021.jpg", [3690, 569, 3728, 591]), ("21 car on the bridge", "00021.jpg", [3763, 835, 3792, 844]),
         ("26 RV", "00026.jpg", frame("26_05", (3, 476, 92, 520))), ("26 car on the ramp", "00026.jpg", frame("26_05", (778, 318, 812, 337))), ("26 behind trees", "00026.jpg", frame("26_07", (342, 428, 382, 443))), ("26 over the bridge", "00026.jpg", frame("26_17", (243, 649, 274, 660))),
         ("26 dark by the building", "00026.jpg", frame("26_17", (328, 214, 385, 236))), ("26 dark red between houses", "00026.jpg", frame("26_02", (348, 508, 402, 577))), ("26 green truck", "00026.jpg", frame("26_12", (573, 128, 682, 226)))]
    B = key["00026.jpg"]["boxes"]; L += [(f"26 box {i}", "00026.jpg", B[i]) for i in ("215", "226", "161", "119", "117", "39", "129", "206", "80", "169", "11", "9", "75")]
    for x in L: report(*x)
