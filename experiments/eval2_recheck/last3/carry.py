"""Boxes of the neighbouring frames, which the readers have read, followed through the video into frames 17, 21 and 26. Where they land on nothing, a vehicle may lack a box.
Also tells which share of the boxes that stand there is met this way: that is how well the check can see."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent / "opus"), str(HERE.parent), str(HERE.parent / "neon")]
from common2 import *
from merge import iou, ios
from flow import FIRST, STEP, follow
HERE = Path(__file__).parent; TARGET = (17, 21, 26); K = sorted({k for n in TARGET for k in (n - 1, n)})
if __name__ == "__main__":
    t = time.time(); st = review(); B = {n: [b["b"] for b in st[n]["boxes"]] for n in FR}; need = {FIRST + STEP * (k - 1) + 2 * j for k in K for j in range(16)}; G = {}
    cap = cv2.VideoCapture(str(ROOT / "data/videos/eval2.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, 0); i = 0
    while i <= max(need):
        if i in need: ok, f = cap.read(); G[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        else: ok = cap.grab()
        i += 1
    n = FR[16]; a = cv2.cvtColor(img(n), cv2.COLOR_BGR2GRAY); print("video read", round(time.time() - t), "s; frame 17 of the video against the labelled one, mean difference", round(float(np.abs(a.astype(int) - G[FIRST + STEP * 16]).mean()), 2))
    seq = lambda k: [G[FIRST + STEP * (k - 1) + 2 * j] for j in range(16)]; jobs = [(n, "before", seq(n - 1), B[FR[n - 2]]) for n in TARGET] + [(n, "after", seq(n)[::-1], B[FR[n]]) for n in TARGET]
    with ThreadPoolExecutor(6) as ex: R = list(ex.map(lambda j: (j[0], j[1], follow(j[2], j[3])), jobs))
    out = {}
    for n in TARGET:
        L = {s: [x for x in r if x] for m, s, r in R if m == n}; here = np.array(B[FR[n - 1]], float); land = {s: np.array([x[:4] for x in v]) for s, v in L.items()}; view = view_of("eval2", FR[n - 1])
        z = distances(B[FR[n - 1]], view); met = {s: iou_matrix(here, v).max(1) >= .4 for s, v in land.items()}; near = z < 400
        print(FR[n - 1], "landed", {s: len(v) for s, v in L.items()}, "| boxes met by", {s: f"{m[near].mean():.0%}" for s, m in met.items()}, "by either", f"{(met['before'] | met['after'])[near].mean():.0%} of {near.sum()} nearer than 400 m")
        free = {s: [x for x in v if x[0] > 2 and x[1] > 2 and x[2] < 3838 and x[3] < 2158 and x[4] >= .6 and all(iou(x[:4], b) < .3 and ios(x[:4], b) < .5 and ios(b, x[:4]) < .6 for b in B[FR[n - 1]] if abs(b[0] - x[0]) < 250)] for s, v in L.items()}
        both = [(a, b) for a in free["before"] for b in free["after"] if iou(a[:4], b[:4]) >= .35]; one = [(s, x) for s in free for x in free[s] if not any(x is a or x is b for a, b in both)]
        out[FR[n - 1]] = {"both": [[round((p + q) / 2, 1) for p, q in zip(a[:4], b[:4])] for a, b in both], "one": [[s, x[:4]] for s, x in one]}
        d = lambda b: distances([b], view)[0]; print("   from both sides", len(both), "of them nearer than 400 m", sum(d(b) < 400 for b in out[FR[n - 1]]["both"]), "| from one side", len(one), "nearer", sum(d(b) < 400 for _, b in out[FR[n - 1]]["one"]))
    json.dump(out, open(HERE / "carry.json", "w")); json.dump({FR[n - 1]: {s: [x for x in r if x] for m, s, r in R if m == n} for n in TARGET}, open(HERE / "landed.json", "w")); print(round(time.time() - t), "s")
