"""The check of carry.py on every frame that has two neighbours: how many places nearer than 400 m have a vehicle on both neighbours and no box here."""
import json, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent / "opus"), str(HERE.parent), str(HERE.parent / "neon")]
from common2 import *
from merge import iou, ios
from flow import FIRST, STEP, follow
HERE = Path(__file__).parent
if __name__ == "__main__":
    t = time.time(); st = review(); B = {n: [b["b"] for b in st[n]["boxes"]] for n in FR}; cap = cv2.VideoCapture(str(ROOT / "data/videos/eval2.mp4")); cv2.setNumThreads(1); room = threading.Semaphore(4); F, G = {}, {}
    def work(k, g):
        try: F[k] = (follow(g, B[FR[k - 1]]), follow(g[::-1], B[FR[k]]))
        finally: room.release()
    i = 0
    with ThreadPoolExecutor(4) as ex:
        for k in range(1, 28):
            room.acquire(); need = [FIRST + STEP * (k - 1) + 2 * j for j in range(16)]; g = [G[need[0]]] if need[0] in G else []
            while i <= need[-1]:
                if i in need: ok, f = cap.read(); g.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
                else: cap.grab()
                i += 1
            G = {need[-1]: g[-1]}; assert len(g) == 16; ex.submit(work, k, g)
    out, tot = {}, {"near": 0, "far": 0}
    for k in range(2, 28):
        n = FR[k - 1]; here = B[n]; v = view_of("eval2", n); L = {"before": [x for x in F[k - 1][0] if x], "after": [x for x in F[k][1] if x]}
        free = {s: [x for x in X if x[0] > 2 and x[1] > 2 and x[2] < 3838 and x[3] < 2158 and x[4] >= .6 and all(iou(x[:4], b) < .3 and ios(x[:4], b) < .5 and ios(b, x[:4]) < .6 for b in here if abs(b[0] - x[0]) < 250)] for s, X in L.items()}
        both = [[round((p + q) / 2, 1) for p, q in zip(a[:4], b[:4])] for a in free["before"] for b in free["after"] if iou(a[:4], b[:4]) >= .35]; z = distances(both, v) if both else np.array([]); near = int((z < 400).sum()); out[n] = both; tot["near"] += near; tot["far"] += len(both) - near; print(n[3:5], near, len(both) - near, end=" | ")
    json.dump(out, open(HERE / "carry_all.json", "w")); print("\n", tot, round(time.time() - t), "s")
