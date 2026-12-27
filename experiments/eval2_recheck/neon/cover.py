"""Windows over the doubtful places of eval2: boxes nearer than 400 m that at most two model families have seen. A window holds at most 30 known vehicles
and is enlarged to 1920 pixels in width."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
SIZES = [(800, 500), (640, 400), (520, 325), (400, 250), (320, 200), (256, 160), (208, 130)]; MOST = 30
def centre(b): return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
def plan():
    R = load_json(ROOT / "data/review/recheck/eval2.json"); st = review(); out = []
    for n, bs in R["frames"].items():
        now = {tuple(round(v, 1) for v in b["b"]) for b in st[n]["boxes"]}; bs = [b for b in bs if tuple(round(v, 1) for v in b["b"]) in now]; d = distances([b["b"] for b in bs], view_of("eval2", n))
        P = [centre(b["b"]) for b, z in zip(bs, d) if z < 400 and len(b["voices"]) <= 2]; C = np.array([centre(b["b"]) for b in st[n]["boxes"]]); left = list(P)
        inside = lambda x, y, w, h: int(((C[:, 0] >= x) & (C[:, 0] < x + w) & (C[:, 1] >= y) & (C[:, 1] < y + h)).sum())
        while left:
            best = None
            for w, h in SIZES:
                for a0, b0 in left:
                    for x in (a0 - 20, a0 - w / 2, a0 - w + 20):
                        for y in (b0 - 15, b0 - h / 2, b0 - h + 15):
                            x_, y_ = min(max(0, x), 3840 - w), min(max(0, y), 2160 - h); k = inside(x_, y_, w, h)
                            if k > MOST and (w, h) != SIZES[-1]: continue
                            c = sum(x_ <= a < x_ + w and y_ <= b < y_ + h for a, b in left)
                            if c and (best is None or (c, -k) > best[0]): best = ((c, -k), x_, y_, w, h, k)
            (c, _), x, y, w, h, k = best; out.append({"frame": n, "core": [x, y, x + w, y + h], "known": k, "doubtful": c}); left = [(a, b) for a, b in left if not (x <= a < x + w and y <= b < y + h)]
    return out
if __name__ == "__main__":
    W = plan(); json.dump(W, open(HERE / "cover.json", "w")); import collections
    print("windows", len(W), "known vehicles", sum(o["known"] for o in W), "doubtful", sum(o["doubtful"] for o in W)); print(collections.Counter(int(o["core"][2] - o["core"][0]) for o in W))
    s = sorted((o["doubtful"] for o in W), reverse=True); print("windows with 1 doubtful:", s.count(1), "with 2:", s.count(2), "per frame", list(collections.Counter(o["frame"] for o in W).values()))
