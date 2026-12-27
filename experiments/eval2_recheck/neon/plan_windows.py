"""Windows of a few frames for Neon to place boxes itself. A window is halved while more than 34 vehicles are known in it, so that dense traffic is
shown larger. Only windows with vehicles nearer than 400 m, or with none known at all, are asked about; the horizon beyond 400 m does not count."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
FRAMES_ASKED = [f"{i:05d}.jpg" for i in (4, 11, 18, 25)]; M = 40
def split(x, y, w, h, c):
    n = int(((c[:, 0] >= x) & (c[:, 0] < x + w) & (c[:, 1] >= y) & (c[:, 1] < y + h)).sum())
    if n <= 34 or w * h <= 400 * 250: return [(x, y, w, h, n)]
    if w >= 1.6 * h: return split(x, y, w / 2, h, c) + split(x + w / 2, y, w / 2, h, c)
    return split(x, y, w, h / 2, c) + split(x, y + h / 2, w, h / 2, c)
st = review(); out = []
for n in FRAMES_ASKED:
    B = np.array([b["b"] for b in st[n]["boxes"]], float); v = view_of("eval2", n); d = np.array(distances(B.tolist(), v)); c = np.c_[(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2]
    top = np.percentile(c[d < 400][:, 1], 1)      # above this line there are practically no vehicles nearer than 400 m
    for j in range(3):
        for i in range(3):
            for x, y, w, h, k in split(i * 1280, j * 720, 1280, 720, c):
                near = int(((c[:, 0] >= x) & (c[:, 0] < x + w) & (c[:, 1] >= y) & (c[:, 1] < y + h) & (d < 400)).sum())
                if near or (k == 0 and y + h > top): out.append({"frame": n, "core": [x, y, x + w, y + h], "known": k, "near": near})
json.dump(out, open(HERE / "windows_eval2.json", "w"))
if __name__ == "__main__":
    print("windows", len(out), "known vehicles", sum(o["known"] for o in out), "near", sum(o["near"] for o in out)); import collections
    print(collections.Counter((o["frame"], o["core"][2] - o["core"][0]) for o in out)); print("most in one", max(o["known"] for o in out))
