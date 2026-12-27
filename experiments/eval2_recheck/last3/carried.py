"""Contact sheet of the places found by carry.py: yellow corners - the box carried from a neighbour, cyan - boxes that stand there now. First those met from both sides."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent / "opus"), str(HERE.parent), str(HERE.parent / "neon")]
from common2 import *
HERE = Path(__file__).parent; OUT = Path("scratch/last3"); st = review(); C = json.load(open(HERE / "carry.json")); W, H = 190, 140
def corners(a, p, c):
    x0, y0, x1, y1 = p; l = max(4, (x1 - x0) // 5)
    for x, y, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)): cv2.line(a, (x, y), (x + sx * l, y), c, 1); cv2.line(a, (x, y), (x, y + sy * l), c, 1)
def tile(n, b, tag, clean=False):
    s = min(3.4, .5 * W / (b[2] - b[0]), .5 * H / (b[3] - b[1])); cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; M = np.array([[s, 0, W / 2 - s * cx], [0, s, H / 2 - s * cy]], np.float32); a = cv2.warpAffine(img(n), M, (W, H), flags=cv2.INTER_CUBIC, borderValue=(30, 30, 30))
    q = lambda v: [int(round(v[0] * s + M[0, 2])), int(round(v[1] * s + M[1, 2])), int(round(v[2] * s + M[0, 2])), int(round(v[3] * s + M[1, 2]))]
    if not clean:
        for o in st[n]["boxes"]:
            p = q(o["b"])
            if p[2] > 0 and p[3] > 0 and p[0] < W and p[1] < H: cv2.rectangle(a, (p[0], p[1]), (p[2], p[3]), (230, 200, 40), 1)
        corners(a, q(b), (0, 255, 255))
    cv2.rectangle(a, (0, 0), (W - 1, H - 1), (0, 0, 0), 1); cv2.putText(a, tag, (4, H - 5), 0, .38, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(a, tag, (4, H - 5), 0, .38, (255, 255, 255), 1, cv2.LINE_AA); return a
if __name__ == "__main__":
    L, T = [], []
    for n, c in C.items():
        v = view_of("eval2", n)
        for b in c["both"]: L.append({"frame": n, "b": b, "d": float(distances([b], v)[0]), "side": "both"})
        for s, b in c["one"]:
            d = float(distances([b], v)[0])
            if d < 400: L.append({"frame": n, "b": b, "d": d, "side": s})
    L.sort(key=lambda o: (o["side"] != "both", o["frame"], o["b"][0])); json.dump(L, open(HERE / "carried.json", "w"))
    two = [o for o in L if o["side"] == "both"]; T = [t for i, o in enumerate(two) for t in (tile(o["frame"], o["b"], f"{i + 1}", True), tile(o["frame"], o["b"], f"{i + 1} f{o['frame'][3:5]} {o['d']:.0f}m"))]; T1 = [tile(o["frame"], o["b"], f"{i + 1} f{o['frame'][3:5]} {o['d']:.0f}m") for i, o in enumerate(L) if o["side"] != "both"]
    for name, X in (("both", T), ("one", T1)):
        X += [np.zeros((H, W, 3), np.uint8)] * (-len(X) % 10); cv2.imwrite(str(OUT / f"carried_{name}.jpg"), np.vstack([np.hstack(X[r:r + 10]) for r in range(0, len(X), 10)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(len(two), len(L) - len(two))
