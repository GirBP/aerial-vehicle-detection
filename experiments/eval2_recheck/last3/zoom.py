"""Zoom into places of the pictures: zoom.py <out> <picture>:<x0>,<y0>,<x1>,<y1> ... (coordinates of the clean half). Clean on the left, boxes on the right, rulers in pixels
of the frame. Numbers are those of the picture; other boxes (read before, or beyond 400 m) are grey. Prints nothing about the planted errors."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent / "opus"), str(HERE.parent), str(HERE.parent / "neon")]
from make import *
HERE = Path(__file__).parent; OUT = Path("scratch/last3"); key = json.load(open(HERE / "key.json")); st = review(); import os; HALF = int(os.environ.get("HALF", 980)); TALL = int(os.environ.get("TALL", 700))
def tile(spec):
    f, r = spec.split(":"); f = f"f{f}.jpg" if not f.endswith(".jpg") else f; x0, y0, x1, y1 = map(float, r.split(",")); X, Y, k = key[f]["geo"]; n = key[f]["frame"]; x0, y0, x1, y1 = int(max(0, x0 / k + X)), int(max(0, y0 / k + Y)), int(min(3840, x1 / k + X)), int(min(2160, y1 / k + Y))
    s = min(HALF / (x1 - x0), TALL / (y1 - y0)); a = cv2.resize(img(n)[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); b = a.copy(); shown = {i: v for i, v in key[n]["boxes"].items()}; gone = [e.get("at") for e in key[n]["planted"]]
    q = lambda v: [int(round((p - o) * s)) for p, o in zip(v, (x0, y0, x0, y0))]
    B = [o["b"] for o in st[n]["boxes"]]; z = distances(B, view_of("eval2", n)); import read3
    for v, d in zip(B, z):
        if d >= 400 or read3.was(n, v): p = q(v); cv2.rectangle(b, (p[0], p[1]), (p[2], p[3]), (190, 190, 190), 1)
    for i, v in shown.items():
        p = q(v)
        if p[2] <= 0 or p[3] <= 0 or p[0] >= a.shape[1] or p[1] >= a.shape[0]: continue
        c = COL[int(i) % 6]; cv2.rectangle(b, (p[0], p[1]), (p[2], p[3]), c, 2); o = (max(0, p[0] + 2), max(14, p[1] + 14)); cv2.putText(b, i, o, 0, .5, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(b, i, o, 0, .5, c, 1, cv2.LINE_AA)
    step = next(t for t in (10, 20, 50, 100, 200) if t * s >= 55)
    for h in (a, b):
        for v in range(x0 // step * step + step, x1, step): p = int((v - x0) * s); cv2.line(h, (p, 0), (p, 6), (255, 255, 255), 1); cv2.putText(h, str(v), (p - 12, 18), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(h, str(v), (p - 12, 18), 0, .36, (255, 255, 255), 1, cv2.LINE_AA)
        for v in range(y0 // step * step + step, y1, step): p = int((v - y0) * s); cv2.line(h, (0, p), (6, p), (255, 255, 255), 1); cv2.putText(h, str(v), (8, p + 4), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(h, str(v), (8, p + 4), 0, .36, (255, 255, 255), 1, cv2.LINE_AA)
    t = np.hstack([a, np.zeros((a.shape[0], 6, 3), np.uint8), b]); t = cv2.copyMakeBorder(t, 0, 0, 0, max(0, 2 * HALF + 6 - t.shape[1]), cv2.BORDER_CONSTANT); cv2.putText(t, spec, (12, t.shape[0] - 8), 0, .45, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(t, spec, (12, t.shape[0] - 8), 0, .45, (255, 255, 255), 1, cv2.LINE_AA); return t
if __name__ == "__main__":
    T = [tile(s) for s in sys.argv[2:]]; rows = []; per = 980 // HALF
    for r in range(0, len(T), per):
        Q = T[r:r + per]; h = max(t.shape[0] for t in Q); Q = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 8, cv2.BORDER_CONSTANT) for t in Q]; Q += [np.zeros((h, Q[0].shape[1], 3), np.uint8)] * (per - len(Q)); t = np.hstack(Q); rows += [t, np.zeros((6, t.shape[1], 3), np.uint8)]
    p = OUT / f"{sys.argv[1]}.jpg"; cv2.imwrite(str(p), np.vstack(rows[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 90]); print(p, np.vstack(rows[:-1]).shape)
