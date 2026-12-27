"""Vehicles without a box: every box that stands now is painted over, so what is left on the road has none. Two boxes per frame are secretly left unpainted (hidden.json)."""
import json, random, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent / "opus"), str(HERE.parent), str(HERE.parent / "neon")]
from make import *
HERE = Path(__file__).parent; OUT = Path("scratch/last3"); key = json.load(open(HERE / "key.json")); st = review(); rng = random.SystemRandom()
WIN = {"00017.jpg": ["17_01", "17_04", "17_05"], "00021.jpg": ["21_02", "21_03", "21_04", "21_05"], "00026.jpg": ["26_04", "26_07", "26_11", "26_14", "26_15", "26_17", "26_02"]}
if __name__ == "__main__":
    if (HERE / "hidden.json").exists(): raise SystemExit("already drawn")
    hidden = {}; P = []
    for n, names in WIN.items():
        B = [b["b"] for b in st[n]["boxes"]]; z = distances(B, view_of("eval2", n)); numbered = [v for v in key[n]["boxes"].values()]; near = [b for b, d in zip(B, z) if d < 400 and any(iou(b, v) > .9 for v in numbered)]
        cores = [key[f"f{w}.jpg"]["core"] for w in names]; inside = lambda b: any(r[0] + 10 < c_(b)[0] < r[2] - 10 and r[1] + 10 < c_(b)[1] < r[3] - 10 for r in cores)
        alone = [b for b in near if all(b is o or ios(b, o) < .15 for o in B)]; hidden[n] = rng.sample([b for b in alone if inside(b)], 1) + rng.sample(alone, 1); a = img(n).copy()
        for b in B:
            if b in hidden[n]: continue
            m = .06 * w_(b); cv2.rectangle(a, (int(b[0] - m), int(b[1] - m)), (int(b[2] + m), int(b[3] + m)), (150, 40, 150), -1)
        o = cv2.resize(a, (1920, 1080), interpolation=cv2.INTER_AREA)
        for s in range(200, 3840, 200): cv2.line(o, (s // 2, 0), (s // 2, 7), (255, 255, 255), 1); cv2.putText(o, str(s), (s // 2 - 12, 18), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(o, str(s), (s // 2 - 12, 18), 0, .36, (255, 255, 255), 1, cv2.LINE_AA)
        for s in range(200, 2160, 200): cv2.line(o, (0, s // 2), (7, s // 2), (255, 255, 255), 1); cv2.putText(o, str(s), (9, s // 2 + 4), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(o, str(s), (9, s // 2 + 4), 0, .36, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT / f"blank_{n[3:5]}.jpg"), o, [cv2.IMWRITE_JPEG_QUALITY, 90])
        for w, r in zip(names, cores):
            x0, y0, x1, y1 = [int(v) for v in r]; x1, y1 = min(x1, 3840), min(y1, 2160); k = 980 / (x1 - x0); c = cv2.resize(a[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
            for s in range(x0 // 50 * 50 + 50, x1, 50): p = int((s - x0) * k); cv2.line(c, (p, 0), (p, 7), (255, 255, 255), 1); cv2.putText(c, str(s), (p - 14, 18), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(c, str(s), (p - 14, 18), 0, .36, (255, 255, 255), 1, cv2.LINE_AA)
            for s in range(y0 // 50 * 50 + 50, y1, 50): p = int((s - y0) * k); cv2.line(c, (0, p), (7, p), (255, 255, 255), 1); cv2.putText(c, str(s), (9, p + 4), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(c, str(s), (9, p + 4), 0, .36, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(c, w, (12, c.shape[0] - 8), 0, .45, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(c, w, (12, c.shape[0] - 8), 0, .45, (255, 255, 255), 1, cv2.LINE_AA); P.append(c)
    for j in range(0, len(P), 2):
        Q = P[j:j + 2]; h = max(p.shape[0] for p in Q); Q = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 6, cv2.BORDER_CONSTANT) for p in Q]; cv2.imwrite(str(OUT / f"blank_w{j // 2}.jpg"), np.hstack(Q), [cv2.IMWRITE_JPEG_QUALITY, 90])
    json.dump(hidden, open(HERE / "hidden.json", "w")); print("pictures", len(P), "sheets", (len(P) + 1) // 2)
