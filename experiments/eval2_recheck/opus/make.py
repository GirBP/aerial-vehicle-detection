"""Pictures for the Opus readers: every place of the unconfirmed frames of eval2 that holds vehicles nearer than 400 m, twice side by side: clean and with
numbered boxes. Four errors per frame are planted in the pictures only (a box left out, two boxes merged, a box shifted, a box on nothing); the key stays here."""
import json, random, shutil, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "neon")]
from common2 import *
from merge import iou, ios
OUT = Path("scratch/opus_look"); AGENTS = 9; PW = 1000
COL = [(80, 255, 80), (0, 220, 255), (255, 170, 60), (255, 90, 255), (90, 160, 255), (255, 255, 90)]
w_ = lambda b: b[2] - b[0]; h_ = lambda b: b[3] - b[1]; c_ = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
SIZES = [(960, 600), (800, 500), (640, 400), (520, 325), (400, 250), (320, 200), (256, 160)]; MOST = 28
def cover(B):
    """Few windows that together hold every box: at most 28 in one, large windows only where the vehicles are large."""
    C = np.array([c_(b) for b in B]); W = np.array([w_(b) for b in B]); left = np.ones(len(B), bool); out = []
    while left.any():
        i = int(np.argmin(np.where(left, C[:, 0] + .4 * C[:, 1], 1e9))); best = None      # always from the edge of what is left
        for w, h in SIZES:
            for dx in (12, w * .2, w * .4):
                for dy in (h * .1, h * .3, h * .5, h * .7, h * .9):
                    x, y = float(np.clip(C[i, 0] - dx, 0, 3840 - w)), float(np.clip(C[i, 1] - dy, 0, 2160 - h)); I = (C[:, 0] >= x) & (C[:, 0] < x + w) & (C[:, 1] >= y) & (C[:, 1] < y + h)
                    if (I.sum() > MOST and w > 256) or (w > 256 and np.percentile(W[I], 20) * PW / w < 36): continue
                    if best is None or (I & left).sum() > best[0]: best = ((I & left).sum(), (x, y, x + w, y + h), I)
        out.append(best[1]); left &= ~best[2]
    return out
def plant(n, near, every, rng):
    """[(kind, what the picture gets instead)], and the numbers of the real boxes that are taken out."""
    out, used = [], set(); free = lambda i: i not in used and all(iou(near[i], b) < .2 for j, b in enumerate(near) if j != i and abs(near[j][0] - near[i][0]) < 200)
    i = rng.choice([i for i in range(len(near)) if free(i)]); used.add(i); out.append({"kind": "missing", "at": near[i], "gone": [i]})
    P = [(i, j) for i in range(len(near)) for j in range(i + 1, len(near)) if i not in used and j not in used and abs(c_(near[i])[0] - c_(near[j])[0]) < 1.4 * w_(near[i]) and abs(c_(near[i])[1] - c_(near[j])[1]) < 1.6 * h_(near[i]) and .5 < w_(near[i]) / w_(near[j]) < 2 and iou(near[i], near[j]) < .25]
    i, j = rng.choice(P); a, b = near[i], near[j]; used |= {i, j}; out.append({"kind": "several", "box": [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])], "gone": [i, j]})
    while True:
        i = rng.choice([i for i in range(len(near)) if free(i)]); b = near[i]; s = rng.choice((-1, 1)); t = rng.choice((-1, 1)); q = [b[0] + s * .58 * w_(b), b[1] + t * .3 * h_(b), b[2] + s * .58 * w_(b), b[3] + t * .3 * h_(b)]
        if q[0] > 0 and q[2] < 3840 and q[1] > 0 and q[3] < 2160 and all(iou(q, x) < .25 for k, x in enumerate(near) if k != i): used.add(i); out.append({"kind": "shifted", "box": q, "gone": [i], "true": b}); break
    while True:
        b = rng.choice(near); x, y = c_(b)[0] + rng.uniform(-160, 160), c_(b)[1] + rng.uniform(-110, 110); q = [x - w_(b) / 2, y - h_(b) / 2, x + w_(b) / 2, y + h_(b) / 2]
        if q[0] > 2 and q[2] < 3838 and q[1] > 2 and q[3] < 2158 and all(q[2] + 6 < e[0] or q[0] - 6 > e[2] or q[3] + 5 < e[1] or q[1] - 5 > e[3] for e in every): out.append({"kind": "empty", "box": q, "gone": []}); break
    return out, used
def picture(n, r, near, far, path):
    x0, y0, x1, y1 = r; m = .05 * (x1 - x0); X0, Y0, X1, Y1 = int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(3840, x1 + m)), int(min(2160, y1 + m)); k = PW / (X1 - X0); a = cv2.resize(img(n)[Y0:Y1, X0:X1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); b = a.copy(); H = a.shape[0]
    q = lambda v: [int(round((p - o) * k)) for p, o in zip(v, (X0, Y0, X0, Y0))]
    for v in far:
        p = q(v)
        if p[2] > 0 and p[3] > 0 and p[0] < PW and p[1] < H: cv2.rectangle(b, (p[0], p[1]), (p[2], p[3]), (165, 165, 165), 1)
    for t, v in near:
        p = q(v)
        if p[2] <= 0 or p[3] <= 0 or p[0] >= PW or p[1] >= H: continue
        c = COL[t % 6]; cv2.rectangle(b, (p[0], p[1]), (p[2], p[3]), c, 1); o = (max(0, min(PW - 26, p[0])), p[1] - 3 if p[1] > 14 else p[3] + 12); cv2.putText(b, str(t), o, 0, .43, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(b, str(t), o, 0, .43, c, 1, cv2.LINE_AA)
    for s in range(100, PW, 100): cv2.line(a, (s, 0), (s, 7), (255, 255, 255), 1); cv2.putText(a, str(s), (s - 11, 19), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(a, str(s), (s - 11, 19), 0, .36, (255, 255, 255), 1, cv2.LINE_AA)
    for s in range(100, H, 100): cv2.line(a, (0, s), (7, s), (255, 255, 255), 1); cv2.putText(a, str(s), (9, s + 4), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(a, str(s), (9, s + 4), 0, .36, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.hstack([a, np.zeros((H, 8, 3), np.uint8), b]), [cv2.IMWRITE_JPEG_QUALITY, 88]); return [X0, Y0, k]
if __name__ == "__main__":
    st = review(); rng = random.Random(2027); shutil.rmtree(OUT, ignore_errors=True); key = {}; todo = [n for n in FR if not st[n]["reviewed"]]; groups = [todo[i::AGENTS] for i in range(AGENTS)]; tot = 0
    for g, names in enumerate(groups):
        d = OUT / f"reader_{g + 1}"; d.mkdir(parents=True); k = 0
        for n in names:
            B = [b["b"] for b in st[n]["boxes"]]; z = distances(B, view_of("eval2", n)); near = [b for b, v in zip(B, z) if v < 400]; far = [b for b, v in zip(B, z) if v >= 400]; bad, used = plant(n, near, B, rng)
            show = [(b, None) for i, b in enumerate(near) if i not in used] + [(e["box"], e["kind"]) for e in bad if "box" in e]; rng.shuffle(show); numbered = [(i + 1, b) for i, (b, _) in enumerate(show)]
            a = cv2.resize(img(n), (2000, 1125), interpolation=cv2.INTER_AREA); s_ = 2000 / 3840
            for q in [b for b, _ in show] + [b for b, v in zip(B, z) if v >= 400]: cv2.rectangle(a, (int(q[0] * s_), int(q[1] * s_)), (int(q[2] * s_), int(q[3] * s_)), (255, 90, 255), 1)
            cv2.imwrite(str(d / f"full_{n[3:5]}.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 88]); key[f"{g + 1}/full_{n[3:5]}.jpg"] = {"frame": n, "geo": [0, 0, s_]}
            for r in cover([b for b, _ in show] + [e["at"] for e in bad if "at" in e]):
                k += 1; f = f"w{k:02d}.jpg"; geo = picture(n, r, numbered, far, d / f); key[f"{g + 1}/{f}"] = {"frame": n, "core": r, "geo": geo}
            key[f"{g + 1}/{n}"] = {"boxes": {i: b for i, b in numbered}, "planted": [{**e, "n": next((i for i, b in numbered if b == e.get("box")), None)} for e in bad]}
        tot += k; print("reader", g + 1, [n[3:5] for n in names], "pictures", k)
    json.dump(key, open(HERE / "key.json", "w")); print("pictures", tot, "planted", sum(len(v["planted"]) for v in key.values() if "planted" in v))
