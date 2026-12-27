"""The two lorries (white body, yellow cab): outline by colour in every frame, drawn for a check."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from ruler import *
A = {1: (2650, 345), 2: (2640, 345), 5: (2624, 357), 9: (2570, 356), 11: (2536, 352), 12: (2514, 347), 15: (2452, 398), 20: (2370, 666), 23: (2465, 820), 26: (2585, 990), 28: (2660, 1100)}; B = {17: (2437, 620), 18: (2415, 668), 19: (2398, 725), 20: (2392, 775), 21: (2394, 830), 25: (2559, 1037), 26: (2598, 1092), 28: (2687, 1210)}
def biggest(mask, want=None):
    k, lab, s, c = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8); best = None
    for i in range(1, k):
        if s[i, 4] >= 25 and (want is None or want(s[i])) and (best is None or s[i, 4] > s[best, 4]): best = i
    return None if best is None else [int(v) for v in (s[best, 0], s[best, 1], s[best, 0] + s[best, 2], s[best, 1] + s[best, 3])]
def outline(f, pos, r=48):
    k = sorted(pos); x, y = np.interp(f, k, [pos[i][0] for i in k]), np.interp(f, k, [pos[i][1] for i in k]); x0, y0 = int(x - r), int(y - r); c = cv2.GaussianBlur(img(f"{f:05d}.jpg")[y0:y0 + 2 * r, x0:x0 + 2 * r], (3, 3), 0); h = cv2.cvtColor(c, cv2.COLOR_BGR2HSV); H, S_, V_ = [h[..., i].astype(int) for i in range(3)]
    cab = biggest((H >= 8) & (H <= 26) & (S_ > 75) & (V_ > 125), lambda s: s[2] >= 10)
    if not cab: return None
    body = biggest((S_ < 40) & (V_ > 205), lambda s: s[1] + s[3] <= cab[1] + 12 and s[1] + s[3] >= cab[1] - 16 and abs(s[0] + s[2] / 2 - (cab[0] + cab[2]) / 2) < 16 and s[2] >= 12 and s[3] >= 8)
    b = [min(cab[0], body[0]), body[1], max(cab[2], body[2]), cab[3]] if body else None
    return [b[0] + x0 - 1, b[1] + y0 - 1, b[2] + x0 + 1, b[3] + y0 + 3] if b else None
if __name__ == "__main__":
    res = {}; P = []
    for name, pos, fr in (("A", A, range(1, 29)), ("B", B, range(17, 29))):
        for f in fr:
            b = outline(f, pos); res[f"{name}{f:02d}"] = b; k = sorted(pos); x, y = np.interp(f, k, [pos[i][0] for i in k]), np.interp(f, k, [pos[i][1] for i in k]); P.append(picture(f"{f:05d}.jpg", b or [x - 1, y - 1, x + 1, y + 1], [], f"{name}{f:02d}", 236, 1.0, 84))
    json.dump(res, open(HERE / "lorry.json", "w")); cols = 8; P += [np.full_like(P[0], 24)] * (-len(P) % cols); cv2.imwrite(str(HERE / "sheets/lorry_fit.jpg"), np.vstack([np.hstack(P[r:r + cols]) for r in range(0, len(P), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 90]); print({k: v and [v[2] - v[0], v[3] - v[1]] for k, v in res.items()})
