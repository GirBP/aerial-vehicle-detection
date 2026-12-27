import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from ruler import *
def strip(name, pos, side, frames, size=300, cols=6):
    out, _, _ = clean(load_json(HERE / "merged.json")); k = sorted(pos); P = []
    for f in frames:
        x, y = np.interp(f, k, [pos[i][0] for i in k]), np.interp(f, k, [pos[i][1] for i in k]); n = f"{f:05d}.jpg"; b = [x - 1, y - 1, x + 1, y + 1]
        P.append(picture(n, b, [o["b"] for o in out[n] if abs((o["b"][0] + o["b"][2]) / 2 - x) < side and abs((o["b"][1] + o["b"][3]) / 2 - y) < side], f"f{f:02d}", size, 1, side))
    P += [np.full_like(P[0], 24)] * (-len(P) % cols); cv2.imwrite(str(HERE / f"sheets/{name}.jpg"), np.vstack([np.hstack(P[r:r + cols]) for r in range(0, len(P), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
if __name__ == "__main__":
    strip("lorry_a", {1: (2650, 345), 2: (2640, 345), 5: (2624, 357), 9: (2570, 356), 11: (2536, 352), 12: (2514, 347), 15: (2452, 398), 20: (2370, 666), 23: (2465, 820), 26: (2585, 990), 28: (2660, 1100)}, 120, range(1, 29), 270, 7)
    strip("lorry_b", {17: (2420, 640), 19: (2398, 725), 25: (2559, 1037), 26: (2598, 1092), 28: (2687, 1210)}, 120, range(16, 29), 270, 7)
