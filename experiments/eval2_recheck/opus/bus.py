"""The second black bus stands behind the first one: its visible part keeps one place beside it."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "neon")]
from ruler import *; HERE = Path(__file__).parent
from merge import iou
pos = {1: (2835, 1630), 2: (2830, 1628), 4: (2805, 1635), 6: (2755, 1637), 9: (2665, 1632), 10: (2635, 1630), 11: (2598, 1627), 13: (2508, 1620), 18: (2290, 1838), 19: (2246, 1890), 20: (2214, 1945), 22: (2218, 2050), 23: (2240, 2110)}; k = sorted(pos); st = review(); out = {}; P = []
for f in range(1, 25):
    x, y = np.interp(f, k, [pos[i][0] for i in k]), np.interp(f, k, [pos[i][1] for i in k]); n = f"{f:05d}.jpg"; near = [b["b"] for b in st[n]["boxes"] if abs((b["b"][0] + b["b"][2]) / 2 - x) < 70 and abs((b["b"][1] + b["b"][3]) / 2 - y) < 45 and b["b"][2] - b["b"][0] > 100]
    front = min(near, key=lambda b: abs((b[0] + b[2]) / 2 - x)) if near else None
    if front:
        b = [front[0] + 35, front[1] - 12, front[2] + 50, front[3] - 20]; twin = [o for o in near if o != front and iou(o, b) >= .4]; out[n] = None if twin else [round(float(min(v, m)), 1) for v, m in zip(b, (3840, 2160, 3840, 2160))]
    P.append((n, out.get(n) or [x - 1, y - 1, x + 1, y + 1], [o["b"] for o in st[n]["boxes"] if abs(o["b"][0] - x) < 260 and abs(o["b"][1] - y) < 200], f"f{f:02d}{'' if front else ' -'}{' has' if front and not out.get(n) else ''}", 300, 1.6, 290))
board(P, HERE / "sheets/bus.jpg", 6); json.dump(out, open(HERE / "bus.json", "w")); print({n[3:5]: b for n, b in out.items()})
