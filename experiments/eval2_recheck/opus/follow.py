"""Three standing vehicles the readers have found on a few frames only, carried by the motion of the picture to all the others and checked by likeness."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "neon")]
from standing import everywhere, G
from ruler import *; HERE = Path(__file__).parent
from still_pick import like
KNOWN = {"tractor": [("00012.jpg", [3007., 1107., 3109., 1170.]), ("00016.jpg", [2868., 1214., 2968., 1277.]), ("00025.jpg", [2825., 1675., 2928., 1757.])], "orange bus": [("00007.jpg", [627., 189., 685., 223.]), ("00025.jpg", [338., 700., 394., 726.])]}
out, P = {}, []
for q, kn in KNOWN.items():
    pos = everywhere(kn); out[q] = []
    for f, b in sorted(pos.items()):
        k = min(kn, key=lambda x: abs(int(x[0][:5]) - int(f[:5]))); v, dx, dy = (1.0, 0, 0) if k[0] == f else like(k[0], k[1], f, b); b = [round(b[0] + dx, 1), round(b[1] + dy, 1), round(b[2] + dx, 1), round(b[3] + dy, 1)]
        if b[0] < 0 or b[1] < 0 or b[2] > 3840 or b[3] > 2160: continue
        out[q].append([f, b, round(float(v), 2)]); P.append((f, b, [], f"{q[:3]} f{f[3:5]} {v:.2f}", 200, 1.9, 40))
board(P, HERE / "sheets/follow.jpg", 9); json.dump(out, open(HERE / "follow.json", "w")); print({q: len(v) for q, v in out.items()})
