"""Doubted boxes (yellow) and places without a box (cyan), with the other boxes in green and rulers in pixels of the frame."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "neon")]
from ruler import *; HERE = Path(__file__).parent
def boards(L, name, per=20, cols=5, size=370):
    st = review(); (HERE / "sheets").mkdir(exist_ok=True); P = []
    for o in L:
        b, n = o["b"], o["frame"]; P.append(picture(n, b, [x["b"] for x in st[n]["boxes"] if max(abs(p - q) for p, q in zip(x["b"], b)) > .06 and abs(x["b"][0] - b[0]) < 260 and abs(x["b"][1] - b[1]) < 260], o["tag"], size, 3.2, 70))
    F = []
    for k in range(0, len(P), per):
        Q = P[k:k + per]; Q += [np.full_like(P[0], 24)] * (-len(Q) % cols); f = HERE / f"sheets/{name}_{k // per}.jpg"; cv2.imwrite(str(f), np.vstack([np.hstack(Q[r:r + cols]) for r in range(0, len(Q), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 90]); F.append(f.name)
    return F
def tagged(readers):
    """Stable names: reader, d(oubt) or g(ap), number; the list of a reader that has finished does not change."""
    D = json.load(open(HERE / "said.json")); todo = [f"{k:05d}.jpg" for k in range(2, 29)]; g = {n: i % 9 + 1 for i, n in enumerate(todo)}; L = []; c = {}
    for kind, X in (("d", D["real"]), ("g", D["gaps"])):
        for x in X:
            r = g[x["frame"]]
            if r not in readers: continue
            c[(r, kind)] = c.get((r, kind), 0) + 1; L.append({**x, "id": f"{r}{kind}{c[(r, kind)]}", "tag": f"{r}{kind}{c[(r, kind)]} {'/'.join(sorted(set(x['why']))) if kind == 'd' else 'miss'} f{x['frame'][3:5]}"})
    return L
if __name__ == "__main__":
    L = tagged([int(x) for x in sys.argv[2:]]); json.dump(L, open(HERE / f"{sys.argv[1]}.json", "w")); print(len(L), boards(L, sys.argv[1]))
