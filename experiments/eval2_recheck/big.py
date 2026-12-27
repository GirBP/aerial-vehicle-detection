"""Boxes that are much larger than their neighbours: trucks or two cars in one box? One picture per track, from the frame where the excess is greatest."""
from final import *
from sheets import sheet
import collections
def excess(F):
    out = {}
    for n in FR:
        B = np.array([q["b"] for q in F[n]], float); a = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]); c = np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1)
        for i, q in enumerate(F[n]):
            d = np.hypot(c[:, 0] - c[i, 0], 2.5 * (c[:, 1] - c[i, 1])); near = np.argsort(d)[1:13]; near = near[d[near] < 420]
            q["big"] = float(a[i] / np.median(a[near])) if len(near) >= 4 else 1.0; out.setdefault(q["t"], []).append((q["big"], n, q["b"], q["how"], q["d"]))
    return out
if __name__ == "__main__":
    F = pickle.load(open(S / "final.pkl", "rb")); E = excess(F); lim = float(sys.argv[2])
    want = [(t, max(v)) for t, v in E.items() if np.median([x[0] for x in v]) > lim and np.median([x[4] for x in v]) < 460]; want.sort(key=lambda x: (x[1][1], x[1][2][1]))
    # all boxes of the track, so that a verdict covers every frame
    (S / f"{sys.argv[1]}.json").write_text(json.dumps({i + 1: [[n, b] for _, n, b, _, _ in E[t]] for i, (t, _) in enumerate(want)})); per = 140
    for s in range(0, len(want), per): sheet([(s + j + 1, [(m[1], m[2])]) for j, (t, m) in enumerate(want[s:s + per])], S / f"{sys.argv[1]}_{s // per + 1:02}.jpg", 1548, 1, 116)
    print("tracks", len(E), "much larger than the neighbours:", len(want), "boxes", sum(len(E[t]) for t, _ in want))
