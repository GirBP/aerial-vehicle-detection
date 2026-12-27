from sheets import *
import pickle, sys
C, T, A = pickle.load(open(S / "tracks.pkl", "rb")); name, per, size = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
D = json.loads((S / "verdicts.json").read_text()); seen = {}
for d in D:
    for f, b in d["boxes"]: seen.setdefault(f, []).append(b)
def known(t):
    """Is most of the track already judged?"""
    m = [bool(seen.get(FR[k - 1])) and iou_matrix(np.array([C[FR[k - 1]][i]["b"]], float), np.array(seen[FR[k - 1]], float)).max() > .5 for k, i in t]
    return np.mean(m) >= .5
want = [i for i, a in enumerate(A) if a["kind"] == "weak" and a["d"] < 460 and (a["haiku"] > .9 or a["fam"] >= 1.5 or a["acc"]) and not known(T[i])]
want.sort(key=lambda i: (round(A[i]["d"] / 40), T[i][0])); reg = {j + 1: [[FR[k - 1], C[FR[k - 1]][q]["b"]] for k, q in T[i]] for j, i in enumerate(want)}
(S / f"{name}.json").write_text(json.dumps(reg)); n = 0
two = lambda t: (lambda s: s if len(s) <= 2 else [s[len(s) // 6], s[-1 - len(s) // 6]])(sorted(t))
for s in range(0, len(want), per):
    n += 1; sheet([(j + 1, [(FR[k - 1], C[FR[k - 1]][q]["b"]) for k, q in two(T[want[j]])]) for j in range(s, min(len(want), s + per))], S / f"{name}_{n:02}.jpg", 1548, 2, size)
print(len(want), "tracks,", sum(len(T[i]) for i in want), "boxes, accepted among them", sum(A[i]["acc"] for i in want), "on", n, "sheets; single frame", sum(len(T[i]) == 1 for i in want))
