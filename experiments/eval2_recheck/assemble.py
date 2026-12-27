"""New tracks + my verdicts -> what is settled, what is still to be looked at."""
from common2 import *
import pickle, collections
def load():
    C, T, A = pickle.load(open(S / "tracks.pkl", "rb")); J = {}
    for d in json.loads((S / "verdicts.json").read_text()):
        for f, b in d["boxes"]:
            L = J.setdefault(f, [])
            if d["list"].startswith("fix") and L:        # a later look at the very same box replaces the earlier answer
                m = iou_matrix(np.array([b], float), np.array([x[0] for x in L], float))[0]; J[f] = L = [x for x, v in zip(L, m) if v < .8]
            L.append((b, d["v"], f"{d['list']}{d['num']}"))
    return C, T, A, J
def judge(C, T, J):
    """o["me"]: my verdict on the candidate itself (a judged box with IoU >= 0.5), else the majority of its track in brackets."""
    for n, B in C.items():
        if n not in J or not B: continue
        m = iou_matrix(np.array([o["b"] for o in B], float), np.array([j[0] for j in J[n]], float))
        for o, r in zip(B, m):
            j = int(r.argmax()); o["me"], o["ref"] = (J[n][j][1], J[n][j][2]) if r[j] >= .5 else (None, None)
    out = []
    for t in T:
        v = collections.Counter(C[FR[k - 1]][i].get("me") for k, i in t); known = {a: c for a, c in v.items() if a}
        out.append(max(known, key=known.get) if known and sum(known.values()) >= .34 * len(t) else None)
    return out
if __name__ == "__main__":
    C, T, A, J = load(); V = judge(C, T, J)
    print("tracks", len(T), "judged", collections.Counter(V))
    left = [i for i, v in enumerate(V) if v is None and A[i]["d"] < 460]; print("still to look at (< 460 m):", collections.Counter((A[i]["kind"]) for i in left), "boxes", sum(len(T[i]) for i in left if A[i]["kind"] != "none"))
