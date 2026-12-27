from fuse import *
from motion import fields, relative
from sheets import *
import random, pickle
if __name__ == "__main__":
    C = {n: candidates(n, {}) for n in FR}; T = tracks(C); relative(C, fields())
    pickle.dump((C, T), open(S / "old.pkl", "wb"))
    random.seed(1); t = [t for t in T if np.median([C[FR[k - 1]][i]["d"] for k, i in t]) < 400]
    s = random.sample(t, 36); items = [(j + 1, [(FR[k - 1], C[FR[k - 1]][i]["b"]) for k, i in pick(x, C)]) for j, x in enumerate(s)]
    print(sheet(items, S / "try_sheet.jpg"))
    for j, x in enumerate(s): print(j + 1, len(x), "accepted" if any(C[FR[k-1]][i]["acc"] is not None for k, i in x) else "open", "mv", np.round(np.median([C[FR[k-1]][i]["mv"] or 0 for k, i in x]), 1), {a: b[0] for a, b in C[FR[x[0][0]-1]][x[0][1]]["v"].items()})
