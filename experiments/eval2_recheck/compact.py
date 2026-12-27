"""One picture per track, many on a sheet: for the crowd of weak candidates. compact.py <name> <per> <size> <condition>"""
from assemble import *
from sheets import sheet
from fuse import fams, nfam
if __name__ == "__main__":
    name, per, size, cond = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    C, T, A, J = load(); V = judge(C, T, J); want = []
    for i, t in enumerate(T):
        if V[i] is not None or A[i]["d"] >= 460: continue
        a = A[i]; m = [C[FR[k - 1]][q] for k, q in t]; f = [fams(o["v"]) for o in m]; rt, yo, ow, ha = (max(x[z] for x in f) for z in ("rtdetr", "yolo", "owl", "haiku")); mv = a["mv"] or 0; fam = max(nfam(o["v"]) for o in m)
        if eval(cond): want.append(i)
    want.sort(key=lambda i: (round(A[i]["d"] / 50), T[i][0])); (S / f"{name}.json").write_text(json.dumps({j + 1: [[FR[k - 1], C[FR[k - 1]][q]["b"]] for k, q in T[i]] for j, i in enumerate(want)}))
    best = lambda t: max(t, key=lambda x: (nfam(C[FR[x[0] - 1]][x[1]]["v"]), sum(c for c, _ in C[FR[x[0] - 1]][x[1]]["v"].values()))); n = 0
    for s in range(0, len(want), per):
        n += 1; sheet([(j + 1, [(FR[best(T[want[j]])[0] - 1], C[FR[best(T[want[j]])[0] - 1]][best(T[want[j]])[1]]["b"])]) for j in range(s, min(len(want), s + per))], S / f"{name}_{n:02}.jpg", 1548, 1, size)
    print(len(want), "tracks,", sum(len(T[i]) for i in want), "boxes on", n, "sheets")
