"""Sheets of tracks that nobody has judged yet. next.py <name> <per sheet> <size> <condition on a, m>   a: facts, m: the candidates of the track"""
from assemble import *
from sheets import sheet
from fuse import fams
name, per, size, cond = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
C, T, A, J = load(); V = judge(C, T, J); want = []
for i, t in enumerate(T):
    if V[i] is not None or A[i]["d"] >= 460: continue
    a = A[i]; m = [C[FR[k - 1]][q] for k, q in t]; f = [fams(o["v"]) for o in m]; rt, yo, ow, ha = (np.mean([x[z] for x in f]) for z in ("rtdetr", "yolo", "owl", "haiku")); mv = a["mv"] or 0
    if eval(cond): want.append(i)
want.sort(key=lambda i: (round(A[i]["d"] / 40), T[i][0])); (S / f"{name}.json").write_text(json.dumps({j + 1: [[FR[k - 1], C[FR[k - 1]][q]["b"]] for k, q in T[i]] for j, i in enumerate(want)}))
two = lambda t: (lambda s: s if len(s) <= 2 else [s[len(s) // 6], s[-1 - len(s) // 6]])(sorted(t)); n = 0
for s in range(0, len(want), per):
    n += 1; sheet([(j + 1, [(FR[k - 1], C[FR[k - 1]][q]["b"]) for k, q in two(T[want[j]])]) for j in range(s, min(len(want), s + per))], S / f"{name}_{n:02}.jpg", 1548, 2, size)
print(len(want), "tracks,", sum(len(T[i]) for i in want), "boxes on", n, "sheets; single frame", sum(len(T[i]) == 1 for i in want))
