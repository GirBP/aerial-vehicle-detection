from sheets import *
import pickle, sys
C, T, A = pickle.load(open(S / "tracks.pkl", "rb"))
kind, name, per, size, most = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
idx = [i for i, a in enumerate(A) if a["kind"] == kind and a["d"] < 460]
# near vehicles first, then farther: similar sizes stand together
idx.sort(key=lambda i: (round(A[i]["d"] / 40), T[i][0]))
reg = {}
def two(t):
    s = sorted(t)
    if most == 2: return s if len(s) <= 2 else [s[len(s) // 6], s[-1 - len(s) // 6]]
    return pick(s, C, most)
for j, i in enumerate(idx): reg[j + 1] = [[FR[k - 1], C[FR[k - 1]][q]["b"]] for k, q in T[i]]
(S / f"{name}.json").write_text(json.dumps(reg))
n = 0
for s in range(0, len(idx), per):
    items = [(j + 1, [(FR[k - 1], C[FR[k - 1]][q]["b"]) for k, q in two(T[idx[j]])]) for j in range(s, min(len(idx), s + per))]
    n += 1; sh = sheet(items, S / f"{name}_{n:02}.jpg", 1548, most, size)
print(len(idx), "tracks on", n, "sheets", sh)
