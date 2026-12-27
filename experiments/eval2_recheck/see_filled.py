from final import *
from sheets import sheet
import random
F = pickle.load(open(S / "final.pkl", "rb")); L = [(n, q) for n in FR for q in F[n] if q["how"] == "filled" and q["d"] < 420]; random.seed(3); p = random.sample(L, 72)
sheet([(i + 1, [(q["from"][0], F[q["from"][0]][q["from"][1]]["b"]), (n, q["b"])]) for i, (n, q) in enumerate(p)], S / "filled.jpg", 1548, 2, 104)
print(len(L), [q["like"] for _, q in p])
