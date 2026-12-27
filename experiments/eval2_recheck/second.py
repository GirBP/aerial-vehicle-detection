"""Vehicles that I confirmed on a small picture and that the models support weakly: once more, larger, from two seconds."""
from final import *
from fuse import fams, nfam
from sheets import sheet
if __name__ == "__main__":
    F = pickle.load(open(S / "final.pkl", "rb")); G = {}
    for n in FR:
        for q in F[n]: G.setdefault(q["t"], []).append((n, q))
    C, T, A, J = load(); V = judge(C, T, J); done = {tuple(b) for d in json.loads((S / "verdicts.json").read_text()) if d["list"] in ("s", "second") for _, b in d["boxes"]}; want = []
    for t, m in G.items():
        seen = [q for _, q in m if q["how"] == "seen"]; d = np.median([q["d"] for _, q in m])
        if d >= 420 or any(q["acc"] is not None for q in seen) or any(tuple(q["b"]) in done for q in seen): continue
        f = [nfam(q["v"]) + (fams(q["v"])["haiku"] > .9) for q in seen]; share = len(seen) / len(m)
        if np.mean(f) < 1.7 or share < .5: want.append((t, m))
    want.sort(key=lambda x: (x[1][0][0], x[1][0][1]["b"][1])); (S / "second.json").write_text(json.dumps({i + 1: [[n, q["b"]] for n, q in m] for i, (_, m) in enumerate(want)})); per = 66
    two = lambda m: (lambda s: [(n, q["b"]) for n, q in (s if len(s) <= 2 else [s[len(s) // 6], s[-1 - len(s) // 6]])])(sorted(m, key=lambda x: x[0]))
    for s in range(0, len(want), per): sheet([(s + j + 1, two(m)) for j, (_, m) in enumerate(want[s:s + per])], S / f"second_{s // per + 1:02}.jpg", 1548, 2, 112)
    print("tracks", len(G), "weakly supported", len(want), "boxes", sum(len(m) for _, m in want), "sheets", -(-len(want) // per))
