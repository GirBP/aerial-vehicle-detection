"""final.pkl -> last.pkl: oversized boxes in the jam give way to the single cars inside; near repeats that the filling made are dropped."""
from split import *
if __name__ == "__main__":
    F = pickle.load(open(S / "final.pkl", "rb")); local(F); cut = new = rep = 0
    for n in FR:
        c = np.array([[(q["b"][0] + q["b"][2]) / 2, (q["b"][1] + q["b"][3]) / 2] for q in F[n]]); out, extra = [], []
        for i, q in enumerate(F[n]):
            side = max(q["b"][2] - q["b"][0], q["b"][3] - q["b"][1]); dense = (np.hypot(*(c - c[i]).T) < 3 * side).sum() - 1 >= 4; t = two_cars(n, q) if dense else []
            if t: extra += [(p, q["t"]) for p in t]; cut += 1
            else: out.append(q)
        v = view_of("eval2", n)
        for p, t in extra:
            if all(iou_matrix(np.array([p]), np.array([z["b"]], float))[0, 0] < .35 and ios(p, z["b"]) < .6 for z in out): out.append({"b": [round(float(x), 1) for x in p], "t": t, "acc": None, "v": {}, "how": "split", "d": round(float(distances([p], v)[0]), 1)}); new += 1
        # a filled box may not cover half of a box that was really seen
        keep = []
        for q in sorted(out, key=lambda q: q["how"] == "filled"):
            if q["how"] == "filled" and any(iou_matrix(np.array([q["b"]], float), np.array([z["b"]], float))[0, 0] > .28 or ios(q["b"], z["b"]) > .42 for z in keep): rep += 1; continue
            keep.append(q)
        F[n] = keep
    pickle.dump(F, open(S / "last.pkl", "wb")); d = np.array([q["d"] for n in FR for q in F[n]]); how = [q["how"] for n in FR for q in F[n]]
    print("split", cut, "into", new, "| filled boxes dropped", rep, "| all", len(d), {h: how.count(h) for h in set(how)}, "| 0-200", int((d < 200).sum()), "| 200-400", int(((d >= 200) & (d < 400)).sum()), "| beyond", int((d >= 400).sum()))
    old = review(); od = np.concatenate([distances([b["b"] for b in old[n]["boxes"]], view_of("eval2", n)) for n in FR]); print("before: 0-200", int((od < 200).sum()), "| 200-400", int(((od >= 200) & (od < 400)).sum()))
