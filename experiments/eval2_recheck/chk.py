from disputed import *
if __name__ == "__main__":
    F, Q, G = pickle.load(open(S / "ready.pkl", "rb"))
    for i, g in enumerate(G):
        k = sorted(g["m"]); w = [round(g["m"][x][0][2] - g["m"][x][0][0]) for x in k]; print(i, "frames", len(k), k[:3], "...", k[-1], "widths", min(w), "-", max(w), "first box", [round(v) for v in g["m"][k[0]][0]], "last", [round(v) for v in g["m"][k[-1]][0]])
    R = json.loads((S / "result.json").read_text()); old = review(); miss = []
    for n in FR:
        have = {q["acc"] for q in R["frames"][n]}; B = np.array([q["b"] for q in R["frames"][n]], float)
        for j, o in enumerate(old[n]["boxes"]):
            if j not in have: miss.append((int(n[:5]), [round(v) for v in o["b"]], round(float(iou_matrix(np.array([o["b"]], float), B).max()), 2)))
    print("accepted and not kept", len(miss)); print([m for m in miss if m[1][2] - m[1][0] > 400][:5]); import collections; print(collections.Counter(m[0] for m in miss)); print(miss[:25])
