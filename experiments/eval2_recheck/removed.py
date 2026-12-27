from disputed import *
from sheets import sheet
if __name__ == "__main__":
    R = json.loads((S / "result.json").read_text()); old = review(); H = grounds(); out, rep = [], 0
    for n in FR:
        have = {q["acc"] for q in R["frames"][n]}; B = [q["b"] for q in R["frames"][n]]; asked = [b for q in R["questions"] if q["advice"] is None for f, b in q["boxes"] if f == n]
        for j, o in enumerate(old[n]["boxes"]):
            if j in have: continue
            b = o["b"]; m = iou_matrix(np.array([b], float), np.array(B, float))[0]
            if asked and iou_matrix(np.array([b], float), np.array(asked, float)).max() >= .4: continue
            if m.max() >= .3 or any(ios(b, z) >= .7 for z in B) and (b[2] - b[0]) < 400: rep += 1; continue
            out.append((int(n[:5]), b))
    G = []
    for k, b in out:
        p = cv2.perspectiveTransform(np.array([[[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]]], np.float32), H[k])[0, 0]; s = min(200, max(b[2] - b[0], b[3] - b[1]))
        for g in G:
            if np.linalg.norm(g["p"] - p) < .7 * max(s, g["s"]) + 5 and k not in g["m"]: g["m"][k] = b; break
        else: G.append({"p": p, "s": s, "m": {k: b}})
    G.sort(key=lambda g: -len(g["m"])); pickle.dump(G, open(S / "removed.pkl", "wb")); print("replaced by a better outline", rep, "| removed", len(out), "places", len(G), [len(g["m"]) for g in G])
    sheet([(i + 1, [(FR[k - 1], g["m"][k]) for k in sorted(g["m"])[:2]]) for i, g in enumerate(G)], S / "removed.jpg", 1548, 2, 150)
