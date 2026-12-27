"""The tanker lorry and the tipper behind it, frame by frame, with the boxes they have now."""
from last import *
if __name__ == "__main__":
    F = pickle.load(open(S / "last.pkl", "rb")); reg = {d["list"] + str(d["num"]): d["boxes"] for d in json.loads((S / "verdicts.json").read_text())}
    at = {}
    for k in ("s8", "s16", "w14", "w25", "s76", "q80", "v80", "b32", "b62", "b70", "c29", "c66"):
        for n, b in reg.get(k, []): at.setdefault(n, []).append(b)
    out = []
    for n in FR:
        if n not in at: continue
        B = np.array(at[n], float); cx, cy = float(np.median((B[:, 0] + B[:, 2]) / 2)), float(np.median((B[:, 1] + B[:, 3]) / 2)); side = 330; x0, y0 = int(np.clip(cx - side / 2, 0, 3840 - side)), int(np.clip(cy - side / 2, 0, 2160 - side)); k = 250 / side
        im = cv2.resize(img(n)[y0:y0 + side, x0:x0 + side], (250, 250), interpolation=cv2.INTER_AREA)
        for q in F[n]:
            a = [int((v - z) * k) for v, z in zip(q["b"], (x0, y0, x0, y0))]
            if a[2] > 0 and a[3] > 0 and a[0] < 250 and a[1] < 250: cv2.rectangle(im, (a[0], a[1]), (a[2], a[3]), (0, 235, 0), 1)
        cv2.putText(im, f"f{int(n[:5])}", (5, 16), 0, .5, (0, 255, 255), 1); out.append(im)
    while len(out) % 6: out.append(np.zeros((250, 250, 3), np.uint8))
    cv2.imwrite(str(S / "lorry.jpg"), np.vstack([np.hstack(out[i:i + 6]) for i in range(0, len(out), 6)])); print(sorted(int(n[:5]) for n in at))
