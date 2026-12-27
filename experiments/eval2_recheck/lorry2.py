from last import *
if __name__ == "__main__":
    F = pickle.load(open(S / "last.pkl", "rb")); reg = {d["list"] + str(d["num"]): d["boxes"] for d in json.loads((S / "verdicts.json").read_text())}
    part = {}
    for k in ("s8", "s16", "w14", "w25", "q9", "r27", "s20", "s101", "s21"):
        for n, b in reg.get(k, []): part.setdefault(n, []).append((k, [round(v) for v in b]))
    for n in ("00008.jpg", "00012.jpg", "00014.jpg", "00015.jpg", "00016.jpg", "00017.jpg", "00018.jpg"): print(n, part.get(n))
    # frames 15-18 at full size
    out = []
    for n, (x, y) in {"00015.jpg": (560, 1560), "00016.jpg": (430, 1680), "00017.jpg": (300, 1820), "00018.jpg": (150, 1900)}.items():
        x0, y0 = max(0, x - 260), min(2160 - 400, max(0, y - 220)); im = cv2.resize(img(n)[y0:y0 + 400, x0:x0 + 640], None, fx=1.15, fy=1.15)
        for q in F[n]:
            a = [int((v - z) * 1.15) for v, z in zip(q["b"], (x0, y0, x0, y0))]
            if a[2] > 0 and a[3] > 0 and a[0] < 736 and a[1] < 460: cv2.rectangle(im, (a[0], a[1]), (a[2], a[3]), (0, 235, 0), 1)
        cv2.putText(im, f"f{int(n[:5])} origin {x0},{y0}", (6, 18), 0, .55, (0, 255, 255), 2); out.append(im)
    cv2.imwrite(str(S / "lorry2.jpg"), np.vstack([np.hstack(out[:2]), np.hstack(out[2:])]))
