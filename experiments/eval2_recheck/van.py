from disputed import *
if __name__ == "__main__":
    F, Q, G = pickle.load(open(S / "ready.pkl", "rb")); out = []
    for g, ks in ((G[0], None), (G[14], None), (G[12], None), (G[13], None), (G[6], None), (G[8], None)):
        for k in sorted(g["m"])[:: max(1, len(g["m"]) // 4)][:4]:
            b, d = g["m"][k]; n = FR[k - 1]; w = 100; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; x0, y0 = int(np.clip(cx - w / 2, 0, 3740)), int(np.clip(cy - w / 2, 0, 2060)); im = cv2.resize(img(n)[y0:y0 + w, x0:x0 + w], (300, 300), interpolation=cv2.INTER_CUBIC)
            for q in F[n]:
                a = [int((v - z) * 3) for v, z in zip(q["b"], (x0, y0, x0, y0))]
                if a[2] > 0 and a[3] > 0 and a[0] < 300 and a[1] < 300: cv2.rectangle(im, (a[0], a[1]), (a[2], a[3]), (0, 235, 0), 1)
            a = [int((v - z) * 3) for v, z in zip(b, (x0, y0, x0, y0))]; cv2.rectangle(im, (a[0], a[1]), (a[2], a[3]), (0, 0, 255), 1); cv2.putText(im, f"f{k} d{d}", (5, 16), 0, .5, (0, 255, 255), 1); out.append(im)
    while len(out) % 5: out.append(np.zeros((300, 300, 3), np.uint8))
    cv2.imwrite(str(S / "van.jpg"), np.vstack([np.hstack(out[i:i + 5]) for i in range(0, len(out), 5)]))
