"""Random windows inside the zone of the metrics, the plain picture beside the picture with boxes: what is missing, what is wrong?"""
from final import *
import random
random.seed(11); F = pickle.load(open(S / "final.pkl", "rb")); pos = []
for _ in range(400):                                           # windows are drawn around random vehicles of 0-400 m, so that empty fields do not count
    n = random.choice(FR); q = random.choice([q for q in F[n] if q["d"] < 400]); pos.append((n, q["b"]))
W, H, k = 330, 200, 2.3; out, used = [], []
for n, b in pos:
    x0, y0 = int(np.clip((b[0] + b[2]) / 2 - W / 2 + random.uniform(-90, 90), 0, 3840 - W)), int(np.clip((b[1] + b[3]) / 2 - H / 2 + random.uniform(-50, 50), 0, 2160 - H))
    if any(m == n and abs(x - x0) < W and abs(y - y0) < H for m, x, y in used): continue
    used.append((n, x0, y0)); a = cv2.resize(img(n)[y0:y0 + H, x0:x0 + W], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); c = a.copy()
    for q in F[n]:
        x1, y1, x2, y2 = [int((v - z) * k) for v, z in zip(q["b"], (x0, y0, x0, y0))]
        if x2 > 0 and y2 > 0 and x1 < W * k and y1 < H * k: cv2.rectangle(c, (x1, y1), (x2, y2), ((0, 235, 0) if q["how"] == "seen" else (255, 170, 0)) if q["d"] < 400 else (150, 150, 150), 1)
    cv2.putText(c, f"{len(out) + 1}  f{int(n[:5])}", (6, 18), 0, .55, (255, 255, 255), 2); out.append(np.hstack([a, c]))
    if len(out) == 12: break
for i in range(0, 12, 3): cv2.imwrite(str(S / f"win{i // 3 + 1}.jpg"), np.vstack(out[i:i + 3]), [cv2.IMWRITE_JPEG_QUALITY, 92])
json.dump(used, open(S / "windows.json", "w"))
