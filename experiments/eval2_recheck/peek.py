"""A frame part with everything known so far: green = I said vehicle, red = I said no, yellow = unsure, white = not judged yet but with some evidence."""
from assemble import *
n, x0, y0, w, h, k, out = sys.argv[1], *map(int, sys.argv[2:6]), float(sys.argv[6]), sys.argv[7]
C, T, A, J = load(); V = judge(C, T, J); of = {(q, i): j for j, t in enumerate(T) for q, i in t}; f = int(n[:5])
im = cv2.resize(img(n)[y0:y0 + h, x0:x0 + w], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); plain = im.copy()
for i, o in enumerate(C[n]):
    v = o.get("me") or V[of[(f, i)]]; a = A[of[(f, i)]]
    if v == "n" or (v is None and a["kind"] == "none"): continue
    col = {"y": (0, 230, 0), "u": (0, 230, 255), "g": (255, 160, 0), None: (255, 255, 255)}[v]
    x1, y1, x2, y2 = [int((q - z) * k) for q, z in zip(o["b"], (x0, y0, x0, y0))]
    if x2 > 0 and y2 > 0 and x1 < w * k and y1 < h * k: cv2.rectangle(im, (x1, y1), (x2, y2), col, 1)
cv2.imwrite(out, np.vstack([plain, im]) if "both" in sys.argv else im, [cv2.IMWRITE_JPEG_QUALITY, 92])
