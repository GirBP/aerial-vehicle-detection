from common2 import *
n, x0, y0, w, h, k, out = sys.argv[1], *map(int, sys.argv[2:6]), float(sys.argv[6]), sys.argv[7]
im = cv2.resize(img(n)[y0:y0 + h, x0:x0 + w], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
plain = im.copy()
acc = [b["b"] for b in review()[n]["boxes"]]
A = np.array(acc, float)
def draw(b, col):
    x1, y1, x2, y2 = [(v - o) * k for v, o in zip(b, (x0, y0, x0, y0))]
    if x2 > 0 and y2 > 0 and x1 < w * k and y1 < h * k: cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), col, 1)
for b in acc: draw(b, (0, 255, 0))
c3 = c0 = 0
for q in clusters(n):
    if iou_matrix(np.array([q["b"]], float), A).max(initial=0) >= 0.45: continue
    yes = sum(v in YES for v in q["votes"] or [])
    if yes == 3: draw(q["b"], (0, 230, 255))
    elif yes: draw(q["b"], (60, 60, 255))
cv2.imwrite(out, np.vstack([plain, im]) if w > 1.3 * h else np.hstack([plain, im]), [cv2.IMWRITE_JPEG_QUALITY, 93])
