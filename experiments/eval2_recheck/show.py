"""The assembled boxes over a part of a frame: green seen, blue filled, red accepted before and now missing."""
from final import *
def show(n, x0, y0, w, h, k, out, both=False):
    F = pickle.load(open(S / "last.pkl", "rb")); im = cv2.resize(img(n)[y0:y0 + h, x0:x0 + w], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); plain = im.copy()
    def draw(b, c):
        x1, y1, x2, y2 = [int((q - z) * k) for q, z in zip(b, (x0, y0, x0, y0))]
        if x2 > 0 and y2 > 0 and x1 < w * k and y1 < h * k: cv2.rectangle(im, (x1, y1), (x2, y2), c, 1)
    now = np.array([q["b"] for q in F[n]], float)
    for q in F[n]: draw(q["b"], (0, 235, 0) if q["how"] == "seen" else (255, 170, 0))
    for b in review()[n]["boxes"]:
        if iou_matrix(np.array([b["b"]], float), now).max() < .5: draw(b["b"], (0, 0, 255))
    cv2.imwrite(str(out), np.vstack([plain, im]) if both else im, [cv2.IMWRITE_JPEG_QUALITY, 93])
if __name__ == "__main__": show(sys.argv[1], *map(int, sys.argv[2:6]), float(sys.argv[6]), sys.argv[7], "both" in sys.argv)
