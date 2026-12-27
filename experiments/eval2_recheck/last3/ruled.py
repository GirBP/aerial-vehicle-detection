"""Places to decide, clean and with boxes, rulers in pixels of the frame: ruled.py <out> <frame>:<x0>,<y0>,<x1>,<y1> ... Yellow corners mark the place, cyan boxes stand there now."""
import sys
from carried import *
TW, TH = 322, 236
def pair(spec):
    k, r = spec.split(":"); n = f"{int(k):05d}.jpg"; b = [float(v) for v in r.split(",")]; pad = max(16, .75 * (b[2] - b[0])); s = min(TW / (b[2] - b[0] + 2 * pad), TH / (b[3] - b[1] + 1.3 * pad)); cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; M = np.array([[s, 0, TW / 2 - s * cx], [0, s, TH / 2 - s * cy]], np.float32)
    a = cv2.warpAffine(img(n), M, (TW, TH), flags=cv2.INTER_CUBIC, borderValue=(30, 30, 30)); o = a.copy(); q = lambda v: [int(round(v[0] * s + M[0, 2])), int(round(v[1] * s + M[1, 2])), int(round(v[2] * s + M[0, 2])), int(round(v[3] * s + M[1, 2]))]
    for x in st[n]["boxes"]:
        p = q(x["b"])
        if p[2] > 0 and p[3] > 0 and p[0] < TW and p[1] < TH: cv2.rectangle(o, (p[0], p[1]), (p[2], p[3]), (230, 200, 40), 1)
    corners(o, q(b), (0, 255, 255)); step = 10 if 10 * s >= 26 else 20 if 20 * s >= 26 else 50
    for v in range(int(cx - TW / 2 / s) // step * step + step, int(cx + TW / 2 / s), step): p = int(v * s + M[0, 2]); cv2.line(a, (p, 0), (p, 5), (255, 255, 255), 1); cv2.putText(a, str(v), (p - 11, 15), 0, .32, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(a, str(v), (p - 11, 15), 0, .32, (255, 255, 255), 1, cv2.LINE_AA)
    for v in range(int(cy - TH / 2 / s) // step * step + step, int(cy + TH / 2 / s), step): p = int(v * s + M[1, 2]); cv2.line(a, (0, p), (5, p), (255, 255, 255), 1); cv2.putText(a, str(v), (7, p + 3), 0, .32, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(a, str(v), (7, p + 3), 0, .32, (255, 255, 255), 1, cv2.LINE_AA)
    t = np.hstack([a, o]); cv2.putText(t, f"f{k} {r}", (TW + 5, TH - 6), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(t, f"f{k} {r}", (TW + 5, TH - 6), 0, .36, (255, 255, 255), 1, cv2.LINE_AA); cv2.rectangle(t, (0, 0), (2 * TW - 1, TH - 1), (0, 0, 0), 1); return cv2.copyMakeBorder(t, 0, 4, 0, 6, cv2.BORDER_CONSTANT)
if __name__ == "__main__":
    P = [pair(s) for s in sys.argv[2:]]; P += [np.zeros_like(P[0])] * (-len(P) % 3); a = np.vstack([np.hstack(P[r:r + 3]) for r in range(0, len(P), 3)]); cv2.imwrite(str(OUT / f"{sys.argv[1]}.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(sys.argv[1], a.shape)
