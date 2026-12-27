"""Large pictures with rulers in pixels of the frame, to write a box by hand. Green: boxes that stay; yellow: the box in question."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from finish import clean
def picture(n, b, others, tag, size=470, ctx=3.0, least=70):
    side = max(least, ctx * max(b[2] - b[0], b[3] - b[1])); k = size / side; x0, y0 = (b[0] + b[2]) / 2 - side / 2, (b[1] + b[3]) / 2 - side / 2
    im = cv2.warpAffine(img(n), np.array([[k, 0, -k * x0], [0, k, -k * y0]], np.float32), (size, size), flags=cv2.INTER_CUBIC, borderValue=(40, 40, 40)); pt = lambda x, y: (int(round((x - x0) * k)), int(round((y - y0) * k)))
    for o in others: cv2.rectangle(im, pt(o[0], o[1]), pt(o[2], o[3]), (80, 230, 80), 1)
    cv2.rectangle(im, pt(b[0], b[1]), pt(b[2], b[3]), (0, 255, 255), 1); step = 10 if side < 130 else 20 if side < 300 else 50
    for v in range(int(x0 // step + 1) * step, int(x0 + side), step):
        x = pt(v, 0)[0]; cv2.line(im, (x, 0), (x, 6), (255, 255, 255), 1); cv2.putText(im, str(v), (x - 14, 18), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(im, str(v), (x - 14, 18), 0, .36, (255, 255, 255), 1, cv2.LINE_AA)
    for v in range(int(y0 // step + 1) * step, int(y0 + side), step):
        y = pt(0, v)[1]; cv2.line(im, (0, y), (6, y), (255, 255, 255), 1); cv2.putText(im, str(v), (8, y + 4), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(im, str(v), (8, y + 4), 0, .36, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(im, tag, (6, size - 8), 0, .55, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(im, tag, (6, size - 8), 0, .55, (0, 255, 255), 1, cv2.LINE_AA); return im
def board(items, path, cols=4):
    P = [picture(*i) for i in items]; P += [np.full_like(P[0], 24)] * (-len(P) % cols); cv2.imwrite(str(path), np.vstack([np.hstack(P[r:r + cols]) for r in range(0, len(P), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 91])
if __name__ == "__main__":
    from my_verdicts import V
    e = json.load(open(HERE / "eyes.json")); out, _, _ = clean(load_json(HERE / "merged.json")); zs = [i for i in sorted(V) if V[i] == "z"]; L = []
    for i in zs: b, n = e[i]["show"][0][0], e[i]["frame"]; L.append((n, b, [o["b"] for o in out[n] if o["b"] != b and abs(o["b"][0] - b[0]) < 300 and abs(o["b"][1] - b[1]) < 300], f"{i} f{n[3:5]} {e[i].get('said') or ''}"))
    for k in range(0, len(L), 12): board(L[k:k + 12], HERE / f"sheets/rule_{k // 12}.jpg")
    print(len(L), zs)
