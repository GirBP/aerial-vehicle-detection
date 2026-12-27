"""Windows after the merge. Green: agreed or kept; cyan: new from Neon and supported; magenta: for the eyes (E numbers); thin red on the left: dropped."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from jam import area
def view(o, res, width=950, tags=None):
    x0, y0, x1, y1 = area(o); k = width / (x1 - x0); base = cv2.resize(img(o["frame"])[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); L, P = base.copy(), base.copy(); r = res[o["frame"]]
    near = lambda b: x0 <= (b[0] + b[2]) / 2 <= x1 and y0 <= (b[1] + b[3]) / 2 <= y1
    def rect(im, b, c, t=1, txt=None):
        p = [int((v - q) * k) for v, q in zip(b, (x0, y0, x0, y0))]; cv2.rectangle(im, (p[0], p[1]), (p[2], p[3]), c, t)
        if txt: cv2.putText(im, txt, (p[0] + 2, p[1] + 13), 0, .45, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(im, txt, (p[0] + 2, p[1] + 13), 0, .45, (255, 255, 255), 1, cv2.LINE_AA)
    for b in r["drop"]:
        if near(b["b"]): rect(L, b["b"], (60, 60, 255))
    for b in r["out"]:
        if near(b["b"]): rect(P, b["b"], (255, 220, 0) if b.get("why") in ("new", "Neon alone") else (0, 165, 255) if b.get("why") == "Neon silent" else (80, 255, 80))
    for i, b in enumerate(r["eyes"]):
        if near(b["b"]): rect(P, b["b"], (255, 60, 255), 1, f"E{i}")
    cv2.putText(L, f"{o['frame'][:5]} dropped", (6, 18), 0, .55, (255, 255, 255), 1, cv2.LINE_AA); return np.hstack([L, np.zeros((L.shape[0], 6, 3), np.uint8), P])
if __name__ == "__main__":
    from merge import asked
    res = load_json(HERE / "merged.json"); W = [o for o, _ in asked()]; pick = [int(i) for i in sys.argv[2:]]; V = [view(W[i], res) for i in pick]; cv2.imwrite(str(HERE / f"sheets/{sys.argv[1]}.jpg"), np.vstack(V), [cv2.IMWRITE_JPEG_QUALITY, 90])
