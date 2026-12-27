"""The same window twice: the boxes that stand in the editor now, and the boxes Neon has placed."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from jam import area, boxes
def panel(o, B, colour, width=950):
    x0, y0, x1, y1 = area(o); k = width / (x1 - x0); im = cv2.resize(img(o["frame"])[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    for b in B: cv2.rectangle(im, tuple(int((v - q) * k) for v, q in zip(b[:2], (x0, y0))), tuple(int((v - q) * k) for v, q in zip(b[2:4], (x0, y0))), colour(b) if callable(colour) else colour, 1)
    return im
if __name__ == "__main__":
    st = review(); W = load_json(HERE / "jam_w.json"); rows = []
    for e in sys.argv[1:]:
        r = json.loads((HERE / f"answers/jam_neon_{e}.json").read_text())
        for i in (0, 1, 2):
            o = W[i]; c = o["core"]; now = [b["b"] for b in st[o["frame"]]["boxes"] if c[0] - 20 <= (b["b"][0] + b["b"][2]) / 2 < c[2] + 20 and c[1] - 12 <= (b["b"][1] + b["b"][3]) / 2 < c[3] + 12]; new = boxes(o, r["answer"]["pictures"][i]["vehicles"])
            rows.append(np.hstack([panel(o, now, (0, 200, 255)), np.zeros((panel(o, [], 0).shape[0], 6, 3), np.uint8), panel(o, new, (80, 255, 80))])); print(e, i, "now", len(now), "Neon", len(new))
    cv2.imwrite(str(HERE / "sheets/jam_show.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
