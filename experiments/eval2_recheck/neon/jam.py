import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from run_eval2 import FIND, MANY, one
M = .06      # share of the window shown around it, so that vehicles on its edge are seen whole
def area(o):
    x0, y0, x1, y1 = o["core"]; m, k = M * (x1 - x0), M * (y1 - y0); return [int(max(0, x0 - m)), int(max(0, y0 - k)), int(min(3840, x1 + m)), int(min(2160, y1 + k))]
def draw(o, path):
    x0, y0, x1, y1 = area(o); k = 1920 / (x1 - x0); cv2.imwrite(str(path), cv2.resize(img(o["frame"])[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 93])
def boxes(o, V):
    """Boxes of the answer in pixels of the frame; those whose centre lies outside the window belong to its neighbour."""
    x0, y0, x1, y1 = area(o); c = o["core"]; out = []
    for a, b, p, q in V:
        r = [x0 + b / 1000 * (x1 - x0), y0 + a / 1000 * (y1 - y0), x0 + q / 1000 * (x1 - x0), y0 + p / 1000 * (y1 - y0)]; cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
        if r[2] - r[0] > 3 and r[3] - r[1] > 3 and c[0] <= cx < c[2] and c[1] <= cy < c[3]: out.append([round(float(v), 1) for v in r])
    return out
if __name__ == "__main__":
    W = [o for o in load_json(HERE / "cover.json") if o["frame"] == "00011.jpg" and o["doubtful"] >= 3][:5]; print([(o["known"], o["doubtful"], [int(v) for v in o["core"]]) for o in W]); json.dump(W, open(HERE / "jam_w.json", "w")); F = []
    for i, o in enumerate(W): F.append(HERE / f"sheets/jam_{i}.jpg"); draw(o, F[-1])
    with ThreadPoolExecutor(2) as ex: R = list(ex.map(one, [(f"jam_neon_{e}", F, None, "gemini-4-neon", e, FIND, MANY) for e in ("low", "medium")]))
    for r in R: print(r["name"], r.get("error") or (r["seconds"], r["usage"]["output_tokens"], [len(p["vehicles"]) for p in r["answer"]["pictures"]]))
