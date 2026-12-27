"""Sheets for my own eyes: everything nearer than 400 m on which the models have not agreed. Yellow: the box in question; cyan and magenta: other outlines."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from finish import clean
from merge import EV, iou, ios
CY, MA, YE = (255, 230, 0), (255, 60, 255), (0, 255, 255)
def cell(n, boxes, size=236, ctx=2.6, least=46, zoom=None):
    B = np.array([b for b, _ in boxes], float); x1, y1, x2, y2 = B[:, 0].min(), B[:, 1].min(), B[:, 2].max(), B[:, 3].max(); side = max(least, ctx * max(x2 - x1, y2 - y1)); k = size / side; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    im = cv2.warpAffine(img(n), np.array([[k, 0, size / 2 - k * cx], [0, k, size / 2 - k * cy]], np.float32), (size, size), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA, borderValue=(40, 40, 40))
    for b, c in reversed(boxes):
        p = [int(round(v)) for v in (k * (b[0] - cx) + size / 2, k * (b[1] - cy) + size / 2, k * (b[2] - cx) + size / 2, k * (b[3] - cy) + size / 2)]; t = max(5, int(.25 * min(p[2] - p[0], p[3] - p[1])))
        for (x, y), (dx, dy) in zip(((p[0], p[1]), (p[2], p[1]), (p[0], p[3]), (p[2], p[3])), ((1, 1), (-1, 1), (1, -1), (-1, -1))): cv2.line(im, (x, y), (x + dx * t, y), c, 1); cv2.line(im, (x, y), (x, y + dy * t), c, 1)
    return im
def grid(items, path, size=236, cols=8):
    rows = -(-len(items) // cols); out = np.full((rows * (size + 18), cols * (size + 4), 3), 24, np.uint8)
    for i, it in enumerate(items):
        r, c = divmod(i, cols); cv2.putText(out, it["tag"], (c * (size + 4) + 3, r * (size + 18) + 13), 0, .43, (255, 255, 255), 1, cv2.LINE_AA); out[r * (size + 18) + 17:r * (size + 18) + 17 + size, c * (size + 4):c * (size + 4) + size] = cell(it["frame"], it["show"], size)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
def build():
    res = load_json(HERE / "merged.json"); out, _, nested = clean(res); E = {s: load_json(HERE.parent / f) for s, (f, _) in EV.items()}; items = []
    near = lambda n, b: distances([b], view_of("eval2", n))[0] < 400
    for p in nested:
        if min(distances([p["small"]["b"], p["big"]["b"]], view_of("eval2", p["frame"]))) < 400: items.append({"kind": "nested", "frame": p["frame"], "small": p["small"]["b"], "big": p["big"]["b"], "show": [(p["small"]["b"], CY), (p["big"]["b"], YE)]})
    for n in FR:
        rivals = {}
        for b in res[n]["eyes"]:
            if b["why"] == "Neon sees one here" and near(n, b["b"]): rivals.setdefault(tuple(b["rival"]), []).append(b["b"])
        for r, bs in rivals.items():
            twins = bs + [b["b"] for b in out[n] if b["b"] not in bs and list(r) != b["b"] and ios(list(r), b["b"]) >= .6]; items.append({"kind": "one or two", "frame": n, "rival": list(r), "two": bs, "show": [(list(r), YE)] + [(b, c) for b, c in zip(twins, (CY, MA, CY, MA))]})
        single = [(b, "kept") for b in out[n] if b["how"] != "person" and "neon" not in b["voices"] and (len(b["voices"]) <= 2 or b.get("said") not in (None, "one"))] + [(b, "open") for b in res[n]["eyes"] if b["why"] == "weak, Neon silent"]
        for b, where in single:
            if not near(n, b["b"]): continue
            alt = []
            for s in ("rtdetr-x", "yolo26x", "owlv2"):
                for x in sorted(E[s][f"eval2/{n}"], key=lambda x: -x[4]):
                    if abs(x[0] - b["b"][0]) < 70 and .35 < (x[2] - x[0]) * (x[3] - x[1]) / ((b["b"][2] - b["b"][0]) * (b["b"][3] - b["b"][1])) < 2.6 and x[4] >= EV[s][1] and .15 <= max(iou(x, b["b"]), .5 * ios(b["b"], x), .5 * ios(x, b["b"])) and iou(x, b["b"]) < .72 and not any(iou(x, k["b"]) >= .4 for k in out[n] if k is not b) and not any(iou(x, a) >= .6 for a in alt): alt.append([round(v, 1) for v in x[:4]])
            items.append({"kind": "single", "where": where, "frame": n, "b": b["b"], "alt": alt[:2], "said": b.get("said"), "voices": b["voices"], "show": [(b["b"], YE)] + list(zip(alt[:2], (CY, MA)))})
    return items
if __name__ == "__main__":
    items = build(); T = {}
    for i, it in enumerate(items): it["i"] = i; it["tag"] = f"{i} {it['kind'][:3] if it['kind'] != 'single' else ''}{len(it.get('voices', [])) if it['kind'] == 'single' else ''}{'' if it.get('said') in (None,) else ' ' + str(it.get('said'))}"; T[it["kind"]] = T.get(it["kind"], 0) + 1
    print(len(items), T); json.dump(items, open(HERE / "eyes.json", "w"))
    for k in range(0, len(items), 40): grid(items[k:k + 40], HERE / f"sheets/eye_{k // 40:02d}.jpg")
