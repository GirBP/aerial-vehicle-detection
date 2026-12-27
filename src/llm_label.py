"""Can a Claude model find the vehicles a human marked on a frame?

Compares three sources of boxes with the reviewed (human) boxes of one frame:
  teacher  - raw YOLO-World output from data/labels_raw;
  full     - the model sees the whole frame once;
  tiles    - the model sees enlarged tiles of the frame, boxes are merged;
  verify   - candidate boxes are shown one by one (enlarged, outlined) and the model keeps or rejects each.

Usage:  .venv/bin/python src/llm_label.py --clip A --frame 00001.jpg --run full tiles verify
Needs ANTHROPIC_API_KEY in .env (project root). Writes results/llm_<clip>_<frame>.json and overlay images.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from avd.boxes import iou, merge
from avd.common import FRAMES, LABELS_RAW, RESULTS, REVIEW, ROOT, load_json
from avd.distance import View, bands_of, view_of
from avd.images import read_image
from avd.llm import BOXES_SCHEMA, MODEL, Caller, clean, load_env
from avd.review_boxes import give_ids, source, upright
from avd.tiles import tile_grid

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["vehicle", "not_vehicle", "unsure"]}},
    "required": ["verdict"], "additionalProperties": False,
}

FIND_PROMPT = """This image is {what} from a drone video of a motorway interchange, {w}x{h} pixels.

Find every motor vehicle in it: cars, vans, trucks, buses, motorcycles. Include the small and distant ones \
(a car can be only {small} pixels long here), vehicles partly hidden by trees or bridges, and vehicles cut by the image border.
Do not mark road markings, arrows, signs, lamp posts, shadows, buildings or trees.

Return one tight box per vehicle in absolute pixel coordinates of this image (x to the right, y down, origin top left). \
If there are no vehicles, return an empty list."""

VERIFY_PROMPT = """These are two copies of the same enlarged crop from a drone video of a motorway interchange, seen from high above. \
On the right copy a red rectangle marks one candidate object; the left copy shows the same place without the mark.

Is the object inside the red rectangle a motor vehicle (car, van, truck, bus, motorcycle)? Vehicles here are small and blurry: \
a compact blob of roughly car shape on a road lane, often with a darker shadow beside it, is a vehicle.
Answer "vehicle" if it is, "not_vehicle" if it is road marking, shadow, sign, vegetation, bare road or anything else, \
and "unsure" if the crop is too unclear to tell."""


def run_full(call: Caller, img: np.ndarray) -> list:
    h, w = img.shape[:2]
    out = call.ask(img, FIND_PROMPT.format(what="one frame", w=w, h=h, small="10-20"), BOXES_SCHEMA)
    return [b for v in (out or {"vehicles": []})["vehicles"] if (b := clean(v, w, h))]


def run_tiles(call: Caller, img: np.ndarray, tile: tuple[int, int], zoom: int, overlap: int) -> list:
    H, W = img.shape[:2]
    jobs = [(x, y) for y in tile_grid(H, tile[1], overlap) for x in tile_grid(W, tile[0], overlap)]

    def one(xy):
        x, y = xy
        crop = cv2.resize(img[y:y + tile[1], x:x + tile[0]], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        h, w = crop.shape[:2]
        out = call.ask(crop, FIND_PROMPT.format(what=f"a {zoom}x enlarged part of one frame", w=w, h=h,
                                                small=f"{10 * zoom}-{20 * zoom}"), BOXES_SCHEMA)
        res = []
        for v in (out or {"vehicles": []})["vehicles"]:
            if b := clean(v, w, h):
                f = [x + b[0] / zoom, y + b[1] / zoom, x + b[2] / zoom, y + b[3] / zoom]
                # a box glued to an inner tile border is a cut vehicle: the neighbouring tile sees it whole
                cut = ((f[0] <= x + 1 and x > 0) or (f[1] <= y + 1 and y > 0)
                       or (f[2] >= x + tile[0] - 1 and x + tile[0] < W) or (f[3] >= y + tile[1] - 1 and y + tile[1] < H))
                if not cut and min(f[2] - f[0], f[3] - f[1]) >= 3:  # thinner than 3 frame pixels is a sliver, not a vehicle
                    res.append(f)
        return res

    with ThreadPoolExecutor(6) as ex:
        found = [b for res in ex.map(one, jobs) for b in res]
    return merge(found)


def run_verify(call: Caller, img: np.ndarray, boxes: list, side: int = 448) -> list[str]:
    """One enlarged crop per candidate with the candidate outlined; returns a verdict per box."""
    H, W = img.shape[:2]

    def one(b):
        cx, cy, s = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1])
        half = max(24.0, 2.5 * s)  # context: five object sizes, at least 48 px
        x1, y1 = int(max(0, cx - half)), int(max(0, cy - half))
        x2, y2 = int(min(W, cx + half)), int(min(H, cy + half))
        k = side / max(x2 - x1, y2 - y1)
        crop = cv2.resize(img[y1:y2, x1:x2], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        pad = int(max(8, 0.3 * s * k))  # keep the outline off the object: a tight one hides a ten-pixel car
        p1 = (int((b[0] - x1) * k) - pad, int((b[1] - y1) * k) - pad)
        p2 = (int((b[2] - x1) * k) + pad, int((b[3] - y1) * k) + pad)
        marked = crop.copy()
        cv2.rectangle(marked, p1, p2, (0, 0, 255), 2)
        out = call.ask(np.hstack([crop, marked]), VERIFY_PROMPT, VERDICT_SCHEMA)
        return out["verdict"] if out else "unsure"

    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, boxes))


def score(gt: list, pred: list, view: View) -> dict:
    """Greedy one-to-one matching. A prediction hits a human box when IoU >= 0.3 or its centre lies inside the box."""
    def hit(p, g):
        cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
        return iou(p, g) >= 0.3 or (g[0] <= cx <= g[2] and g[1] <= cy <= g[3] and iou(p, g) >= 0.1)

    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt) if hit(p, g)), reverse=True)
    mp, mg = {}, {}
    for v, i, j in pairs:
        if i not in mp and j not in mg:
            mp[i], mg[j] = j, v
    bands = {}
    gband = bands_of(gt, view)
    for name, far in (("0-400m", False), (">400m", True)):
        js = [j for j, k in enumerate(gband) if (k is None) == far]
        bands[name] = {"gt": len(js), "found": sum(j in mg for j in js)}
    tp = len(mg)
    return {"gt": len(gt), "pred": len(pred), "tp": tp, "fp": len(pred) - tp, "fn": len(gt) - tp,
            "recall": round(tp / max(len(gt), 1), 3), "precision": round(tp / max(len(pred), 1), 3),
            "mean_iou_of_hits": round(float(np.mean(list(mg.values()))) if mg else 0.0, 3), "by_distance": bands,
            "hits": {j: round(v, 3) for j, v in sorted(mg.items())},
            "missed": [j for j in range(len(gt)) if j not in mg], "false": [i for i in range(len(pred)) if i not in mp]}


def overlay(img: np.ndarray, gt: list, pred: list, s: dict, path: Path):
    """Enlarged frame: green = human box found, orange = human box missed, red = extra model box, blue = model box that hit."""
    k = 2
    out = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    def rect(b, col, grow=0):
        cv2.rectangle(out, (int(b[0] * k) - grow, int(b[1] * k) - grow), (int(b[2] * k) + grow, int(b[3] * k) + grow), col, 1)
    for j, g in enumerate(gt):
        rect(g, (0, 165, 255) if j in s["missed"] else (0, 220, 0), 3)
    for i, p in enumerate(pred):
        rect(p, (0, 0, 255) if i in s["false"] else (255, 120, 0))
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="A")
    ap.add_argument("--frame", default="00001.jpg")
    ap.add_argument("--run", nargs="*", default=["full", "tiles", "verify"], choices=["full", "tiles", "verify"],
                    help="variants to run; an empty list only rescores the saved boxes against the current human labels (no API calls)")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--tile", type=int, nargs=2, default=[480, 360], help="tile width and height in frame pixels")
    ap.add_argument("--zoom", type=int, default=4)
    ap.add_argument("--overlap", type=int, default=60)
    ap.add_argument("--tag", default="", help="suffix for output files, to keep several runs")
    a = ap.parse_args()
    load_env()

    fs = load_json(REVIEW / f"{a.clip}.json").get(a.frame)
    assert fs and fs.get("reviewed"), "the frame has not been reviewed by a human yet"
    img = read_image(FRAMES / a.clip / a.frame)
    H, W = img.shape[:2]
    give_ids(fs["boxes"])  # in memory only: files saved before ids existed are migrated by the editor
    gt = [upright(b, W, H) for b in fs["boxes"]]
    ids, srcs = [b["id"] for b in fs["boxes"]], [source(b) for b in fs["boxes"]]
    teacher = load_json(LABELS_RAW / f"{a.clip}.json")[a.frame]
    stem = f"llm_{a.clip}_{a.frame[:5]}{a.tag}"
    out_path = RESULTS / f"{stem}.json"
    report = load_json(out_path) if out_path.exists() else {}
    report.update({"clip": a.clip, "frame": a.frame, "model": MODEL, "human_boxes": len(gt)})

    def record(name, boxes, extra=None):
        s = score(gt, boxes, view_of(a.clip, a.frame))
        hits = s.pop("hits")
        # per reference box: IoU of the matching box of this variant, or null if the variant missed it
        s["per_box"] = {ids[j]: hits.get(j) for j in range(len(gt))}
        s["by_source"] = {k: {"gt": srcs.count(k), "found": sum(1 for j in hits if srcs[j] == k)} for k in ("teacher", "human", "llm")}
        extra = extra or {k: report[name][k] for k in ("usage", "cost_usd", "effort") if k in report.get(name, {})}
        report[name] = {"boxes": [[round(v, 1) for v in b] for b in boxes], "score": s, **(extra or {})}
        overlay(img, gt, boxes, s, RESULTS / f"{stem}_{name}.jpg")
        print(f"{name:14s} boxes {s['pred']:3d}  found {s['tp']:2d}/{s['gt']}  extra {s['fp']:3d}  "
              f"recall {s['recall']:.2f}  precision {s['precision']:.2f}  {s['by_distance']}  {extra or ''}")

    record("teacher_0.30", [b[:4] for b in teacher if b[4] >= 0.3])
    record("teacher_all", [b[:4] for b in teacher])
    for name in ("full", "tiles", "verify"):  # saved variants that are not rerun now are rescored
        if name not in a.run and name in report:
            record(name, report[name]["boxes"])
    for name in a.run:
        call = Caller(a.effort)
        if name == "full":
            boxes = run_full(call, img)
        elif name == "tiles":
            boxes = run_tiles(call, img, tuple(a.tile), a.zoom, a.overlap)
        else:  # verify the union of everything proposed so far
            cand = merge([b[:4] for b in teacher] + report.get("tiles", {}).get("boxes", []), 0.4)
            verdicts = run_verify(call, img, cand)
            report["verify_candidates"] = {"boxes": cand, "verdicts": verdicts}
            boxes = [b for b, v in zip(cand, verdicts) if v == "vehicle"]
        record(name, boxes, {"usage": call.usage, "cost_usd": round(call.cost(), 5), "effort": a.effort})
    variants = [k for k in ("teacher_0.30", "full", "tiles", "verify") if k in report]
    report["reference"] = {i: {"src": c, "box": [round(v, 1) for v in g]} for i, c, g in zip(ids, srcs, gt)}
    print("\nreference box   source   " + "  ".join(f"{v:>12s}" for v in variants))
    for i, c in zip(ids, srcs):
        cells = [report[v]["score"]["per_box"][i] for v in variants]
        if any(x is None for x in cells):  # only boxes some variant missed
            print(f"{i:14s}  {c:7s}  " + "  ".join(f"{'missed' if x is None else format(x, '.2f'):>12s}" for x in cells))
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("saved", out_path.relative_to(ROOT))
