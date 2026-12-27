"""Claude as an annotator: the API client and the two stages (search on tiles, check of single candidates).

An answer that cannot be used (refusal, cut off) is counted in Caller.usage["unusable"], so a frame with lost tiles can be found.
"""
from __future__ import annotations

import base64
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import anthropic
import cv2
import numpy as np

from avd.boxes import merge
from avd.common import ROOT
from avd.tiles import tile_grid

MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50  # USD per million tokens, prompts up to 100K tokens
MAX_EDGE, MAX_VISUAL_TOKENS = 2576, 4784  # image limits of the high-resolution tier (Claude 4.7 and later)

BOXES_SCHEMA = {
    "type": "object",
    "properties": {"vehicles": {"type": "array", "items": {
        "type": "object",
        "properties": {"x1": {"type": "integer"}, "y1": {"type": "integer"},
                       "x2": {"type": "integer"}, "y2": {"type": "integer"}},
        "required": ["x1", "y1", "x2", "y2"], "additionalProperties": False}}},
    "required": ["vehicles"], "additionalProperties": False,
}
VOTES = 3
KINDS = ["car", "truck_or_bus", "motorcycle", "part_or_group", "not_vehicle", "unsure"]
KIND_SCHEMA = {"type": "object", "properties": {"kind": {"type": "string", "enum": KINDS}},
               "required": ["kind"], "additionalProperties": False}

FIND = """This image is {what} from an aerial drone video of roads, {w}x{h} pixels.

Find every motor vehicle in it: cars, vans, pickups, trucks, buses, motorcycles. Include small and distant ones \
(a car can be only {small} pixels long here), vehicles partly hidden by trees or bridges, parked vehicles, and vehicles cut by the image border.
Do not mark road markings, arrows, signs, lamp posts, shadows, buildings, containers, tanks or trees.

Return one tight box per vehicle around its body, without its shadow, in absolute pixel coordinates of this image \
(x to the right, y down, origin top left). If there are no vehicles, return an empty list."""

CHECK = """These are two copies of the same enlarged crop from an aerial drone video of roads. On the right copy a red rectangle \
marks one candidate object; the left copy shows the same place without the mark. Objects can be small and blurry.

What is inside the red rectangle? Choose one:
- "car": one car, van, pickup or SUV;
- "truck_or_bus": one truck (with its trailer) or bus;
- "motorcycle": a motorcycle, scooter or bicycle, with or without a rider;
- "part_or_group": only a part of a vehicle, or several vehicles together;
- "not_vehicle": road marking, shadow, sign, building, container, tank, vegetation, bare road or anything else;
- "unsure": the crop is too unclear to tell."""


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, sep, v = line.partition("=")
            if sep and not k.strip().startswith("#") and v.strip():
                os.environ.setdefault(k.strip(), v.strip())


def fits(w: int, h: int) -> bool:
    return (math.ceil(w / 28) * 28 <= MAX_EDGE and math.ceil(h / 28) * 28 <= MAX_EDGE
            and math.ceil(w / 28) * math.ceil(h / 28) <= MAX_VISUAL_TOKENS)


def image_block(img: np.ndarray) -> dict:
    assert fits(img.shape[1], img.shape[0]), f"image {img.shape[1]}x{img.shape[0]} would be resized by the API"
    ok, buf = cv2.imencode(".png", img)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.standard_b64encode(buf.tobytes()).decode()}}


class Caller:
    """Thin wrapper that keeps a running total of tokens."""

    def __init__(self, effort: str):
        self.client = anthropic.Anthropic(max_retries=8)  # several frames are labelled in parallel
        self.effort = effort
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "unusable": 0}

    def ask(self, img: np.ndarray, prompt: str, schema: dict) -> dict | None:
        r = self.client.messages.create(
            model=MODEL, max_tokens=16000,
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": [image_block(img), {"type": "text", "text": prompt}]}])
        self.usage["calls"] += 1
        self.usage["input_tokens"] += r.usage.input_tokens
        self.usage["output_tokens"] += r.usage.output_tokens
        if r.stop_reason != "end_turn":  # refusal or cut off: the caller gets None, the loss is counted and reported
            self.usage["unusable"] += 1
            print(f"WARNING: no usable answer from {MODEL} (stop_reason={r.stop_reason})", file=sys.stderr, flush=True)
            return None
        return json.loads(next(b.text for b in r.content if b.type == "text"))

    def cost(self) -> float:
        return (self.usage["input_tokens"] * PRICE_IN + self.usage["output_tokens"] * PRICE_OUT) / 1e6


def clean(v: dict, w: int, h: int) -> list[float] | None:
    x1, y1, x2, y2 = (float(min(max(v[a], 0), lim)) for a, lim in (("x1", w), ("y1", h), ("x2", w), ("y2", h)))
    return [x1, y1, x2, y2] if x2 - x1 >= 2 and y2 - y1 >= 2 else None


def search(call: Caller, img: np.ndarray) -> list:
    """Tiles at a zoom that makes a small car about 60 px long, plus the whole frame for vehicles larger than a tile overlap."""
    H, W = img.shape[:2]
    zoom, tile, overlap = (4, (480, 360), 60) if W <= 1920 else (2, (960, 720), 120)
    jobs = [(x, y, *tile, zoom) for y in tile_grid(H, tile[1], overlap) for x in tile_grid(W, tile[0], overlap)]
    full = 1.0
    while not fits(round(W * full), round(H * full)):
        full /= 2
    jobs.append((0, 0, W, H, full))

    def one(job):
        x, y, tw, th, z = job
        crop = cv2.resize(img[y:y + th, x:x + tw], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC if z > 1 else cv2.INTER_AREA)
        h, w = crop.shape[:2]
        whole = tw == W and th == H
        out = call.ask(crop, FIND.format(what="one frame" if whole else f"a {z}x enlarged part of one frame", w=w, h=h,
                                         small=f"{round(10 * z)}-{round(20 * z)}"), BOXES_SCHEMA)
        res = []
        for v in (out or {"vehicles": []})["vehicles"]:
            if b := clean(v, w, h):
                f = [x + b[0] / z, y + b[1] / z, x + b[2] / z, y + b[3] / z]
                cut = ((f[0] <= x + 1 and x > 0) or (f[1] <= y + 1 and y > 0)
                       or (f[2] >= x + tw - 1 and x + tw < W) or (f[3] >= y + th - 1 and y + th < H))
                # the whole-frame pass is only trusted for vehicles too large for the tile overlap
                if not cut and min(f[2] - f[0], f[3] - f[1]) >= 3 and (not whole or max(f[2] - f[0], f[3] - f[1]) >= overlap):
                    res.append(f)
        return res

    with ThreadPoolExecutor(6) as ex:
        return merge([b for res in ex.map(one, jobs) for b in res])


def check(call: Caller, img: np.ndarray, boxes: list, side: int = 448) -> list:
    """VOTES independent classifications per candidate; returns a list of kinds per box."""
    H, W = img.shape[:2]

    def one(b):
        cx, cy, s = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1])
        half = max(24.0, 1.6 * s)
        x1, y1, x2, y2 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
        k = side / max(x2 - x1, y2 - y1)
        crop = cv2.resize(img[y1:y2, x1:x2], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
        pad = int(max(6, 0.12 * s * k))  # keep the outline off the object
        marked = crop.copy()
        cv2.rectangle(marked, (int((b[0] - x1) * k) - pad, int((b[1] - y1) * k) - pad),
                      (int((b[2] - x1) * k) + pad, int((b[3] - y1) * k) + pad), (0, 0, 255), 2)
        out = call.ask(np.hstack([crop, marked]), CHECK, KIND_SCHEMA)
        return out["kind"] if out else "unsure"

    with ThreadPoolExecutor(8) as ex:
        flat = list(ex.map(one, [b for b in boxes for _ in range(VOTES)]))
    return [flat[i * VOTES:(i + 1) * VOTES] for i in range(len(boxes))]


def decide_votes(votes: list) -> str:
    """label: all votes say car or truck/bus; drop: all votes say something else; ignore: the votes disagree on that."""
    yes = sum(v in ("car", "truck_or_bus") for v in votes)
    return "label" if yes == len(votes) else "drop" if yes == 0 else "ignore"
