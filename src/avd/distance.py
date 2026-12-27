"""Distance to a vehicle from the size and the shape of its box (assumptions and checks: docs/distance.md).

A vehicle is a 4.5 x 1.8 x 1.5 m block standing on flat ground. The camera tilt and the row of the box give the angle at which
it is seen from above; the height/width ratio of the box gives its heading; the two together give the size that is really visible.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from avd.common import BANDS, FRAMES, load_json

HFOV_DEG = 73.0  # FOV along the LONG side of the frame (typical DJI 24 mm-equiv lens)
VEHICLE_M = (4.5, 1.8, 1.5)  # length, width, height
# Camera tilt below the horizon in degrees: one value for a clip, or {frame number: value} with linear interpolation in between.
# Found from the horizon and from how fast the road narrows; never from detector results.
TILT_DEG = {"A": 35.0, "B": 7.0, "C": {1: 55.0, 4: 42.0, 7: 28.0, 9: 20.0, 11: 11.0, 14: -1.0, 17: -12.0}, "D": 90.0, "eval": 70.0,
            "eval2": {1: 35.3, 14: 35.3, 28: 19.3}}  # horizon of frame 28 and the shift of the scene between frames
MIN_VIEW_DEG = 1.0  # boxes at or above the horizon (hills, high vehicles) are treated as seen almost from the side
HEADINGS = np.radians(np.arange(91.0))  # 0 = along the line of sight, 90 = across it


class View(NamedTuple):
    """Frame size in the pixel units of the boxes, and the camera tilt. A plain list in JSON."""
    width: float
    height: float
    tilt: float


def tilt_of(clip: str, frame: int) -> float:
    t = TILT_DEG[clip]
    return float(np.interp(frame, list(t), list(t.values()))) if isinstance(t, dict) else t


@lru_cache(maxsize=None)
def frame_size(clip: str) -> tuple[int, int]:
    m = load_json(FRAMES / clip / "meta.json")
    return m["width"], m["height"]


def view_of(clip: str, name: str, scale: float = 1.0) -> View:
    """View of a frame file such as 00007.jpg; `scale` is the scale native -> units of the boxes."""
    w, h = frame_size(clip)
    return View(w * scale, h * scale, tilt_of(clip, int(Path(name).stem)))


def focal_px(view: View) -> float:
    return max(view.width, view.height) / 2 / np.tan(np.radians(HFOV_DEG) / 2)


def distances(boxes, view: View) -> np.ndarray:
    """Distance in metres for boxes [x1, y1, x2, y2, ...]."""
    b = np.asarray([x[:4] for x in boxes], float).reshape(-1, 4)
    f, (length, width, height) = focal_px(view), VEHICLE_M
    w, h = np.maximum(b[:, 2] - b[:, 0], 1e-6), np.maximum(b[:, 3] - b[:, 1], 1e-6)
    row = np.degrees(np.arctan(((b[:, 1] + b[:, 3]) / 2 - view.height / 2) / f))
    down = np.radians(np.clip(view.tilt + row, MIN_VIEW_DEG, 90.0))[:, None]
    seen_w = length * np.sin(HEADINGS) + width * np.cos(HEADINGS)  # metres, for every heading
    seen_h = (length * np.cos(HEADINGS) + width * np.sin(HEADINGS)) * np.sin(down) + height * np.cos(down)
    best = np.argmin(np.abs(np.log(seen_h / seen_w) - np.log(h / w)[:, None]), axis=1)
    return f * np.sqrt(seen_w[best] * seen_h[np.arange(len(b)), best] / (w * h))


def band_of(d: float) -> int | None:
    for i, (lo, hi) in enumerate(BANDS):
        if lo <= d < hi:
            return i
    return None  # beyond 400 m -> ignore region


def bands_of(boxes, view: View) -> list[int | None]:
    return [band_of(d) for d in distances(boxes, view)]
