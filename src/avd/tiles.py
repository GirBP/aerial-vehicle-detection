"""Cutting frames into tiles: plain grids and the YOLO tile dataset."""
from __future__ import annotations

import math
import random

import cv2

from avd.common import TILE, WORK_LONG

OVERLAP = 0.2
MIN_VISIBLE = 0.4  # keep a box cut by the tile edge only if this share of its area remains
MIN_SIDE = 3  # px at working resolution
EMPTY_KEEP = 0.2  # share of empty training tiles that stay in the dataset


def tile_origins(size: int, tile: int, overlap: float) -> list[int]:
    if size <= tile:
        return [0]
    step = int(tile * (1 - overlap))
    xs = list(range(0, size - tile, step)) + [size - tile]
    return sorted(set(xs))


def tile_grid(size: int, tile: int, min_overlap: int) -> list[int]:
    if size <= tile:
        return [0]
    n = math.ceil((size - min_overlap) / (tile - min_overlap))
    return [round(i * (size - tile) / (n - 1)) for i in range(n)]


def to_working_size(img, long: int = WORK_LONG):
    """Frame resized to the working resolution and the scale that was applied."""
    s = long / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def tile_labels(boxes: list, tx: int, ty: int) -> list[str]:
    """YOLO label lines of the boxes visible in the TILE x TILE square whose corner is at (tx, ty)."""
    lines = []
    for x1, y1, x2, y2 in boxes:
        cx1, cy1 = max(x1, tx), max(y1, ty)
        cx2, cy2 = min(x2, tx + TILE), min(y2, ty + TILE)
        if cx2 - cx1 < MIN_SIDE or cy2 - cy1 < MIN_SIDE:
            continue
        if (cx2 - cx1) * (cy2 - cy1) < MIN_VISIBLE * (x2 - x1) * (y2 - y1):
            continue
        lines.append(f"0 {((cx1 + cx2) / 2 - tx) / TILE:.6f} {((cy1 + cy2) / 2 - ty) / TILE:.6f} "
                     f"{(cx2 - cx1) / TILE:.6f} {(cy2 - cy1) / TILE:.6f}")
    return lines


def write_tiles(out, split: str, prefix: str, img, boxes: list) -> tuple[int, int]:
    """Save the tiles of one frame to out/images/<split> and out/labels/<split>; returns (tiles, boxes) written.

    Uses the global `random` state to drop empty training tiles, so the caller seeds it.
    """
    for kind in ("images", "labels"):
        (out / kind / split).mkdir(parents=True, exist_ok=True)
    H, W = img.shape[:2]
    n_tiles = n_boxes = 0
    for ty in tile_origins(H, TILE, OVERLAP):
        for tx in tile_origins(W, TILE, OVERLAP):
            lines = tile_labels(boxes, tx, ty)
            if not lines and split == "train" and random.random() > EMPTY_KEEP:
                continue
            stem = f"{prefix}_{tx}_{ty}"
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img[ty:ty + TILE, tx:tx + TILE], [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            n_tiles += 1
            n_boxes += len(lines)
    return n_tiles, n_boxes


def write_data_yaml(out, val: str):
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: {val}\nnames:\n  0: vehicle\n")
