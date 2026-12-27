"""Why a detector misses a vehicle or raises a false alarm: one kind for every reference vehicle and every false alarm of a frame.

This reads a finished measurement. Nothing here may choose a threshold, a model or a setting: the control clips have been opened by then.

The counts agree with metrics.evaluate at the same threshold: "found" vehicles are its TP, the other kinds together its FN, and the
false alarms its FP.
"""
from __future__ import annotations

import numpy as np

from avd.boxes import iou_matrix
from avd.common import MIN_SCORE
from avd.distance import View, bands_of, distances
from avd.metrics import match

FOUND = "found"
MISS_KINDS = ("below threshold", "inexact box", "nothing")
FALSE_KINDS = ("on a vehicle", "background")
NEAR_IOU = 0.1  # a box that overlaps a vehicle this much is drawn on it, though too loosely to count


def explain(frame: dict, conf: float, iou_thr: float = 0.5) -> tuple[list[dict], list[dict]]:
    """(vehicles, false alarms) of one frame of metrics.evaluate, only those inside the distance bands.

    vehicle:     {"band", "distance" in metres, "width", "height" and "long_side" in the pixels of the frame, "kind"}
                 found            a box above the threshold matches it
                 below threshold  a box matches it, but its score is under the threshold
                 inexact box      a box above the threshold lies on it with an IoU from NEAR_IOU up to the matching threshold
                 nothing          the detector gave no box for it at all
    false alarm: {"band", "kind"}: on a vehicle (a second or a loose box, IoU of at least NEAR_IOU with a reference box) or background
    """
    gt = np.array([b[:4] for b in frame["gt"]], float).reshape(-1, 4)
    pred = np.array(frame["pred"], float).reshape(-1, 5)
    pred = pred[pred[:, 4] >= MIN_SCORE]
    strong = pred[pred[:, 4] >= conf]
    view = View(*frame["view"])
    hit, weak_hit = (set(g for g in match(gt, p, iou_thr) if g >= 0) for p in (strong, pred))
    ious = iou_matrix(strong[:, :4], gt) if len(strong) and len(gt) else np.zeros((len(strong), len(gt)))
    vehicles = []
    for g, (band, d) in enumerate(zip(bands_of(gt, view), distances(gt, view))):
        if band is None:
            continue
        kind = FOUND if g in hit else MISS_KINDS[0] if g in weak_hit else MISS_KINDS[1] if len(strong) and ious[:, g].max() >= NEAR_IOU else MISS_KINDS[2]
        w, h = float(gt[g, 2] - gt[g, 0]), float(gt[g, 3] - gt[g, 1])
        vehicles.append({"band": band, "distance": float(d), "width": w, "height": h, "long_side": max(w, h), "kind": kind})
    false = [{"band": band, "kind": FALSE_KINDS[0] if len(gt) and ious[p].max() >= NEAR_IOU else FALSE_KINDS[1]}
             for p, (g, band) in enumerate(zip(match(gt, strong, iou_thr), bands_of(strong, view))) if g < 0 and band is not None]
    return vehicles, false


def best_possible_iou(width: float, height: float, limit: float) -> float:
    """The IoU that a box with sides of at most `limit` can reach with a vehicle of this size, when it is placed as well as possible."""
    return min(width, limit) * min(height, limit) / (width * height)
