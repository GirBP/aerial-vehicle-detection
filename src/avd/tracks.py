"""Tracks on densely sampled frames, for time to first detection.

Reviewed boxes exist once per second, which is too coarse to time a detection. A big teacher model with a tracker therefore runs on
about 10 frames per second (build_tracks.py), and here its track numbers are transferred to the reviewed boxes. Only a track that a
human confirmed in at least one reviewed frame counts, so false tracks of the teacher do not become vehicles.

Frames are named by their index in the video, an int. JSON turns such keys into strings: convert them back after loading.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from avd.boxes import iou_matrix
from avd.common import BAND_NAMES
from avd.distance import View, bands_of
from avd.metrics import match

THUMB_LONG = 96
MAX_DIFF = 5.0  # grey levels: JPEG noise mostly averages out in a thumbnail, another scene differs by tens


def video_frames(path: str | Path, wanted: Iterable[int] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """(index, image) for the wanted frames, or for all of them. Reads in order: seeking in a compressed video can land on another frame."""
    todo = None if wanted is None else set(wanted)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)  # the decoder that extract_frames.py uses
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot read video {path}")
    try:
        i = 0
        while (todo is None or todo) and cap.grab():
            if todo is None or i in todo:
                ok, img = cap.retrieve()
                if not ok:
                    raise ValueError(f"cannot decode frame {i} of {path}")
                yield i, img
                if todo is not None:
                    todo.discard(i)
            i += 1
    finally:
        cap.release()
    if todo:
        raise ValueError(f"{path} ended after {i} frames, before frames {sorted(todo)[:5]}")


def thumb(img: np.ndarray) -> np.ndarray:
    """Small grey copy: averaging removes JPEG noise and keeps the position of the scene, which is what tells frames apart."""
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = THUMB_LONG / max(grey.shape)
    size = tuple(max(1, round(v * s)) for v in grey.shape[::-1])
    return cv2.resize(grey, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def locate(reviewed_thumbs, video_thumbs) -> list[int]:
    """Index in the video of every reviewed frame, found by picture.

    The fps filter of ffmpeg takes a frame near the middle of each second, so the index cannot be computed as k * fps.
    """
    video, out = np.stack(video_thumbs), []
    for k, t in enumerate(reviewed_thumbs):
        if t.shape != video.shape[1:]:
            raise ValueError(f"reviewed frame {k} has another shape than the video: {t.shape} and {video.shape[1:]}")
        diff = np.abs(video - t).mean(axis=(1, 2))
        best = int(np.argmin(diff))
        if diff[best] > MAX_DIFF:
            raise ValueError(f"reviewed frame {k} is not in the video: the closest frame {best} differs by {diff[best]:.1f} grey levels")
        if out and best <= out[-1]:
            raise ValueError(f"reviewed frames are out of order: frame {k} is at {best}, the one before it at {out[-1]}")
        out.append(best)
    return out


def dense_indices(located: list[int], n_native: int, step: int) -> list[int]:
    """Every step-th frame, starting so that all reviewed frames are among them: labels transfer only within one and the same frame.

    Reviewed frames were sampled at a constant rate, so the gaps between them differ by one frame at most. A larger difference means
    that `locate` took a similar neighbour; if it is off by a multiple of `step`, the residues alone would not show it.
    """
    residues = {i % step for i in located}
    if len(residues) != 1:
        raise ValueError(f"no uniform sampling with step {step} contains all reviewed frames: residues {sorted(residues)}, try another fps")
    if max(located) >= n_native:
        raise ValueError(f"reviewed frame {max(located)} is beyond the video of {n_native} frames")
    gaps = np.diff(located)
    if len(gaps) and gaps.max() - gaps.min() > 1:
        raise ValueError(f"reviewed frames are not evenly spaced: gaps from {gaps.min()} to {gaps.max()} frames, one of them is found wrongly")
    return list(range(residues.pop(), n_native, step))


def without_doubles(boxes, conf, iou_thr: float = 0.5) -> list[int]:
    """Indices of the boxes that stay when the weaker of two overlapping ones goes, whatever their classes; in the original order.

    Two boxes on one vehicle become two tracks. Both can be confirmed, in different reviewed frames, but the detector gives the vehicle
    one box, so the second track would count as never detected. The threshold is the IoU at which metrics.match accepts a pair.
    """
    b, keep = np.asarray(boxes, float).reshape(-1, 4), []
    ious = iou_matrix(b, b)
    for i in np.argsort(-np.asarray(conf, float), kind="stable"):
        if all(ious[i, k] < iou_thr for k in keep):
            keep.append(int(i))
    return sorted(keep)


def give_ids(labels: dict, frame_of: dict, tracks: dict, iou_thr: float = 0.5) -> dict:
    """Reviewed rows [x1, y1, x2, y2, conf, class, track id], with the ids of the teacher boxes [..., class, id] of the same frame.

    A box without a teacher partner gets its own negative id, so it can never be confused with a track. An id already in the 7th
    value of a reviewed row is replaced: it comes from another tracker. A frame missing from `tracks` is a KeyError, not an empty frame.
    """
    out, free = {}, -1
    for name in sorted(labels):
        rows, teacher = labels[name], tracks[frame_of[name]]
        gt = np.array([r[:4] for r in rows], float).reshape(-1, 4)
        pred = np.array([r[:5] for r in teacher], float).reshape(-1, 5)
        ids = {g: int(teacher[p][6]) for p, g in enumerate(match(gt, pred, iou_thr)) if g >= 0}
        out[name] = []
        for g, r in enumerate(rows):
            if g not in ids:
                ids[g], free = free, free - 1
            out[name].append([*r[:6], ids[g]])
    return out


def confirmed(labels_with_ids: dict) -> set[int]:
    """Tracks that lie on a reviewed box in at least one frame."""
    return {r[6] for rows in labels_with_ids.values() for r in rows if r[6] >= 0}


def coverage(labels_with_ids: dict, views: dict) -> dict:
    """Per band, how many reviewed boxes there are and how many of them got a track. `views`: {name: View in native pixels}."""
    out = {b: {"reviewed_boxes": 0, "with_track": 0} for b in BAND_NAMES}
    for name, rows in labels_with_ids.items():
        for r, b in zip(rows, bands_of(rows, views[name])):
            if b is not None:
                out[BAND_NAMES[b]]["reviewed_boxes"] += 1
                out[BAND_NAMES[b]]["with_track"] += r[6] >= 0
    for s in out.values():
        s["coverage"] = s["with_track"] / s["reviewed_boxes"] if s["reviewed_boxes"] else None
    return out


def dense_frames(tracks: dict, ids: set[int], preds: dict, views: dict[int, View]) -> list[dict]:
    """Time-ordered input of metrics.evaluate: teacher boxes of the tracks `ids` as ground truth, detector boxes as predictions.

    preds: {index: (boxes, scale)} as predict_frame returns them; views: {index: View in the pixels of the predictions}.
    Of the result of evaluate() ONLY the time and track fields (ttfd_*, tracks, tracks_never_detected) are meaningful. Vehicles that
    the teacher did not track are absent from this ground truth, so a correct detection of one looks like a false alarm here.
    """
    out = []
    for i in sorted(tracks):
        boxes, s = preds[i]
        out.append({"gt": [[*(v * s for v in r[:4]), int(r[6])] for r in tracks[i] if int(r[6]) in ids], "pred": boxes, "view": views[i]})
    return out
