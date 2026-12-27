"""Pictures and video frames with boxes, and the choice of the frames to show.

Vehicles are only 10-50 px wide on a 1920 px frame, so nothing may cover them: lines are thin and run just outside the box, and
all text goes to a strip added below the picture. Colours are BGR from the Okabe-Ito palette, made for colour-blind readers.
"""
from __future__ import annotations

import subprocess

import cv2
import numpy as np

from avd.metrics import match

BLUE, ORANGE, GREY, WHITE, BLACK = (233, 180, 86), (0, 159, 230), (160, 160, 160), (255, 255, 255), (0, 0, 0)
HIT, FALSE_ALARM, MISS = BLUE, ORANGE, WHITE
BAND_COLOURS = [BLUE, ORANGE]  # same order as avd.common.BAND_NAMES
LEGEND_H = 28  # px; even, because yuv420p video needs even sides


def draw_boxes(img, rows, colours, thickness: int = 1):
    """Copy of `img` with a box [x1, y1, x2, y2, ...] per row in the colour of the same index.

    A box is widened by the line thickness to leave the vehicle visible, but kept inside the frame so that no side disappears.
    """
    out = img.copy()
    h, w = img.shape[:2]
    for row, colour in zip(rows, colours, strict=True):
        x1, y1, x2, y2 = (round(float(v)) for v in row[:4])
        cv2.rectangle(out, (max(x1 - thickness, 0), max(y1 - thickness, 0)),
                      (min(x2 + thickness, w - 1), min(y2 + thickness, h - 1)), colour, thickness)
    return out


def draw_missed(img, rows, thickness: int = 1):
    """White boxes with a black rim: white alone is lost on light roads and roofs."""
    rows = list(rows)
    out = draw_boxes(img, rows, [BLACK] * len(rows), thickness + 1)
    return draw_boxes(out, rows, [MISS] * len(rows), thickness)


def add_legend(img, items):
    """New image: `img` with a strip below it that lists the (text, colour) pairs; ASCII only, as cv2 has no other glyphs."""
    strip = np.full((LEGEND_H, img.shape[1], 3), 40, np.uint8)
    x, y = 10, LEGEND_H // 2
    for text, colour in items:
        swatch = [[x, y - 5, x + 14, y + 5]]
        strip = draw_missed(strip, swatch) if colour == MISS else draw_boxes(strip, swatch, [colour], 2)
        cv2.putText(strip, text, (x + 24, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        x += 24 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] + 22
    return np.vstack([img, strip])


def compare(img, gt, pred, iou_thr: float = 0.5, thickness: int = 1):
    """Copy of `img` with hits, false alarms and misses, and the three counts.

    Hits and false alarms are drawn as the predicted box, misses as the ground-truth box. The caller applies the confidence threshold.
    Every box counts here, also beyond 400 m, where avd.metrics.evaluate ignores it: the counts describe the picture, not the score.
    The full ground truth goes on a picture of its own (side_by_side): two outlines on one small vehicle would hide it.
    """
    g = np.array([b[:4] for b in gt], float).reshape(-1, 4)
    p = np.array([b[:5] for b in pred], float).reshape(-1, 5)
    m = match(g, p, iou_thr)
    missed = [g[i] for i in range(len(g)) if i not in m]
    out = draw_boxes(img, p, [HIT if i >= 0 else FALSE_ALARM for i in m], thickness)
    out = draw_missed(out, missed, thickness)
    hits = sum(i >= 0 for i in m)
    return out, {"hits": hits, "false_alarms": len(m) - hits, "misses": len(missed)}


def side_by_side(img, gt, pred, iou_thr: float = 0.5, thickness: int = 1):
    """The same frame twice, the ground truth on the left and the predictions on the right, each with its legend; and the counts of compare()."""
    right, n = compare(img, gt, pred, iou_thr, thickness)
    left = add_legend(draw_missed(img, gt, thickness), [(f"ground truth: {len(gt)}", MISS)])
    right = add_legend(right, [(f"hit: {n['hits']}", HIT), (f"false alarm: {n['false_alarms']}", FALSE_ALARM), (f"missed: {n['misses']}", MISS)])
    return np.hstack([left, np.full((left.shape[0], 8, 3), 255, np.uint8), right]), n


def in_a_row(pictures, width: int, gap: int = 12):
    """Pictures next to each other at one height, `width` px in all, for a page where they would take too much space one below another."""
    shapes = [p.shape[1] / p.shape[0] for p in pictures]
    h = (width - gap * (len(pictures) - 1)) / sum(shapes)
    row = [cv2.resize(p, (round(h * s), round(h)), interpolation=cv2.INTER_AREA) for p, s in zip(pictures, shapes)]
    white = np.full((round(h), gap, 3), 255, np.uint8)
    out = np.hstack([x for p in row for x in (p, white)][:-1])
    return cv2.resize(out, (width, out.shape[0]), interpolation=cv2.INTER_AREA) if out.shape[1] != width else out


def video_size(width: int, height: int, long: int) -> tuple[int, int]:
    """Even size of the picture that fits, together with the legend strip, into a `long` x `long` square."""
    s = min(long / width, (long - LEGEND_H) / height)
    return round(width * s / 2) * 2, round(height * s / 2) * 2


def pick_evenly(names, n: int) -> list:
    """`n` evenly spaced items, first and last included (all of them if there are fewer): a choice nobody can make by looks."""
    if n < 2:
        raise ValueError("at least 2 frames are needed to include both the first and the last")
    if len(names) <= n:
        return list(names)
    return [names[i * (len(names) - 1) // (n - 1)] for i in range(n)]


def frame_number(t: float, fps: float, n: int) -> int:
    """Number of the extracted frame nearest to second `t` of the video.

    The fps filter of ffmpeg rounds to the nearest output slot, so at 1 fps the file 0000k.jpg shows roughly second k - 0.5.
    """
    return min(int(t * fps) + 1, n)


def write_video(frames, path, fps: float) -> int:
    """Pipe BGR frames of one even size to ffmpeg; returns how many were written."""
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise SystemExit("no frames to write")
    h, w = first.shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(path)]
    n = 1
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        p.stdin.write(first.tobytes())
        for img in frames:
            p.stdin.write(img.tobytes())
            n += 1
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, cmd)
    return n
