"""Auto-fit a rough box to the object under it (used by review_app.py).

A box is an unrotated rectangle [x1, y1, x2, y2] plus an angle in degrees: the rectangle is
turned around its centre, positive angles go clockwise on screen (y points down).
"""
from __future__ import annotations

import math
import threading
from pathlib import Path

import cv2
import numpy as np


def corners(box: list[float], angle: float = 0.0) -> np.ndarray:
    """Four corners of a rotated box, shape (4, 2)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    w, h = box[2] - box[0], box[3] - box[1]
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[cx + x * c - y * s, cy + x * s + y * c]
                     for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))])


def enclosing(box: list[float], angle: float, width: float, height: float) -> list[float]:
    """Axis-aligned box around a rotated one, clipped to the image."""
    p = corners(box, angle)
    return [float(max(0.0, p[:, 0].min())), float(max(0.0, p[:, 1].min())),
            float(min(width, p[:, 0].max())), float(min(height, p[:, 1].max()))]


def normalize(cx: float, cy: float, w: float, h: float, angle: float) -> tuple[list[float], float]:
    """Same rectangle with the angle folded into (-45, 45] by swapping width and height."""
    angle = (angle + 180.0) % 360.0 - 180.0
    while angle > 45.0:
        angle, w, h = angle - 90.0, h, w
    while angle <= -45.0:
        angle, w, h = angle + 90.0, h, w
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], angle


def snap_box(img: np.ndarray, box: list[float], angle: float = 0.0, oriented: bool = False,
             grow: float = 0.2) -> tuple[list[float], float, bool]:
    """Fit a box to the object with GrabCut seeded by the box itself.

    The box may shrink freely and grow by at most `grow` of its longer side per edge.
    With `oriented` the result is the tightest rotated rectangle, otherwise an upright one.
    Returns (box, angle, True) or the input and False when the result looks unreliable.
    """
    H, W = img.shape[:2]
    w, h = box[2] - box[0], box[3] - box[1]
    if w < 2 or h < 2:
        return box, angle, False
    side = max(w, h)
    g = max(2.0, grow * side)  # the object may stick out of the box by this much
    m = max(6.0, side)  # background context around it
    limit = corners([box[0] - g, box[1] - g, box[2] + g, box[3] + g], angle)
    cx1, cy1 = int(max(0, math.floor(limit[:, 0].min() - m))), int(max(0, math.floor(limit[:, 1].min() - m)))
    cx2, cy2 = int(min(W, math.ceil(limit[:, 0].max() + m))), int(min(H, math.ceil(limit[:, 1].max() + m)))
    crop = img[cy1:cy2, cx1:cx2]
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return box, angle, False
    k = float(np.clip(96.0 / side, 0.1, 8.0))  # work at ~96 px object size, whatever the real size
    crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)

    def poly(pts: np.ndarray) -> np.ndarray:
        return np.round((pts - [cx1, cy1]) * k).astype(np.int32)

    bcx, bcy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    core_box = [bcx - 0.2 * w, bcy - 0.2 * h, bcx + 0.2 * w, bcy + 0.2 * h]
    mask = np.full(crop.shape[:2], cv2.GC_BGD, np.uint8)
    lim = np.zeros(crop.shape[:2], np.uint8)
    core = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(lim, [poly(limit)], 1)
    cv2.fillPoly(core, [poly(corners(core_box, angle))], 1)
    mask[lim > 0] = cv2.GC_PR_BGD
    cv2.fillPoly(mask, [poly(corners(box, angle))], cv2.GC_PR_FGD)
    mask[core > 0] = cv2.GC_FGD
    if not core.any() or not (mask == cv2.GC_BGD).any():
        return box, angle, False
    try:
        cv2.grabCut(crop, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return box, angle, False
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    r = max(1, int(round(min(w, h) * k * 0.12)))  # drops lane markings and other thin things
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, lab = cv2.connectedComponents(fg, connectivity=8)
    if n < 2:
        return box, angle, False
    votes = np.bincount(lab[core > 0], minlength=n)
    votes[0] = 0
    if votes.max() == 0:
        return box, angle, False
    comp = (lab == int(votes.argmax())).astype(np.uint8)
    ring = lim - cv2.erode(lim, np.ones((5, 5), np.uint8))
    touches = bool((comp & ring).any())  # ran into the growth limit: probably leaked into a neighbour

    pts = cv2.findNonZero(comp)
    x, y, bw, bh = cv2.boundingRect(pts)
    nb = [cx1 + x / k, cy1 + y / k, cx1 + (x + bw) / k, cy1 + (y + bh) / k]
    na = 0.0
    if oriented:
        (rcx, rcy), (rw, rh), ra = cv2.minAreaRect(pts)
        bp = cv2.boxPoints(((rcx, rcy), (rw, rh), ra))
        e1, e2 = bp[1] - bp[0], bp[2] - bp[1]
        l1, l2 = (float(np.hypot(*e1)) + 1) / k, (float(np.hypot(*e2)) + 1) / k  # +1: pixel centres -> pixel edges
        # an angle is only meaningful for a clearly elongated object that is more than a few pixels wide
        if min(l1, l2) >= 4.0 and max(l1, l2) / min(l1, l2) >= 1.25:
            c = bp.mean(axis=0)
            nb, na = normalize(cx1 + (float(c[0]) + 0.5) / k, cy1 + (float(c[1]) + 0.5) / k, l1, l2,
                               math.degrees(math.atan2(float(e1[1]), float(e1[0]))))
    area = (nb[2] - nb[0]) * (nb[3] - nb[1])
    ok = 0.3 * w * h <= area <= 1.6 * w * h and not (touches and area > 1.25 * w * h)
    if not ok:
        return box, angle, False
    if na == 0.0:
        nb = [max(0.0, nb[0]), max(0.0, nb[1]), min(float(W), nb[2]), min(float(H), nb[3])]
    return [round(v, 2) for v in nb], round(na, 1), True


def _click_seg(img: np.ndarray, x: float, y: float, hint: float, pf: float, oriented: bool):
    R, iters = 1.5, 4
    H, W = img.shape[:2]
    r = float(np.clip(R * hint, 10, 140))
    x1, y1, x2, y2 = int(max(0, x - r)), int(max(0, y - r)), int(min(W, x + r + 1)), int(min(H, y + r + 1))
    crop = img[y1:y2, x1:x2]
    if min(crop.shape[:2]) < 8:
        return None
    k = float(np.clip(64.0 / hint, 0.2, 8.0))
    crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    h, w = crop.shape[:2]
    cx, cy = int(round((x - x1) * k)), int(round((y - y1) * k))
    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    cv2.circle(mask, (cx, cy), int(round(r * k * 0.92)), cv2.GC_PR_BGD, -1)
    cv2.circle(mask, (cx, cy), max(3, int(round(pf * hint * k))), cv2.GC_PR_FGD, -1)
    cv2.circle(mask, (cx, cy), max(2, int(round(0.1 * hint * k))), cv2.GC_FGD, -1)
    if not (mask == cv2.GC_BGD).any():
        mask[[0, -1], :] = cv2.GC_BGD
        mask[:, [0, -1]] = cv2.GC_BGD
    try:
        cv2.grabCut(crop, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    rr = max(1, int(round(hint * k * 0.05)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1)))
    n, lab = cv2.connectedComponents(fg, connectivity=8)
    if n < 2 or lab[cy, cx] == 0:
        return None
    comp = (lab == lab[cy, cx]).astype(np.uint8)
    pts = cv2.findNonZero(comp)
    bx, by, bw, bh = cv2.boundingRect(pts)
    edge = bx <= 1 or by <= 1 or bx + bw >= w - 1 or by + bh >= h - 1
    nb = [x1 + bx / k, y1 + by / k, x1 + (bx + bw) / k, y1 + (by + bh) / k]
    na = 0.0
    if oriented:
        (rcx, rcy), (rw, rh), ra = cv2.minAreaRect(pts)
        bp = cv2.boxPoints(((rcx, rcy), (rw, rh), ra))
        e1, e2 = bp[1] - bp[0], bp[2] - bp[1]
        l1, l2 = (float(np.hypot(*e1)) + 1) / k, (float(np.hypot(*e2)) + 1) / k
        if min(l1, l2) >= 4.0 and max(l1, l2) / min(l1, l2) >= 1.25:
            c = bp.mean(axis=0)
            nb, na = normalize(x1 + (float(c[0]) + 0.5) / k, y1 + (float(c[1]) + 0.5) / k, l1, l2, math.degrees(math.atan2(float(e1[1]), float(e1[0]))))
    side = max(nb[2] - nb[0], nb[3] - nb[1])
    small = min(nb[2] - nb[0], nb[3] - nb[1])
    fill = comp.sum() / k / k / max(1e-6, (nb[2] - nb[0]) * (nb[3] - nb[1]))
    return nb, na, dict(edge=edge, side=side, small=small, fill=fill)


def click_box(img: np.ndarray, x: float, y: float, hint: float, oriented: bool = True) -> tuple[list[float], float, bool]:
    """Box around the object under a clicked point. `hint` is the expected longer side in pixels (size of neighbours).

    GrabCut seeded by discs around the click: a small sure-foreground one, a probable-foreground one of radius pf*hint,
    background outside 1.5*hint. Several pf are tried; a result is taken when it is compact, not cut by the window and
    not much larger than the hint. Otherwise a plain hint-sized rectangle comes back with False.
    """
    hint = float(np.clip(hint, 6.0, 90.0))
    for pf in (0.45, 0.3, 0.6):
        o = _click_seg(img, x, y, hint, pf, oriented)
        if not o:
            continue
        nb, na, q = o
        if q["edge"] or q["side"] > 2.2 * hint or q["small"] < 3 or q["fill"] < 0.5:
            continue
        return [round(float(v), 2) for v in nb], round(float(na), 1), True
    h = hint / 2
    return [round(x - h, 2), round(y - 0.6 * h, 2), round(x + h, 2), round(y + 0.6 * h, 2)], 0.0, False


_SEG_LOCK = threading.Lock()
_SEG = None  # (model, device)


def _seg_model():
    """MobileSAM, loaded once. It segments whatever a box points at, so the teacher box is the prompt."""
    global _SEG
    with _SEG_LOCK:
        if _SEG is None:
            import torch
            from ultralytics import SAM
            w = Path(__file__).resolve().parent.parent / "weights" / "mobile_sam.pt"
            if not w.exists():
                raise FileNotFoundError(f"{w} is missing")
            _SEG = (SAM(str(w)), "mps" if torch.backends.mps.is_available() else "cpu")
        return _SEG


def _shadow_points(crop: np.ndarray, bx1: int, by1: int, bx2: int, by2: int):
    """A point on the vehicle body and a point on the far end of its cast shadow, or None when either is unclear.

    Shadow is guessed from one image: darker than the lit ground around the box, with the ground's chromaticity.
    The points only steer the segmenter (include / exclude); they do not decide the box themselves.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(crop, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    inside = np.zeros(lab.shape[:2], bool)
    inside[by1:by2, bx1:bx2] = True
    if inside.all() or not inside.any():
        return None
    L = lab[..., 0]
    lit = ~inside & (L >= np.percentile(L[~inside], 40))  # the ring also holds shadow and neighbours
    Lg, Ag, Bg = np.median(L[lit]), np.median(lab[..., 1][lit]), np.median(lab[..., 2][lit])
    chroma = np.hypot(lab[..., 1] - Ag, lab[..., 2] - Bg)
    # a shadow is lit by the sky only: on coloured ground (sand) it turns bluish, so b may drop but not rise
    db = lab[..., 2] - Bg
    shadow = inside & (L < 0.78 * Lg) & (L > 0.25 * Lg) & (np.abs(lab[..., 1] - Ag) <= 8) & (db <= 4) & (db >= -24)
    body = inside & ~shadow & ~((np.abs(L - Lg) <= 0.14 * Lg + 6) & (chroma <= 9))
    if body.sum() <= 0.1 * inside.sum() or shadow.sum() <= 0.05 * inside.sum():
        return None

    def deepest(m: np.ndarray):
        d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
        y, x = np.unravel_index(int(d.argmax()), d.shape)
        return [int(x), int(y)], float(d.max())

    pos, r = deepest(body)
    if r < 3:
        return None
    # the far end of the shadow: a dark roof next to the body is not picked, the tip of the cast shadow is
    ys, xs = np.nonzero(shadow)
    d = np.hypot(xs - pos[0], ys - pos[1])
    far = np.zeros_like(shadow)
    k = d >= np.percentile(d, 70)
    far[ys[k], xs[k]] = True
    neg, r = deepest(far)
    return [pos, neg] if r >= 2 else None


def tighten_boxes(img: np.ndarray, boxes: list[list[float]]) -> list[tuple[list[float], bool]]:
    """Shrink upright boxes to the vehicle body: each box (plus a body and a shadow point when a cast shadow is
    visible) prompts the segmenter, the mask's extent is the new box.

    A box can only shrink, by at most half per side; small boxes and those that would barely move come back unchanged.
    """
    model, device = _seg_model()
    H, W = img.shape[:2]
    out = []
    for box in boxes:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        side = max(w, h)
        if side < 24:
            out.append((box, False))
            continue
        g = 0.35 * side  # context around the box
        cx1, cy1, cx2, cy2 = int(max(0, x1 - g)), int(max(0, y1 - g)), int(min(W, x2 + g)), int(min(H, y2 + g))
        crop = img[cy1:cy2, cx1:cx2]
        prompt = {"bboxes": [[x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]]}
        pts = _shadow_points(crop, int(x1 - cx1), int(y1 - cy1), int(x2 - cx1), int(y2 - cy1))
        if pts:
            prompt.update(points=[pts], labels=[[1, 0]])
        try:
            r = model.predict(crop, verbose=False, device=device, **prompt)[0]
            if r.masks is None or not len(r.masks.data):
                raise ValueError("no mask")
            m = r.masks.data[0].cpu().numpy().astype(np.uint8)
        except Exception:  # one bad crop must not lose the rest of the frame
            out.append((box, False))
            continue
        if m.shape != crop.shape[:2]:
            m = cv2.resize(m, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
        m[:int(y1 - cy1)] = 0
        m[int(math.ceil(y2 - cy1)):] = 0
        m[:, :int(x1 - cx1)] = 0
        m[:, int(math.ceil(x2 - cx1)):] = 0
        n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n < 2:
            out.append((box, False))
            continue
        bx, by, bw, bh = st[1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])), :4]
        nb = [max(x1, cx1 + bx), max(y1, cy1 + by), min(x2, cx1 + bx + bw), min(y2, cy1 + by + bh)]
        if nb[2] - nb[0] < 0.5 * w or nb[3] - nb[1] < 0.5 * h or max(abs(u - v) for u, v in zip(nb, box)) < 0.04 * side:
            out.append((box, False))
            continue
        out.append(([round(float(v), 2) for v in nb], True))
    return out
