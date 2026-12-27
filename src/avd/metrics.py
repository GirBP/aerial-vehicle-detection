"""Range-banded detection metrics.

Conventions (also in README):
* A GT box belongs to the band given by the distance estimated from it (avd/distance.py).
* Predictions are matched greedily (by confidence) to ALL GT boxes at IoU >= 0.5.
* Matched prediction -> TP in the GT's band. If that GT is outside both bands (>400 m)
  the pair is ignored: neither TP nor FP.
* Unmatched prediction -> FP in the band given by the prediction's own box
  (ignored when its estimated distance is outside both bands).
* False alarms / min = FP / duration_minutes, duration = N_frames / fps.
  The task-sheet formula FP*60/N_frames is the same thing at fps = 1; we report both.
  Frames picked here and there (fps = None) have no duration, so only the formula is given for them.
* Time to first detection: per GT track and band, time from the first frame the track
  is in the band to the first frame it is matched while in that band. Tracks never
  detected are counted separately (not averaged in).
* AP@0.5 is a property of the ranking and needs no threshold: all predictions of all frames
  with a score of at least MIN_SCORE are sorted together, equal scores form one step, and the
  precision is interpolated at 101 recall levels. The threshold is chosen elsewhere (avd/selection.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from avd.boxes import iou_matrix
from avd.common import BAND_NAMES, MIN_SCORE
from avd.distance import View, bands_of

RECALL_LEVELS = np.linspace(0, 1, 101)


def match(gt: np.ndarray, pred: np.ndarray, iou_thr: float = 0.5) -> list[int]:
    """Greedy matching. pred rows: x1,y1,x2,y2,conf. Returns gt index per pred (-1 = unmatched)."""
    out = [-1] * len(pred)
    if len(gt) == 0 or len(pred) == 0:
        return out
    ious = iou_matrix(pred[:, :4], gt[:, :4])
    taken = set()
    for pi in np.argsort(-pred[:, 4], kind="stable"):  # equal scores keep their order: the result does not depend on the sort
        for gi in np.argsort(-ious[pi]):
            if ious[pi, gi] < iou_thr:
                break
            if gi not in taken:
                taken.add(int(gi))
                out[pi] = int(gi)
                break
    return out


@dataclass
class BandStats:
    tp: int = 0
    fn: int = 0
    fp: int = 0
    delays: list = field(default_factory=list)  # [track id, second of the first appearance in the band, delay in seconds or None if never detected]


def ttfd(delays: list) -> dict:
    """Time to first detection of tracks [id, start, delay or None]. A track that is never detected has no delay: it is counted, not averaged."""
    found = [d for *_, d in delays if d is not None]
    return {"ttfd_mean_s": float(np.mean(found)) if found else None, "ttfd_median_s": float(np.median(found)) if found else None,
            "tracks": len(delays), "tracks_never_detected": len(delays) - len(found)}


def evaluate(frames, fps: float | None, conf_thr: float, iou_thr: float = 0.5) -> dict:
    """frames: time-ordered list of dicts {"gt": [[x1,y1,x2,y2,(track_id)]...], "pred": [[x1,y1,x2,y2,conf]...],
    "view": distance.View}. fps: rate of evenly spaced frames, None for frames that are not a continuous stretch of video.

    Track ids are optional; without them time-to-first-detection is not computed.
    """
    stats = [BandStats() for _ in BAND_NAMES]
    first_seen: dict = {}  # (track, band) -> frame idx
    first_hit: dict = {}
    for fi, fr in enumerate(frames):
        gt = np.array(fr["gt"], dtype=float).reshape(-1, max(4, len(fr["gt"][0]) if fr["gt"] else 4))
        pred = np.array(fr["pred"], dtype=float).reshape(-1, 5)
        pred = pred[pred[:, 4] >= conf_thr]
        m = match(gt, pred, iou_thr)
        view = View(*fr["view"])
        gbands, pbands = bands_of(gt, view), bands_of(pred, view)
        hit = set(g for g in m if g >= 0)
        for gi, b in enumerate(gbands):
            if b is None:
                continue
            if gi in hit:
                stats[b].tp += 1
            else:
                stats[b].fn += 1
            if gt.shape[1] > 4 and fps:
                key = (int(gt[gi, 4]), b)
                first_seen.setdefault(key, fi)
                if gi in hit:
                    first_hit.setdefault(key, fi)
        for pi, gi in enumerate(m):
            if gi < 0:
                b = pbands[pi]
                if b is not None:
                    stats[b].fp += 1
    for (tid, b), f0 in first_seen.items():
        hit_at = first_hit.get((tid, b))
        stats[b].delays.append([tid, f0 / fps, None if hit_at is None else (hit_at - f0) / fps])
    n = len(frames)
    minutes = n / fps / 60.0 if fps else None
    res = {}
    for name, s in zip(BAND_NAMES, stats):
        res[name] = {
            "tp": s.tp, "fn": s.fn, "fp": s.fp, "n_gt": s.tp + s.fn,
            "detection_rate": s.tp / (s.tp + s.fn) if s.tp + s.fn else None,
            "precision": s.tp / (s.tp + s.fp) if s.tp + s.fp else None,
            "false_alarms_per_min": s.fp / minutes if minutes else None,
            "false_alarms_task_formula": s.fp * 60 / n if n else None,
            **ttfd(s.delays), "track_delays": s.delays,
        }
    res["_meta"] = {"n_frames": n, "fps": fps, "conf_thr": conf_thr, "iou_thr": iou_thr}
    return res


def totals(r: dict) -> tuple[int, int, int]:
    """tp, fp, fn of an evaluate() result over both distance bands."""
    tp, fp, fn = (sum(r[b][k] for b in BAND_NAMES) for k in ("tp", "fp", "fn"))
    return tp, fp, fn


def f1(r: dict) -> float:
    tp, fp, fn = totals(r)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def f1_at(frames, fps, thr) -> float:
    return f1(evaluate(frames, fps, thr))


class Matched(NamedTuple):
    """Every prediction with a score of at least the minimum after one matching, and the number of vehicles per band.

    A prediction is matched after all the stronger ones of its frame, so its fate does not depend on the threshold: the counts at any
    threshold and AP follow from this one table.
    """
    score: np.ndarray
    hit: np.ndarray  # True for a TP
    band: np.ndarray  # band of the vehicle for a hit, of the box itself for a false alarm; -1 = beyond both bands, ignored
    n_gt: np.ndarray  # vehicles per band


class Counts(NamedTuple):
    """tp, fp, fn as arrays [threshold, band]."""
    tp: np.ndarray
    fp: np.ndarray
    fn: np.ndarray


def matched(frames, iou_thr: float = 0.5, min_score: float = MIN_SCORE) -> Matched:
    """frames: as in evaluate(); their order does not matter."""
    rows, n_gt = [], np.zeros(len(BAND_NAMES), int)
    for fr in frames:
        gt = np.array([b[:4] for b in fr["gt"]], float).reshape(-1, 4)
        pred = np.array(fr["pred"], float).reshape(-1, 5)
        pred = pred[pred[:, 4] >= min_score]
        view = View(*fr["view"])
        gbands, pbands = bands_of(gt, view), bands_of(pred, view)
        for b in gbands:
            if b is not None:
                n_gt[b] += 1
        for p, g, own in zip(pred, match(gt, pred, iou_thr), pbands):
            band = gbands[g] if g >= 0 else own
            rows.append((p[4], g >= 0, -1 if band is None else band))
    score, hit, band = zip(*rows) if rows else ((), (), ())
    return Matched(np.array(score, float), np.array(hit, bool), np.array(band, int), n_gt)


def threshold_table(m: Matched, thresholds) -> Counts:
    """The counts of evaluate() at every threshold (score >= threshold), without matching again."""
    tp, fp = (np.array([[((m.score >= t) & (m.hit == kind) & (m.band == b)).sum() for b in range(len(BAND_NAMES))] for t in thresholds], int)
              .reshape(-1, len(BAND_NAMES)) for kind in (True, False))
    return Counts(tp, fp, m.n_gt - tp)


def ap_of(m: Matched) -> float | None:
    """AP over both bands together; None without vehicles, because then it is undefined rather than zero."""
    n = int(m.n_gt.sum())
    if n == 0:
        return None
    use = m.band >= 0
    order = np.argsort(-m.score[use], kind="stable")
    score, hit = m.score[use][order], m.hit[use][order]
    if len(score) == 0:
        return 0.0
    last = np.append(score[1:] != score[:-1], True)  # equal scores enter together: a threshold cannot separate them
    tp = np.cumsum(hit)[last]
    recall, precision = tp / n, tp / (np.flatnonzero(last) + 1)
    best = np.maximum.accumulate(precision[::-1])[::-1]  # the best precision at this recall or a higher one
    at = np.searchsorted(recall, RECALL_LEVELS - 1e-12)
    return float(np.mean(np.append(best, 0.0)[at]))


def average_precision(frames, iou_thr: float = 0.5, min_score: float = MIN_SCORE) -> float | None:
    return ap_of(matched(frames, iou_thr, min_score))


def sweep(frames, fps: float = 1.0) -> tuple[dict, float]:
    """evaluate() at the confidence thresholds 0.02, 0.04 ... 0.94 and AP. The two are independent: AP does not use the grid."""
    ap = average_precision(frames)
    return {t / 100: evaluate(frames, fps, t / 100) for t in range(2, 96, 2)}, 0.0 if ap is None else ap
