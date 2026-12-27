"""The rule that chooses the confidence threshold and the training variant. Written down before the paired trainings were run.

Data: predictions on the golden frames of the training clips A-D, each clip predicted by a model that has not seen it. The control clips are
never read here.

1. Threshold of a candidate: for every threshold of THRESHOLDS the TP, FP and FN of the four held-out clips are summed separately for each
   distance band, F1 is computed for each band, and the two values are averaged. The threshold with the highest mean F1 wins, one for both
   bands. Of equal ones the highest threshold is taken (fewer false alarms).
2. With several seeds the mean F1 at a threshold is averaged over the seeds; every candidate needs the same seeds, each with all four clips.
3. Candidate: the highest mean F1 at its own threshold. Of equal ones the simpler candidate wins; CANDIDATES goes from simple to complex.

The chosen value is the maximum over many thresholds and two candidates on 24 frames, so it is optimistic: it ranks candidates and is not an
independent test.
"""
from __future__ import annotations

import numpy as np

from avd.common import BAND_NAMES, TRAIN_CLIPS
from avd.metrics import ap_of, matched, threshold_table

THRESHOLDS = [t / 100 for t in range(1, 100)]
CANDIDATES = ["control", "kd"]  # from simple to complex: kd needs a teacher and adapters during training
EPS = 1e-9


def f1_per_band(tp, fp, fn) -> np.ndarray:
    """Arrays [threshold, band] -> F1; 0 where nothing was found."""
    tp, fp, fn = (np.asarray(v, float) for v in (tp, fp, fn))
    return np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=tp > 0)


def require_all_clips(frames_by_clip: dict):
    if set(frames_by_clip) != set(TRAIN_CLIPS):
        raise ValueError(f"the rule needs the held-out clips {TRAIN_CLIPS}, got {sorted(frames_by_clip)}")


def score(frames_by_seed: dict) -> dict:
    """frames_by_seed: {seed: {held-out clip: frames of metrics.evaluate}}. Mean band F1 at every threshold and the best threshold."""
    if not frames_by_seed:
        raise ValueError("no seed is complete")
    curves, seeds = [], sorted(frames_by_seed)
    for s in seeds:
        require_all_clips(frames_by_seed[s])
        counts = threshold_table(matched([f for c in TRAIN_CLIPS for f in frames_by_seed[s][c]]), THRESHOLDS)
        curves.append(f1_per_band(*counts).mean(1))
    curve = np.mean(curves, axis=0)
    best = max(i for i, v in enumerate(curve) if v >= curve.max() - EPS)
    return {"seeds": seeds, "conf": THRESHOLDS[best], "mean_band_f1": float(curve[best]), "curve": [round(float(v), 6) for v in curve]}


def report(frames_by_seed: dict, conf: float) -> dict:
    """The numbers at one threshold, averaged over seeds: counts, recall and precision per band and per clip, and AP."""
    out = {"conf": conf, "bands": {}, "clips": {}}
    pooled = {s: matched([f for c in TRAIN_CLIPS for f in d[c]]) for s, d in frames_by_seed.items()}
    out["ap"] = {s: ap_of(m) for s, m in pooled.items()}
    for name, tables in [("bands", pooled)] + [(c, {s: matched(d[c]) for s, d in frames_by_seed.items()}) for c in TRAIN_CLIPS]:
        rows, n = {}, len(tables)
        counts = [threshold_table(m, [conf]) for m in tables.values()]
        for b, band in enumerate(BAND_NAMES):
            tp, fp, fn = (sum(int(getattr(c, k)[0, b]) for c in counts) for k in ("tp", "fp", "fn"))
            rows[band] = {"tp": tp / n, "fp": fp / n, "fn": fn / n, "gt": (tp + fn) / n, "detection_rate": tp / (tp + fn) if tp + fn else None,
                          "precision": tp / (tp + fp) if tp + fp else None, "f1": float(np.mean([f1_per_band(*c)[0, b] for c in counts]))}
        if name == "bands":
            out["bands"] = rows
        else:
            out["clips"][name] = {"bands": rows, "ap": {s: ap_of(m) for s, m in tables.items()}}
    out["mean_band_f1"] = float(np.mean([r["f1"] for r in out["bands"].values()]))
    return out


def choose(candidates: dict) -> dict:
    """candidates: {name of CANDIDATES: {seed: {clip: frames}}}. The winner, its threshold, and every candidate at the threshold of the control."""
    unknown = set(candidates) - set(CANDIDATES)
    if unknown or not candidates:
        raise ValueError(f"candidates must be some of {CANDIDATES}, got {sorted(candidates)}")
    if len({tuple(sorted(c)) for c in candidates.values()}) != 1:
        raise ValueError(f"candidates have different seeds: { {n: sorted(c) for n, c in candidates.items()} }")
    order = [n for n in CANDIDATES if n in candidates]
    scores = {n: score(candidates[n]) for n in order}
    winner = order[0]
    for n in order[1:]:
        if scores[n]["mean_band_f1"] > scores[winner]["mean_band_f1"] + EPS:
            winner = n
    common = scores[order[0]]["conf"]
    return {"rule": __doc__, "winner": winner, "conf": scores[winner]["conf"], "scores": scores, "common_conf": common,
            "at_own_threshold": {n: report(candidates[n], scores[n]["conf"]) for n in order},
            "at_common_threshold": {n: report(candidates[n], common) for n in order}}
