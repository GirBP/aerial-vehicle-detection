"""Compare detectors on the golden frames (hand-checked, never trained on in the holdout dataset).

Whole frame at the working resolution, the same inference as evaluate.py. For every model: the confidence threshold with
the best F1 over both distance bands, the metrics per band at that threshold, per clip, and a threshold-free score
(mean of the F1 over all thresholds is not used; `ap` is the area under the precision-recall curve over both bands).
The eval clip is never read here.
"""
import argparse

from ultralytics import YOLO

from avd.common import BAND_NAMES, TRAIN_CLIPS, save_json
from avd.detector import count_params, golden_frames
from avd.metrics import evaluate, f1, sweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    out = {}
    for w in a.weights:
        model = YOLO(w)
        per_clip = {}
        for clip in TRAIN_CLIPS:
            fr = golden_frames(model, clip, a.device)
            per_clip[clip] = fr
        frames = [f for fr in per_clip.values() for f in fr]
        res, area = sweep(frames)
        thr = max(res, key=lambda t: f1(res[t]))
        best = res[thr]
        out[w] = {"params": count_params(model.model), "conf": thr, "f1": round(f1(best), 4), "ap": round(area, 4),
                  "bands": {b: {k: best[b][k] for k in ("tp", "fn", "fp", "n_gt", "detection_rate", "precision", "false_alarms_per_min")} for b in BAND_NAMES},
                  "clips": {c: {b: {k: v[b][k] for k in ("tp", "fn", "fp")} for b in BAND_NAMES}
                            for c, fr in per_clip.items() for v in [evaluate(fr, 1.0, thr)]}}
        x = out[w]
        print(f"{w.split('runs/')[-1]:34s} conf {thr:.2f} F1 {x['f1']:.3f} AP {x['ap']:.3f} | " + " | ".join(
            f"{b} rate {x['bands'][b]['detection_rate']:.2f} prec {x['bands'][b]['precision'] or 0:.2f} fp {x['bands'][b]['fp']}" for b in BAND_NAMES), flush=True)
        save_json(out, a.out)


if __name__ == "__main__":
    main()
