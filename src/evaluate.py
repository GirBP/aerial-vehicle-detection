"""Detection rate, precision and false alarms per distance band, with the frozen decision (freeze_decision.py).

  evaluate.py --decision results/final/decision.json --clips eval eval2 --out results/final     the final measurement, once
  evaluate.py --decision <a rehearsal decision> --clips A B C D --out results/rehearsal         the same code on golden frames of A-D

All clips are checked before the model is loaded: a missing file of the last clip stops the run before the first prediction. The threshold,
the frame size and NMS come from the decision file; there is no option to change them here.

The boxes of a clip are saved when the clip is complete. If the run is interrupted, the same command goes on with the clips that are missing;
finished clips are neither predicted again nor replaced, and once metrics.json exists the measurement is over.
"""
import argparse
from pathlib import Path

from avd.common import BAND_NAMES, EVAL_CLIPS, FRAMES, LABELS, load_json, sha256
from avd.control import NotReady, finished_clip, load_decision, load_detector, measured_names, preflight, save_atomic
from avd.detector import predict_frame
from avd.distance import view_of
from avd.images import read_image
from avd.metrics import average_precision, evaluate


def predict_clip(model, clip: str, d, device: str) -> dict:
    out = {}
    for name in measured_names(clip):
        boxes, s = predict_frame(model, read_image(FRAMES / clip / name), device, d.inference)
        out[name] = {"pred": boxes, "scale": s}
    return out


def frames_of(clip: str, predicted: dict) -> list[dict]:
    """Input of metrics.evaluate: reference and predictions in the pixels of the predictions."""
    labels = load_json(LABELS / f"{clip}.json")
    return [{"gt": [[v * p["scale"] for v in b[:4]] for b in labels[n]], "pred": p["pred"], "view": view_of(clip, n, p["scale"])} for n, p in predicted.items()]


def measure(frames_by_clip: dict, conf: float) -> dict:
    """Per clip and pooled. Control frames are consecutive seconds; golden frames of A-D are scattered, so they have no duration."""
    fps = {c: load_json(FRAMES / c / "meta.json")["fps"] if c in EVAL_CLIPS else None for c in frames_by_clip}
    if len(set(fps.values())) != 1:
        raise ValueError(f"clips with different frame rates cannot be pooled: {fps}")
    pooled = [f for fr in frames_by_clip.values() for f in fr]
    groups = {**frames_by_clip, "all": pooled}
    rate = next(iter(fps.values()))
    return {k: {**evaluate(fr, rate, conf), "ap50_both_bands": average_precision(fr)} for k, fr in groups.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decision", required=True, type=Path)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--check-only", action="store_true", help="run every check and stop before the model is loaded")
    a = ap.parse_args(argv)
    d = load_decision(a.decision)
    preflight(d, a.clips)
    if (a.out / "metrics.json").exists():
        raise NotReady([f"{a.out / 'metrics.json'} exists: the clips are measured once, a result is never replaced"])
    h, file = sha256(a.decision), lambda c: a.out / "predictions" / f"{c}.json"
    predicted = {c: finished_clip(file(c), c, h, d.inference, a.device, measured_names(c)) for c in a.clips}
    print(f"checked: {len(a.clips)} clips, {sum(len(measured_names(c)) for c in a.clips)} frames, threshold {d.conf}, weights {d.weights_sha256[:12]}")
    if a.check_only:
        return

    missing = [c for c in a.clips if predicted[c] is None]
    model = load_detector(d) if missing else None
    for clip in missing:
        predicted[clip] = predict_clip(model, clip, d, a.device)
        save_atomic({"clip": clip, "decision_sha256": h, "device": a.device, "inference": d.inference.as_dict(), "frames": predicted[clip]}, file(clip))
    res = {"decision_sha256": h, "conf": d.conf, "clips": measure({c: frames_of(c, predicted[c]) for c in a.clips}, d.conf)}
    save_atomic(res, a.out / "metrics.json")
    fmt = lambda v: "  N/A" if v is None else f"{v:5.2f}"
    for key, r in res["clips"].items():
        for b in BAND_NAMES:
            x = r[b]
            print(f"{key:5s} {b:9s} GT={x['n_gt']:5d} TP={x['tp']:5d} FP={x['fp']:5d} FN={x['fn']:5d} rate={fmt(x['detection_rate'])} "
                  f"prec={fmt(x['precision'])} FA/min={fmt(x['false_alarms_task_formula'])}")
        print(f"{key:5s} AP@0.5 over both bands = {fmt(r['ap50_both_bands'])}")


if __name__ == "__main__":
    try:
        main()
    except NotReady as e:
        raise SystemExit(str(e)) from None
