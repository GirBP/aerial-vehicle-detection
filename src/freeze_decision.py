"""Freeze everything the final measurement depends on: weights, threshold, inference, code, reference boxes, videos, tracks.

  freeze_decision.py                                   -> results/final/decision.json, for the control clips
  freeze_decision.py --clips A --weights W --out FILE  a rehearsal on a training clip

The threshold is read from results/kd/selection.json, where merge_kd.py wrote it after choosing on held-out A-D. It cannot be given by hand.
For the control clips the weights must be the ones that import_final.py accepted for this very choice, every frame has to be confirmed in
the editor, and the tracks have to exist. The decision is written only after all checks have passed; a refused one leaves nothing behind.
"""
import argparse
from datetime import datetime
from pathlib import Path

from avd.common import EVAL_CLIPS, RESULTS, ROOT, load_json, sha256
from avd.control import NotReady, acceptance_problems, band_counts, choice_of, clip_problems, freeze
from avd.detector import Inference
from avd.distance import HFOV_DEG, TILT_DEG, VEHICLE_M


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "vehicle_wide.pt")
    ap.add_argument("--selection", type=Path, default=RESULTS / "kd" / "selection.json")
    ap.add_argument("--clips", nargs="+", default=EVAL_CLIPS)
    ap.add_argument("--out", type=Path, default=RESULTS / "final" / "decision.json")
    a = ap.parse_args(argv)
    final, model = bool(set(a.clips) & set(EVAL_CLIPS)), RESULTS / "final" / "model.json"
    if a.out.exists() and final:
        raise NotReady([f"{a.out} exists: the decision is frozen once"])
    if not final and a.out.resolve() == (RESULTS / "final" / "decision.json").resolve():
        raise NotReady(["a rehearsal needs its own --out"])
    problems = acceptance_problems(a.weights, model, a.selection) if final else []
    problems += [p for c in a.clips for p in clip_problems(c, video=True, tracks=True)]
    if problems:
        raise NotReady(problems)
    choice = choice_of(a.selection)
    d = freeze(a.out, a.weights, choice["conf"], Inference(**choice["inference"]), a.clips, also=[model, a.selection] if final else [],
               rehearsal=not final, frozen_at=datetime.now().astimezone().isoformat(timespec="seconds"), chosen_by=choice, matching={"iou": 0.5, "one_to_one": True},
               distance={"hfov_deg": HFOV_DEG, "vehicle_m": VEHICLE_M, "tilt_deg": {c: TILT_DEG[c] for c in a.clips}},
               reference_boxes={c: band_counts(c) for c in a.clips})
    print(f"{a.out}: threshold {d.conf}, weights {sha256(a.weights)[:12]}, reference boxes at 0-200 and 200-400 m: {load_json(a.out)['reference_boxes']}")


if __name__ == "__main__":
    try:
        main()
    except NotReady as e:
        raise SystemExit(str(e)) from None
