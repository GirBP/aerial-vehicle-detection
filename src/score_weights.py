"""AP@0.5 of given weights on the 24 golden frames of A-D by the corrected definition, for numbers quoted in the documents.

  score_weights.py --name known_clips --weights results/colab/step1_results/weights/wide_s0.pt ...   -> results/quoted_ap.json

Nothing is chosen here: no threshold, no variant. Whether a model has seen the clips depends on its training, so say it next to the number.
"""
import argparse
import statistics as st

from ultralytics import YOLO

from avd.common import RESULTS, TRAIN_CLIPS, load_json, save_json, sha256
from avd.detector import golden_frames
from avd.metrics import average_precision

FILE = RESULTS / "quoted_ap.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--note", default="", help="what the model was trained on")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    rows = []
    for w in a.weights:
        frames = {c: golden_frames(YOLO(w), c, a.device) for c in TRAIN_CLIPS}
        rows.append({"weights_sha256": sha256(w), "ap50": average_precision([f for c in TRAIN_CLIPS for f in frames[c]]),
                     "clips": {c: average_precision(f) for c, f in frames.items()}})
    aps = [r["ap50"] for r in rows]
    out = load_json(FILE) if FILE.exists() else {}
    out[a.name] = {"note": a.note, "mean": st.mean(aps), "stdev": st.stdev(aps) if len(aps) > 1 else None, "runs": rows}
    save_json(out, FILE)
    print(a.name, [round(v, 3) for v in aps], "mean", round(st.mean(aps), 3))


if __name__ == "__main__":
    main()
