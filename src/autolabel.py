"""Teacher labelling: open-vocabulary YOLO-World (text prompts) on native-resolution tiles + one full-frame pass.

A COCO-only teacher was tried first and rejected: on nadir views it calls cars "cell phone".

Output: data/labels_raw/<clip>.json  {frame: [[x1,y1,x2,y2,conf,prompt_idx], ...]} in native pixels.
"""
import argparse
import time

from avd.common import FRAMES, LABELS_RAW, save_json
from avd.images import read_image
from avd.teachers import build, label_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--model", default="yolov8x-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    model = build(a.model)
    for clip in a.clips:
        labels, t0 = {}, time.time()
        frames = sorted((FRAMES / clip).glob("*.jpg"))
        for i, f in enumerate(frames):
            labels[f.name] = label_frame(model, read_image(f), a.conf, a.device)
            if i % 10 == 0:
                print(f"{clip} {i + 1}/{len(frames)} boxes={len(labels[f.name])}", flush=True)
        save_json(labels, LABELS_RAW / f"{clip}.json")
        print(f"{clip}: {sum(len(v) for v in labels.values())} boxes on {len(frames)} frames, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
