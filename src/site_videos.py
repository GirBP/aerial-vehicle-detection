"""Render the three comparison demos from frozen weights. Never write to results/."""
import argparse
from pathlib import Path

import cv2

from avd import control, draw, tracks
from avd.common import EVAL_CLIPS, FRAMES, RESULTS, ROOT, VIDEOS, load_json, sha256
from avd.detector import predict_frame
from avd.distance import bands_of, view_of
from render_demo import write_video


def render(model, decision, clip, device, source, dest):
    meta = load_json(FRAMES / clip / "meta.json")
    fps = meta["native_fps"]
    # Same window, size and legend as report.make_video for the primary detector.
    keys = load_json(RESULTS / "final/predictions_dense" / f"{clip}.json")["frames"]
    indices = sorted(map(int, keys))[:round(12 * fps)]
    video = source / f"{clip}.mp4"
    if sha256(video) != decision.frozen[f"data/videos/{clip}.mp4"]:
        raise ValueError(f"Unexpected source for {clip}")

    def frames():
        for i, image in tracks.video_frames(video, indices):
            pred, scale = predict_frame(model, image, device, decision.inference)
            rows = [r for r in pred if r[4] >= decision.conf]
            h, w = image.shape[:2]
            size = draw.video_size(w, h, 1280)
            x, y = size[0] / (w * scale), size[1] / (h * scale)
            name = f"{draw.frame_number(i / fps, 1, meta['n']):05d}.jpg"
            bands = bands_of(rows, view_of(clip, name, scale))
            colors = [draw.BAND_COLOURS[b] if b is not None else draw.GREY for b in bands]
            boxes = [[r[0] * x, r[1] * y, r[2] * x, r[3] * y] for r in rows]
            small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            legend = [("0-200 m", draw.BLUE), ("200-400 m", draw.ORANGE), (">=400 m", draw.GREY)]
            yield draw.add_legend(draw.draw_boxes(small, boxes, colors), legend)
            if (i + 1) % 90 == 0:
                print(dest.name, i + 1, flush=True)

    tmp = dest.with_suffix(".part.mp4")
    try:
        if write_video(frames(), tmp, fps) != len(indices):
            raise ValueError(f"Incomplete demo for {clip}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=VIDEOS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    protocol = load_json(RESULTS / "protocol.json")
    for key, spec in protocol["candidates"].items():
        if key == protocol["primary"]:
            continue
        decision = control.load_decision(RESULTS / "comparisons" / key / "decision.json")
        if not (sha256(decision.weights) == spec["sha256"] == decision.weights_sha256 and decision.conf == spec["conf"]
                and decision.inference.as_dict() == protocol["inference"] and decision.raw["model_key"] == key):
            raise ValueError(f"Protocol mismatch for {key}")
        model = control.load_detector(decision)
        for clip in EVAL_CLIPS:
            render(model, decision, clip, args.device, args.videos, ROOT / "site/demo" / f"{key}_{clip}.mp4")


if __name__ == "__main__":
    main()
