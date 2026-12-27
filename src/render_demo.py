"""Show the detector at work on one clip; nothing is measured or chosen here, weights, threshold and frame size come from the decision file.

  default     : a short video, boxes coloured by distance band -> <out>/<clip>.mp4
  --stills N  : N evenly spaced reviewed frames, ground truth on the left and hits, false alarms and misses on the right
                -> <out>/<clip>_<frame>.jpg and the counts in <out>/<clip>_stills.json
  --sheet F   : with --stills 4 also the second and the third of them in one picture for the README
"""
import argparse
import subprocess
from pathlib import Path

import cv2

from avd.common import BAND_NAMES, EVAL_CLIPS, FRAMES, LABELS, RESULTS, VIDEOS, WORK_LONG, load_json, save_json, sha256
from avd.control import NotReady, load_decision, load_detector, measured_names, preflight
from avd.detector import predict_frame
from avd.distance import bands_of, view_of
from avd.draw import BAND_COLOURS, GREY, LEGEND_H, add_legend, draw_boxes, frame_number, in_a_row, pick_evenly, side_by_side, video_size
from avd.images import read_image
from avd.tiles import to_working_size

IOU_THR = 0.5


def sampled_frames(path, fps: float, seconds: float):
    """(time in seconds, frame) at `fps` from the start of the video. Skipped frames are only grabbed, which saves their conversion."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise SystemExit(f"cannot open video {path}")
        native, pos = cap.get(cv2.CAP_PROP_FPS), 0
        if fps > native:
            raise SystemExit(f"--fps {fps:g} is above the {native:.2f} fps of {path}")
        for i in range(round(seconds * fps)):
            target = round(i * native / fps)
            while pos < target and cap.grab():
                pos += 1
            ok, img = cap.read()
            if not ok:
                return  # the clip is shorter than --seconds
            pos += 1
            yield target / native, img
    finally:
        cap.release()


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


def video_frames(model, clip: str, d, a):
    meta = load_json(FRAMES / clip / "meta.json")
    legend = [*zip(BAND_NAMES, BAND_COLOURS), ("beyond 400m", GREY)]
    for t, img in sampled_frames(VIDEOS / f"{clip}.mp4", a.fps, a.seconds):
        pred, s = predict_frame(model, img, a.device, d.inference)
        pred = [b for b in pred if b[4] >= d.conf]
        # The camera tilt is known per extracted frame, not per video frame, so the nearest one lends its view. Reviewed frames keep
        # these numbers: 0000k.jpg shows roughly second k - 0.5, hence second t belongs to frame floor(t) + 1 at 1 fps.
        view = view_of(clip, f"{frame_number(t, meta['fps'], meta['n']):05d}.jpg", s)
        colours = [GREY if b is None else BAND_COLOURS[b] for b in bands_of(pred, view)]
        h, w = img.shape[:2]
        size = video_size(w, h, a.long)
        kx, ky = size[0] / (w * s), size[1] / (h * s)  # working -> output; drawn after resizing, or 1 px lines would blur
        rows = [[x1 * kx, y1 * ky, x2 * kx, y2 * ky] for x1, y1, x2, y2, _ in pred]
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        yield add_legend(draw_boxes(small, rows, colours, 2 if a.long > WORK_LONG else 1), legend)


def stills(model, clip: str, d, a):
    out, labels, pictures = {}, load_json(LABELS / f"{clip}.json"), []
    for name in pick_evenly(measured_names(clip), a.stills):
        img = read_image(FRAMES / clip / name)
        pred, s = predict_frame(model, img, a.device, d.inference)
        gt = [[v * s for v in b[:4]] for b in labels[name]]
        pic, n = side_by_side(to_working_size(img, d.inference.long_side)[0], gt, [b for b in pred if b[4] >= d.conf], IOU_THR)
        path = a.out / f"{clip}_{Path(name).stem}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), pic, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise OSError(f"cannot write {path}")
        out[name] = n
        pictures.append(pic)
        print(f"{path}: {n}")
    if a.sheet:
        a.sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.sheet), in_a_row(pictures[1:3], 2400), [cv2.IMWRITE_JPEG_QUALITY, 90])
    save_json({"clip": clip, "decision_sha256": sha256(a.decision), "conf": d.conf, "iou_thr": IOU_THR, "frames": out}, a.out / f"{clip}_stills.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decision", required=True, type=Path)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--stills", type=int, help="save this many reviewed frames instead of a video")
    ap.add_argument("--sheet", type=Path, help="with --stills 4: a picture with the second and the third of them")
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--long", type=int, default=1280, help="long side of the video, px")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", type=Path, default=RESULTS / "demo")
    a = ap.parse_args(argv)
    if a.stills is not None and a.stills < 2:
        ap.error("--stills needs at least 2 frames")
    if a.sheet and a.stills != 4:
        ap.error("--sheet goes with --stills 4: which frames are shown must not depend on how they look")
    if a.fps <= 0 or a.seconds <= 0 or a.long % 2 or a.long <= 2 * LEGEND_H:
        ap.error(f"--fps and --seconds must be positive, --long even and above {2 * LEGEND_H}")
    d = load_decision(a.decision)
    # Showing one control clip is fine, measuring one is not: the check covers both, and the pictures are made after the measurement anyway
    preflight(d, EVAL_CLIPS if a.clip in EVAL_CLIPS else [a.clip], video=not a.stills)
    model = load_detector(d)
    if a.stills:
        return stills(model, a.clip, d, a)
    out = a.out / f"{a.clip}.mp4"
    n = write_video(video_frames(model, a.clip, d, a), out, a.fps)
    print(f"{out}: {n} frames, {n / a.fps:.1f} s of the requested {a.seconds:g} s")


if __name__ == "__main__":
    try:
        main()
    except NotReady as e:
        raise SystemExit(str(e)) from None
