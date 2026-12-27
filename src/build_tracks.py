"""Teacher tracks on about 10 frames per second -> data/tracks/<clip>.json, the time base of evaluate_ttfd.py.

  build_tracks.py --clip eval            make the tracks; an existing file is not replaced
  build_tracks.py --clip eval --check    make them again and compare with the file: does the same machine give the same tracks?

Reads the video and the extracted frames, never the labels: the tracks must not depend on what the reviewer decided. The file says what it was
made from: hashes of the video and of the teacher, the settings of the tracker, the versions of the packages. The teacher is the public
yolo26x.pt that also distils the detector (avd/distill.py names the source and the hash); docs/running.md tells how to get it.
"""
import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml

from avd.common import FRAMES, MODELS, VIDEOS, digest, load_json, sha256
from avd.control import TRACKS, save_atomic
from avd.distill import TEACHER_SHA256
from avd.images import read_image
from avd.tracks import dense_indices, locate, thumb, video_frames, without_doubles

TRACKER = "botsort.yaml"
CLASSES = [2, 5, 7]  # COCO car, bus, truck
CONF = 0.1  # the tracker uses weak boxes to continue a track; only boxes over 0.25 start one


def track_clip(model, video, index, imgsz, device) -> tuple[dict, dict]:
    """Rows [x1, y1, x2, y2, conf, class, id] in native pixels per frame, and how many teacher boxes were left out and why."""
    tracks, out = {}, {"doubles": 0, "without a number": 0}

    def before_tracker(predictor):
        # yolo26 has no NMS, so a vehicle can come as two boxes. agnostic_nms=True is no cure: it only keeps the best of all 80 classes
        # per anchor, which loses a car that looks a little more like a boat, and two anchors on one vehicle still give two boxes.
        r = predictor.results[0]
        keep = without_doubles(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())
        out["doubles"] += len(r) - len(keep)
        out["without a number"] += len(keep)  # the tracker hides such boxes, so they are counted here and the numbered ones taken off below
        predictor.results[0] = r[keep]

    model.add_callback("on_predict_postprocess_end", before_tracker)  # track() adds the tracker to the same list, hence after this one
    for i, img in video_frames(video, index):
        # BoT-SORT compensates the motion of the camera, which on a drone moves every box at once.
        b = model.track(img, persist=True, tracker=TRACKER, classes=CLASSES, conf=CONF, imgsz=imgsz, device=device,
                        max_det=1000, verbose=False)[0].boxes.cpu()
        if b.id is None:  # no track in this frame: Ultralytics returns the plain detections
            tracks[i] = []
            continue
        tracks[i] = [[*(round(v, 2) for v in xyxy), round(c, 4), int(k), int(t)]
                     for xyxy, c, k, t in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist(), b.id.tolist())]
        out["without a number"] -= len(tracks[i])
    return tracks, out


def source_of(video: Path, teacher: Path, imgsz: int, device: str) -> dict:
    """What the tracks were made from: enough to make them again, and for avd/control.py to tell that they belong to this video."""
    return {"video_sha256": sha256(video), "teacher": teacher.name, "teacher_sha256": sha256(teacher), "imgsz": imgsz, "conf": CONF, "classes": CLASSES,
            "tracker": YAML.load(check_yaml(TRACKER)), "device": device, "versions": {p: version(p) for p in ("ultralytics", "lap", "torch", "numpy", "opencv-python")}}


def differences(old: dict, new: dict) -> list[str]:
    """What a repeated run gives otherwise; the versions and the device may differ, the tracks may not."""
    out = [f"{k} differs" for k in ("native_fps", "fps", "step", "index", "reviewed") if old[k] != new[k]]
    out += [f"source: {k} differs" for k in new["source"] if k not in ("versions", "device") and old["source"].get(k) != new["source"][k]]
    frames = [i for i in new["tracks"] if old["tracks"].get(i) != new["tracks"][i]]
    return out + ([f"{len(frames)} of {len(new['tracks'])} frames have other boxes or numbers, the first one is {frames[0]}"] if frames else [])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default="eval")
    ap.add_argument("--fps", type=float, default=10.0, help="wanted sampling rate; the real one is native fps / whole step")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--weights", type=Path, default=MODELS / "yolo26x.pt")
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    out = TRACKS / f"{a.clip}.json"
    if out.exists() != a.check:
        raise SystemExit(f"{out} does not exist, there is nothing to compare" if a.check else
                         f"{out} exists. --check compares with it; to replace it, move it away yourself")
    try:
        version("lap")
    except PackageNotFoundError:  # otherwise Ultralytics installs it by itself in the middle of the run, in an unpinned version
        raise SystemExit("the tracker needs the package lap in the version of requirements.txt, which is not installed") from None
    if not a.weights.is_file() or sha256(a.weights) != TEACHER_SHA256:  # YOLO() would download a missing file without looking at its hash
        raise SystemExit(f"{a.weights} is missing or is not the published yolo26x.pt: docs/running.md tells how to get it")
    video, native = VIDEOS / f"{a.clip}.mp4", load_json(FRAMES / a.clip / "meta.json")["native_fps"]
    step = max(1, round(native / a.fps))
    names = sorted(p.name for p in (FRAMES / a.clip).glob("*.jpg"))
    thumbs = [thumb(img) for _, img in video_frames(video)]
    located = locate([thumb(read_image(FRAMES / a.clip / n)) for n in names], thumbs)
    index = dense_indices(located, len(thumbs), step)
    print(f"{a.clip}: {len(thumbs)} native frames, {len(names)} reviewed ones found, {len(index)} dense frames at {native / step:.2f} fps", flush=True)

    tracks, left_out = track_clip(YOLO(str(a.weights)), video, index, a.imgsz, a.device)
    new = {"clip": a.clip, "native_fps": native, "fps": native / step, "step": step, "index": index, "reviewed": dict(zip(names, located)),
           "source": source_of(video, a.weights, a.imgsz, a.device), "left_out": left_out, "tracks": {str(i): rows for i, rows in tracks.items()}}
    rows = [r for t in tracks.values() for r in t]
    print(f"{len({r[6] for r in rows})} tracks, {len(rows)} boxes, content {digest(new['tracks'])[:12]}; "
          f"left out: {left_out['doubles']} doubles, {left_out['without a number']} boxes without a track number")
    if not a.check:
        save_atomic(new, out)
        return print(f"-> {out}")
    if wrong := differences(load_json(out), new):
        raise SystemExit("NOT THE SAME: " + "; ".join(wrong))
    print(f"the same tracks as in {out}")


if __name__ == "__main__":
    main()
