"""What is measured, with which frozen decision, and every check that has to pass before the detector sees the first frame.

A decision file (made by freeze_decision.py) holds the weights, the threshold and the inference settings together with the hashes of the code,
the reference boxes, the videos and the tracks. evaluate.py, evaluate_ttfd.py and render_demo.py take their threshold from it and from
nowhere else.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2

from avd.common import BAND_NAMES, CONFIGS, EVAL_CLIPS, FRAMES, GOLDEN, LABELS, REVIEW, ROOT, TRAIN_CLIPS, VIDEOS, load_json, save_json, sha256
from avd.detector import PARAM_LIMIT, Inference, check_budget
from avd.distance import TILT_DEG, bands_of, view_of
from avd.images import read_image

SPEC = CONFIGS / "control.json"
TRACKS = ROOT / "data" / "tracks"
TABLE_FPS = 1.0  # labelled frames per second: only then FP x 60 / N_frames of the task is a number per minute
MIN_DENSE_FPS = 5.0  # frames per second of the tracks that time the first detection; a rate of its own, next to the one of the labels
# What import_final.py has to establish about the weights, in a process that knows neither this project nor the teacher
ACCEPTANCE = ["fewer than 500 000 parameters", "one class, vehicle", "a plain Ultralytics model", "nothing of this project was loaded",
              "boxes agree with the training machine"]
# Everything the numbers depend on besides the weights and the reference. A change after the freeze stops the measurement.
CODE = ["src/avd/boxes.py", "src/avd/common.py", "src/avd/control.py", "src/avd/detector.py", "src/avd/distance.py", "src/avd/images.py",
        "src/avd/metrics.py", "src/avd/tiles.py", "src/avd/tracks.py", "src/evaluate.py", "src/evaluate_ttfd.py", "configs/control.json"]


class NotReady(Exception):
    """All problems at once, so that a long run does not stop at the second clip."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("not ready, nothing was predicted:\n  " + "\n  ".join(problems))


@dataclass(frozen=True)
class Decision:
    path: Path
    weights: Path
    weights_sha256: str
    conf: float
    inference: Inference
    frozen: dict  # {path from the project root: sha256}
    raw: dict


def measured_names(clip: str) -> list[str]:
    """Frames that are measured: the interval of configs/control.json for a control clip, the golden frames for a training clip."""
    if clip in TRAIN_CLIPS:
        return sorted(load_json(GOLDEN)[clip])
    s = load_json(SPEC)[clip]
    return [f"{i:05d}.jpg" for i in range(s["first"], s["last"] + 1)]


def save_atomic(obj, path: Path):
    """The file appears complete or not at all."""
    tmp = path.with_name(path.name + ".part")
    try:
        save_json(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_decision(path: str | Path) -> Decision:
    path = Path(path)
    d = load_json(path)
    missing = [k for k in ("weights", "weights_sha256", "conf", "inference", "frozen") if k not in d]
    if missing:
        raise NotReady([f"{path} is not a decision file: no {', '.join(missing)}"])
    if not (isinstance(d["conf"], float) and 0 < d["conf"] < 1):
        raise NotReady([f"{path}: unusable confidence threshold {d['conf']!r}"])
    return Decision(path, ROOT / d["weights"], d["weights_sha256"], d["conf"], Inference(**d["inference"]), d["frozen"], d)


def decision_problems(d: Decision, clips, tracks: bool = False) -> list[str]:
    """Compares the content of every frozen file with the hash in the decision."""
    out = []
    if not d.weights.is_file():
        out.append(f"weights {d.weights} are missing")
    elif sha256(d.weights) != d.weights_sha256:
        out.append(f"weights {d.weights} are not the ones of the decision: the hash differs")
    if d.conf < d.inference.min_score:
        out.append(f"threshold {d.conf} is below the lowest score the detector returns ({d.inference.min_score})")
    unfrozen = [p for p in frozen_paths(clips, tracks) if p not in d.frozen]
    if unfrozen:
        out.append(f"the decision does not freeze {', '.join(unfrozen)}")
    for p, h in d.frozen.items():
        f = ROOT / p
        if not f.is_file():
            out.append(f"{p} was frozen with the decision and is missing now")
        elif sha256(f) != h:
            out.append(f"{p} has changed since the decision was frozen")
    return out


def frozen_paths(clips, tracks: bool = False) -> list[str]:
    """Code, reference boxes, frame data, videos and tracks of the clips, as paths from the project root."""
    rel = lambda p: p.relative_to(ROOT).as_posix()
    out = list(CODE)
    for c in clips:
        out += [rel(LABELS / f"{c}.json"), rel(FRAMES / c / "meta.json"), rel(VIDEOS / f"{c}.mp4")]
        out += [rel(FRAMES / c / n) for n in measured_names(c)]
        out += [rel(TRACKS / f"{c}.json")] if tracks else []
    return out


def meta_problems(clip: str, meta: dict) -> list[str]:
    positive = lambda v, kind: isinstance(v, kind) and not isinstance(v, bool) and math.isfinite(v) and v > 0
    wrong = [k for k, kind in (("width", int), ("height", int), ("n", int), ("fps", (int, float)), ("native_fps", (int, float))) if not positive(meta.get(k), kind)]
    if wrong:
        return [f"{clip}: meta.json has no usable {', '.join(wrong)}"]
    out, found = [], len(list((FRAMES / clip).glob("*.jpg")))
    if found != meta["n"]:
        out.append(f"{clip}: {found} frames in the folder, meta.json says {meta['n']}")
    if clip in EVAL_CLIPS and meta["fps"] != TABLE_FPS:
        out.append(f"{clip}: {meta['fps']} frames per second were extracted, the table needs {TABLE_FPS:g}")
    return out


def video_problems(clip: str, meta: dict) -> list[str]:
    """Can the video be read, and is it the one the frames were taken from? build_tracks.py decodes all of it; the hash ties it to the tracks."""
    path = VIDEOS / f"{clip}.mp4"
    if not path.is_file():
        return [f"{clip}: {path} is missing"]
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        ok, img = cap.read() if cap.isOpened() else (False, None)
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    if not ok:
        return [f"{clip}: {path} cannot be read"]
    out, (h, w) = [], img.shape[:2]
    if abs(fps - meta["native_fps"]) > 0.01:
        out.append(f"{clip}: the video has {fps:.2f} fps, meta.json says {meta['native_fps']:g}")
    if (w, h) != (meta["width"], meta["height"]):
        out.append(f"{clip}: the video is {w}x{h}, meta.json says {meta['width']}x{meta['height']}")
    if clip in EVAL_CLIPS and (int(measured_names(clip)[-1][:5]) - 1) / meta["fps"] >= count / fps:
        out.append(f"{clip}: the video of {count / fps:.1f} s ends before the last measured frame")
    return out


def track_problems(clip: str, meta: dict) -> list[str]:
    """Is the output of build_tracks.py complete, evenly spaced, of this video, and does it hold every measured frame?"""
    path = TRACKS / f"{clip}.json"
    if not path.is_file():
        return [f"{clip}: {path} is missing, run build_tracks.py"]
    try:
        t = load_json(path)
        native, fps, step, index, reviewed, tracks, source = (t[k] for k in ("native_fps", "fps", "step", "index", "reviewed", "tracks", "source"))
    except (KeyError, TypeError, json.JSONDecodeError) as e:
        return [f"{clip}: {path} is not a file of build_tracks.py ({type(e).__name__}: {e})"]
    video, out = VIDEOS / f"{clip}.mp4", []
    if not {"video_sha256", "teacher_sha256"} <= set(source):
        out.append(f"{clip}: {path.name} does not say what it was made from")
    elif video.is_file() and source["video_sha256"] != sha256(video):
        out.append(f"{clip}: the tracks were made from another video")
    if abs(native - meta["native_fps"]) > 0.01:
        out.append(f"{clip}: the tracks were made at {native} fps, the video has {meta['native_fps']:g}")
    elif abs(fps - native / step) > 1e-6:
        out.append(f"{clip}: dense fps {fps} is not {native} / {step}")
    if fps < MIN_DENSE_FPS:
        out.append(f"{clip}: {fps} dense frames per second are too few to time a detection, at least {MIN_DENSE_FPS:g} are needed")
    if not index:
        return out + [f"{clip}: no dense frames"]
    if {b - a for a, b in zip(index, index[1:])} - {step}:
        out.append(f"{clip}: the dense frames are not evenly spaced")
    if absent := [i for i in index if str(i) not in tracks]:
        out.append(f"{clip}: no entry for {len(absent)} of {len(index)} dense frames")
    if any(len(r) != 7 or not all(map(math.isfinite, r)) or r[2] <= r[0] or r[3] <= r[1] for rows in tracks.values() for r in rows):
        out.append(f"{clip}: {path.name} has a broken box")
    names = measured_names(clip)
    if [n for n in names if n not in reviewed]:
        out.append(f"{clip}: {path.name} does not cover every measured frame")
    out += [f"{clip}: {n} is not among the dense frames" for n in names if n in reviewed and reviewed[n] not in set(index)]
    return out


def clip_problems(clip: str, video: bool = False, tracks: bool = False) -> list[str]:
    """Frames, reference boxes and camera data of one clip; with `video` and `tracks` also what the time metrics and the demo need."""
    if clip not in TRAIN_CLIPS + EVAL_CLIPS:
        return [f"{clip}: unknown clip"]
    out, names = [], measured_names(clip)
    if clip not in TILT_DEG:
        out.append(f"{clip}: no camera tilt in avd/distance.py")
    meta_file, label_file = FRAMES / clip / "meta.json", LABELS / f"{clip}.json"
    if not meta_file.is_file():
        return out + [f"{clip}: {meta_file} is missing, run extract_frames.py"]
    meta = load_json(meta_file)
    out += meta_problems(clip, meta)
    if any("no usable" in p for p in out):
        return out
    if clip in EVAL_CLIPS and int(names[-1][:5]) > meta["n"]:
        out.append(f"{clip}: configs/control.json asks for frame {names[-1]}, the clip has {meta['n']}")
    for n in names:
        try:
            h, w = read_image(FRAMES / clip / n).shape[:2]
        except FileNotFoundError:
            out.append(f"{clip}/{n}: the frame is missing or broken")
            continue
        if (w, h) != (meta["width"], meta["height"]):
            out.append(f"{clip}/{n}: {w}x{h}, but meta.json says {meta['width']}x{meta['height']}")
    if not label_file.is_file():
        out.append(f"{clip}: {label_file} is missing: no frame is checked by a human yet")
    else:
        labels = load_json(label_file)
        absent = [n for n in names if n not in labels]
        if absent:
            out.append(f"{clip}: {len(absent)} of {len(names)} frames have no reference, the first one is {absent[0]}")
        for n in set(names) & set(labels):
            if any(not all(map(math.isfinite, b[:4])) or b[2] <= b[0] or b[3] <= b[1] for b in labels[n]):
                out.append(f"{clip}/{n}: the reference has a broken box")
    if clip in EVAL_CLIPS:  # an exported label file alone does not show that the human confirmed the frame
        st = load_json(REVIEW / f"{clip}.json") if (REVIEW / f"{clip}.json").is_file() else {}
        open_ = [n for n in names if not st.get(n, {}).get("reviewed")]
        if open_:
            out.append(f"{clip}: {len(open_)} of {len(names)} frames are not confirmed in the editor, the first one is {open_[0]}")
    if video or tracks:
        out += video_problems(clip, meta)
    if tracks:
        out += track_problems(clip, meta)
    return out


def band_counts(clip: str) -> list[int]:
    labels, out = load_json(LABELS / f"{clip}.json"), [0] * len(BAND_NAMES)
    for n in measured_names(clip):
        for b in bands_of(labels[n], view_of(clip, n)):
            if b is not None:
                out[b] += 1
    return out


def preflight(d: Decision, clips, video: bool = False, tracks: bool = False):
    """Raises NotReady with every problem of every clip; returns only if all clips can be measured to the end."""
    clips = list(clips)
    problems = decision_problems(d, [c for c in clips if c in EVAL_CLIPS], tracks) + [p for c in clips for p in clip_problems(c, video, tracks)]
    if not clips or len(set(clips)) != len(clips):
        problems.append(f"clips must be given once each: {clips}")
    if not problems and set(clips) & set(EVAL_CLIPS):
        if set(EVAL_CLIPS) - set(clips):
            problems.append(f"the control clips are measured together, {sorted(set(EVAL_CLIPS) - set(clips))} is left out")
        empty = [name for name, n in zip(BAND_NAMES, map(sum, zip(*(band_counts(c) for c in clips)))) if n == 0]
        if empty:
            problems.append(f"no reference vehicle at {', '.join(empty)} in any clip (rule 4 of the task)")
    if problems:
        raise NotReady(problems)


def load_detector(d: Decision):
    """The model of the decision. Called only after preflight()."""
    from ultralytics import YOLO
    model = YOLO(str(d.weights))
    check_budget(model.model)
    if model.names != {0: "vehicle"}:
        raise ValueError(f"the detector must know one class, vehicle; this one has {model.names}")
    return model


def choice_of(selection: Path) -> dict:
    """The part of selection.json that the weights are bound to, with the hash of the whole file."""
    s = load_json(selection)
    return {"sha256": sha256(selection), **{k: s[k] for k in ("winner", "conf", "protocol_id", "inference")}}


def acceptance_problems(weights: Path, model_file: Path, selection: Path) -> list[str]:
    """Were exactly these weights accepted by import_final.py, for exactly this choice, and neither of them in a trial?"""
    if not selection.is_file():
        return [f"{selection} is missing, run merge_kd.py"]
    if not weights.is_file() or not model_file.is_file():
        return [f"{weights} was not accepted by import_final.py"]
    out, m, choice = [], load_json(model_file), choice_of(selection)
    if load_json(selection).get("trial") is not False:
        out.append("selection.json: the choice was made in a trial")
    if m.get("trial") is not False:
        out.append("model.json: weights of a trial")
    if m.get("sha256") != sha256(weights):
        out.append(f"model.json was written for other weights: {weights} was not accepted by import_final.py")
    if m.get("selection") != choice:
        out.append("the detector was accepted for another choice than the one in selection.json: import it again")
    for name, value, expected in (("variant", m.get("variant"), choice["winner"]), ("protocol_id", m.get("training", {}).get("protocol_id"), choice["protocol_id"])):
        if value != expected:
            out.append(f"model.json: {name} {value} does not belong to the choice, which says {expected}")
    if m.get("checks") != dict.fromkeys(ACCEPTANCE, True):
        out.append("model.json: the acceptance is not complete")
    if not isinstance(m.get("parameters"), int) or m["parameters"] >= PARAM_LIMIT:
        out.append("model.json: the detector must have fewer than 500 000 parameters")
    return out


def write_decision(out: str | Path, weights: str | Path, conf: float, inference: Inference, clips, tracks: bool = False, also=(), **about) -> Path:
    """The weights, the threshold, the inference settings, the code and the reference of the clips with their hashes. Nothing is checked here."""
    weights, out = Path(weights).resolve(), Path(out)
    paths = [*frozen_paths(clips, tracks), *(Path(p).resolve().relative_to(ROOT.resolve()).as_posix() for p in also)]
    missing = [p for p in paths if not (ROOT / p).is_file()]
    if missing:
        raise NotReady([f"cannot freeze {p}: no such file" for p in missing])
    save_atomic({"weights": weights.relative_to(ROOT.resolve()).as_posix(), "weights_sha256": sha256(weights), "conf": conf, "inference": inference.as_dict(),
                 **about, "frozen": {p: sha256(ROOT / p) for p in paths}}, out)
    return out


def freeze(out: str | Path, weights: str | Path, conf: float, inference: Inference, clips, also=(), **about) -> Decision:
    """write_decision() under a temporary name, then every check of the measurement, and only then the real name: a refused decision leaves
    nothing behind and can be made again."""
    out = Path(out)
    draft = out.with_name(out.name + ".draft")
    try:
        write_decision(draft, weights, conf, inference, clips, True, also, **about)
        preflight(load_decision(draft), clips, video=True, tracks=True)
        os.replace(draft, out)
    finally:
        draft.unlink(missing_ok=True)
    return load_decision(out)


def finished_clip(file: Path, clip: str, decision_sha256: str, inference: Inference, device: str, frames) -> dict | None:
    """Boxes of a clip that an interrupted run of the same decision has completed; None if the clip is still to be predicted.

    Anything else under this name is a reason to stop: it is neither used nor replaced.
    """
    if not file.exists():
        return None
    try:
        p = load_json(file)
        found = {k: p[k] for k in ("clip", "decision_sha256", "device", "inference", "frames")}
    except (KeyError, TypeError, json.JSONDecodeError) as e:
        raise NotReady([f"{file} cannot be read ({type(e).__name__}); move it away yourself if it is not needed"]) from None
    wrong = [text for text, bad in (
        (f"{file} belongs to another decision", found["decision_sha256"] != decision_sha256 or found["inference"] != inference.as_dict()),
        (f"{file} was predicted on {found['device']}, now it is {device}: finish on the same device", found["device"] != device),
        (f"{file} does not hold the measured frames of {clip}", found["clip"] != clip or set(found["frames"]) != {str(f) for f in frames})) if bad]
    if wrong:
        raise NotReady(wrong)
    return found["frames"]
