"""Nothing is predicted until every clip, the reference, the weights and the settings are checked."""
import json
import shutil

import cv2
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Boxes

import evaluate
import evaluate_ttfd
import render_demo
from avd import control, distance
from avd.common import sha256
from avd.control import NotReady, load_decision, write_decision
from avd.detector import Inference

CLIPS = ["eval", "eval2"]
NEAR, FAR = [900, 500, 958, 523], [900, 300, 919, 308]


class FakeDetector:
    """Counts its calls; finds every vehicle of the reference with score 0.9 and one false alarm with score 0.3."""

    def __init__(self):
        self.calls = 0

    def predict(self, img, **settings):
        self.calls += 1
        self.settings = settings
        rows = torch.tensor([[*NEAR, 0.9, 0], [*FAR, 0.9, 0], [300, 300, 358, 323, 0.3, 0]], dtype=torch.float32)
        return [type("R", (), {"boxes": Boxes(rows, img.shape[:2])})()]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Two complete control clips of three frames each, a weights file and the frozen decision."""
    for module in (control, evaluate, evaluate_ttfd, render_demo, distance):
        for name, path in (("ROOT", "."), ("FRAMES", "data/frames"), ("LABELS", "data/labels"), ("REVIEW", "data/review"), ("VIDEOS", "data/videos"),
                           ("TRACKS", "data/tracks"), ("SPEC", "configs/control.json")):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, tmp_path / path)
    distance.frame_size.cache_clear()
    monkeypatch.setitem(distance.TILT_DEG, "eval", 90.0)
    monkeypatch.setitem(distance.TILT_DEG, "eval2", 90.0)

    def put(path, obj):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(obj if isinstance(obj, str) else json.dumps(obj))

    for p in control.CODE:
        put(p, "code")
    put("configs/control.json", {c: {"first": 1, "last": 3} for c in CLIPS})
    names = [f"{i:05d}.jpg" for i in (1, 2, 3)]
    for c in CLIPS:
        put(f"data/frames/{c}/meta.json", {"width": 1920, "height": 1080, "native_fps": 30.0, "fps": 1.0, "n": 3})
        for n in names:
            cv2.imwrite(str(tmp_path / f"data/frames/{c}/{n}"), np.zeros((1080, 1920, 3), np.uint8))
        put(f"data/labels/{c}.json", {n: [[*NEAR, 1.0, 0.0], [*FAR, 1.0, 0.0]] for n in names})
        put(f"data/review/{c}.json", {n: {"boxes": [], "reviewed": True} for n in names})
        put(f"data/videos/{c}.mp4", "video")
    put("weights/w.pt", "weights")
    put("results/threshold.json", {"conf": 0.2})  # the threshold of the first trial run: nothing may read it
    write_decision(tmp_path / "decision.json", tmp_path / "weights/w.pt", 0.5, Inference(), CLIPS)
    return tmp_path


@pytest.fixture
def detector(monkeypatch):
    d = FakeDetector()
    for module in (evaluate, evaluate_ttfd, render_demo):
        monkeypatch.setattr(module, "load_detector", lambda decision: d)
    return d


def run(project, *extra):
    evaluate.main(["--decision", str(project / "decision.json"), "--clips", *CLIPS, "--out", str(project / "out"), *extra])


def refuse(project, detector, match):
    with pytest.raises(NotReady, match=match):
        run(project)
    assert detector.calls == 0 and not (project / "out").exists()  # not even the first, complete clip was touched


def test_complete_input_is_measured_with_the_threshold_of_the_decision(project, detector):
    run(project)
    assert detector.calls == 6
    r = json.loads((project / "out/metrics.json").read_text())
    assert r["conf"] == 0.5 and set(r["clips"]) == {"eval", "eval2", "all"}
    near = r["clips"]["all"]["0-200m"]
    assert (near["n_gt"], near["tp"], near["fp"], near["fn"]) == (6, 6, 0, 0)  # the alarm at 0.3 would count under the old threshold 0.20
    assert {k: detector.settings[k] for k in ("imgsz", "conf", "iou", "max_det")} == {"imgsz": 1920, "conf": 0.01, "iou": 0.6, "max_det": 1000}
    saved = json.loads((project / "out/predictions/eval2.json").read_text())
    assert saved["decision_sha256"] == sha256(project / "decision.json") and len(saved["frames"]) == 3


@pytest.mark.parametrize("missing, match", [
    ("data/frames/eval2/00003.jpg", "eval2/00003.jpg: the frame is missing"), ("data/labels/eval2.json", "eval2: .* is missing"),
    ("data/frames/eval2/meta.json", "eval2: .*meta.json is missing"), ("data/review/eval2.json", "eval2: 3 of 3 frames are not confirmed"),
    ("data/videos/eval2.mp4", "eval2.mp4 was frozen .* missing now"), ("weights/w.pt", "weights .* are missing")])
def test_a_missing_file_of_the_second_clip_stops_the_run_before_the_first_prediction(project, detector, missing, match):
    (project / missing).unlink()
    refuse(project, detector, match)


def test_every_problem_is_listed_at_once(project, detector):
    (project / "data/frames/eval/00001.jpg").unlink()
    (project / "data/labels/eval2.json").unlink()
    with pytest.raises(NotReady) as e:
        run(project)
    assert any("eval/00001.jpg" in p for p in e.value.problems) and any("eval2" in p for p in e.value.problems)


def edit(path, change):
    d = json.loads(path.read_text())
    change(d)
    path.write_text(json.dumps(d))


def refreeze(project):
    write_decision(project / "decision.json", project / "weights/w.pt", 0.5, Inference(), CLIPS)


def test_an_unconfirmed_or_unlabelled_frame_stops_the_run(project, detector):
    edit(project / "data/review/eval2.json", lambda d: d["00002.jpg"].update(reviewed=False))
    refuse(project, detector, "1 of 3 frames are not confirmed in the editor, the first one is 00002.jpg")
    edit(project / "data/review/eval2.json", lambda d: d["00002.jpg"].update(reviewed=True))
    edit(project / "data/labels/eval2.json", lambda d: d.pop("00003.jpg"))
    refreeze(project)
    refuse(project, detector, "1 of 3 frames have no reference")


def test_an_empty_confirmed_frame_is_complete(project, detector):
    edit(project / "data/labels/eval2.json", lambda d: d.update({"00003.jpg": []}))
    refreeze(project)
    run(project)
    assert detector.calls == 6


@pytest.mark.parametrize("path", ["weights/w.pt", "src/avd/metrics.py", "data/labels/eval.json", "configs/control.json"])
def test_a_change_after_the_freeze_stops_the_run(project, detector, path):
    with open(project / path, "a") as f:
        f.write(" ")
    refuse(project, detector, "the hash differs|has changed since the decision was frozen")


def test_a_band_without_vehicles_stops_the_run(project, detector):
    for c in CLIPS:
        edit(project / f"data/labels/{c}.json", lambda d: [rows.pop() for rows in d.values()])
    refreeze(project)
    refuse(project, detector, "no reference vehicle at 200-400m")


def test_control_clips_are_measured_together_and_once(project, detector):
    with pytest.raises(NotReady, match="measured together"):
        evaluate.main(["--decision", str(project / "decision.json"), "--clips", "eval", "--out", str(project / "one")])
    assert detector.calls == 0
    run(project)
    with pytest.raises(NotReady, match="measured once"):
        run(project)
    assert detector.calls == 6


def test_check_only_never_loads_the_model(project, monkeypatch):
    monkeypatch.setattr(evaluate, "load_detector", lambda d: pytest.fail("loaded"))
    run(project, "--check-only")


def test_time_metrics_and_demo_check_their_inputs_first(project, detector):
    args = ["--decision", str(project / "decision.json"), "--out", str(project / "out")]
    with pytest.raises(NotReady, match="eval2.json is missing, run build_tracks.py"):
        evaluate_ttfd.main([*args, "--clips", *CLIPS])
    shutil.rmtree(project / "data/frames/eval2")
    with pytest.raises(NotReady, match="eval2"):
        render_demo.main([*args, "--clip", "eval", "--stills", "2"])
    assert detector.calls == 0


def test_stills_use_the_same_settings(project, detector):
    render_demo.main(["--decision", str(project / "decision.json"), "--out", str(project / "demo"), "--clip", "eval", "--stills", "2"])
    assert detector.calls == 2 and detector.settings["imgsz"] == 1920 and detector.settings["iou"] == 0.6
    counts = json.loads((project / "demo/eval_stills.json").read_text())
    assert counts["conf"] == 0.5 and counts["frames"]["00001.jpg"] == {"hits": 2, "false_alarms": 0, "misses": 0}


@pytest.mark.parametrize("wrong", [dict(long_side=1900), dict(long_side=64), dict(min_score=0), dict(nms_iou=1.0), dict(max_det=0), dict(merge="nms over scales")])
def test_unusable_inference_settings_are_refused(wrong):
    with pytest.raises(ValueError, match=next(iter(wrong))):
        Inference(**wrong)


def test_decision_file_is_checked(project):
    edit(project / "decision.json", lambda d: d.pop("conf"))
    with pytest.raises(NotReady, match="no conf"):
        load_decision(project / "decision.json")
    edit(project / "decision.json", lambda d: d.update(conf=0.005))
    with pytest.raises(NotReady, match="below the lowest score"):
        evaluate.main(["--decision", str(project / "decision.json"), "--clips", *CLIPS, "--out", str(project / "out")])
