"""The path that will run only once, played through on a synthetic pair of clips: freeze the decision, count, time, build the table."""
import json

import cv2
import numpy as np
import pytest
from test_control import CLIPS, FAR, NEAR, FakeDetector, project  # noqa: F401  (project is a fixture)

import evaluate
import evaluate_ttfd
import final_table
import freeze_decision
from avd.common import sha256
from avd.control import ACCEPTANCE, NotReady, choice_of
from avd.detector import Inference
from avd.distill import TEACHER_SHA256

FPS, STEP = 30.0, 3  # three seconds of video, dense frames at 10 per second
REVIEWED = {"00001.jpg": 15, "00002.jpg": 45, "00003.jpg": 75}


class LateDetector(FakeDetector):
    """Sees the near vehicle from the fifth dense frame of a clip on, and never the far one."""

    def __init__(self, per_clip: int):
        super().__init__()
        self.per_clip = per_clip

    def predict(self, img, **settings):
        r = super().predict(img, **settings)
        k = (self.calls - 1) % self.per_clip
        r[0].boxes = r[0].boxes[[0]] if k >= 4 else r[0].boxes[[]]
        return r


@pytest.fixture
def ready(project, monkeypatch):  # noqa: F811
    """Videos, tracks, the choice of merge_kd.py and the acceptance of import_final.py."""
    monkeypatch.setattr(freeze_decision, "ROOT", project)
    monkeypatch.setattr(freeze_decision, "RESULTS", project / "results")
    (project / "decision.json").unlink()
    index = list(range(0, 90, STEP))
    for c in CLIPS:
        w = cv2.VideoWriter(str(project / f"data/videos/{c}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1920, 1080))
        for _ in range(90):
            w.write(np.zeros((1080, 1920, 3), np.uint8))
        w.release()
        # track 7 is the near vehicle, 8 the far one; 9 lies on no confirmed box and must not count
        rows = [[*NEAR, 0.9, 2, 7], [*FAR, 0.9, 2, 8], [300, 800, 358, 823, 0.9, 2, 9]]
        (project / "data/tracks").mkdir(exist_ok=True)
        tracks = {"clip": c, "native_fps": FPS, "fps": FPS / STEP, "step": STEP, "index": index, "reviewed": REVIEWED, "tracks": {str(i): rows for i in index},
                  "source": {"video_sha256": sha256(project / f"data/videos/{c}.mp4"), "teacher_sha256": TEACHER_SHA256}}
        (project / f"data/tracks/{c}.json").write_text(json.dumps(tracks))
    choose(project)
    return project


def choose(p, **change):
    """selection.json as merge_kd.py writes it, and the model.json with which import_final.py accepts weights trained after this choice."""
    selection = p / "results/kd/selection.json"
    selection.parent.mkdir(parents=True, exist_ok=True)
    selection.write_text(json.dumps({"winner": "control", "conf": 0.5, "protocol_id": "p", "trial": False, "inference": Inference().as_dict(), **change}))
    model = {"sha256": sha256(p / "weights/w.pt"), "parameters": 474_131, "variant": change.get("winner", "control"), "trial": change.get("trial", False),
             "selection": choice_of(selection), "checks": dict.fromkeys(ACCEPTANCE, True), "training": {"protocol_id": change.get("protocol_id", "p")}}
    (p / "results/final").mkdir(parents=True, exist_ok=True)
    (p / "results/final/model.json").write_text(json.dumps(model))


def freeze(p):
    freeze_decision.main(["--weights", str(p / "weights/w.pt"), "--selection", str(p / "results/kd/selection.json"), "--out", str(p / "results/final/decision.json")])


def test_the_whole_measurement(ready, monkeypatch, capsys):
    freeze(ready)
    d = json.loads((ready / "results/final/decision.json").read_text())
    assert d["conf"] == 0.5 and d["chosen_by"]["winner"] == "control" and d["reference_boxes"] == {"eval": [3, 3], "eval2": [3, 3]}
    assert {"data/labels/eval2.json", "data/videos/eval.mp4", "data/frames/eval2/00003.jpg", "src/avd/metrics.py", "configs/control.json"} <= set(d["frozen"])

    args = ["--decision", str(ready / "results/final/decision.json"), "--clips", *CLIPS, "--out", str(ready / "results/final")]
    counts, times = FakeDetector(), LateDetector(per_clip=30)
    monkeypatch.setattr(evaluate, "load_detector", lambda x: counts)
    monkeypatch.setattr(evaluate_ttfd, "load_detector", lambda x: times)
    evaluate.main(args)
    evaluate_ttfd.main(args)
    assert counts.calls == 6 and times.calls == 60

    t = json.loads((ready / "results/final/ttfd.json").read_text())["clips"]
    near, far = t["all"]["bands"]["0-200m"], t["all"]["bands"]["200-400m"]
    assert near["ttfd_mean_s"] == pytest.approx(0.4) and (near["tracks"], near["tracks_never_detected"]) == (2, 0)  # seen from dense frame 5 at 10 fps
    assert {r[0] for r in near["track_delays"]} == {"eval:7", "eval2:7"}  # one number in two clips is two vehicles
    assert far["ttfd_mean_s"] is None and (far["tracks"], far["tracks_never_detected"]) == (2, 2)  # missed, not zero seconds
    assert near["coverage"] == 1.0 and t["eval"]["seconds"] == pytest.approx(3.0)

    final_table.main(["--results", str(ready / "results/final")])
    text = (ready / "results/final/table.md").read_text()
    assert "| **Time to first detection**, середній, с | 0,40 | N/A | 0,40 | N/A | 0,40 | N/A |" in text and "| Треків виявлено з усіх | 2 з 2 | 0 з 2 |" in text
    assert "| TP / FP / FN | 6 / 0 / 0 | 6 / 0 / 0 |" in text and "mAP@0.5 за обома смугами: Разом 1,000" in text

    for script in (evaluate, evaluate_ttfd):
        with pytest.raises(NotReady, match="measured once"):
            script.main(args)
    with pytest.raises(NotReady, match="frozen once"):
        freeze(ready)


def test_only_the_measured_stretch_of_the_video_counts(ready, monkeypatch):
    """With frames 1-2 in the plan, the dense frames of the third second stay out."""
    spec = ready / "configs/control.json"
    spec.write_text(json.dumps({c: {"first": 1, "last": 2} for c in CLIPS}))
    freeze(ready)
    d = LateDetector(per_clip=20)
    monkeypatch.setattr(evaluate_ttfd, "load_detector", lambda x: d)
    evaluate_ttfd.main(["--decision", str(ready / "results/final/decision.json"), "--clips", *CLIPS, "--out", str(ready / "out")])
    r = json.loads((ready / "out/ttfd.json").read_text())["clips"]["eval"]
    assert r["n_frames"] == 21 and r["seconds"] == pytest.approx(2.1)  # 0 ... 60, half a gap around frames 15 and 45


@pytest.mark.parametrize("change, match", [
    (lambda p: (p / "results/final/model.json").unlink(), "not accepted by import_final"),
    (lambda p: (p / "weights/w.pt").write_text("other"), "not accepted by import_final"),
    (lambda p: (p / "data/tracks/eval2.json").unlink(), "run build_tracks.py"), (lambda p: (p / "data/labels/eval2.json").unlink(), "no frame is checked by a human"),
    (lambda p: (p / "results/kd/selection.json").write_text(json.dumps({**json.loads((p / "results/kd/selection.json").read_text()), "trial": True})), "in a trial")])
def test_nothing_is_frozen_before_everything_is_ready(ready, change, match):
    change(ready)
    with pytest.raises(NotReady, match=match):
        freeze(ready)
    assert not (ready / "results/final/decision.json").exists()
