"""Gaps found by an independent audit on 26.12.2026. Every damaged example must be refused for its own reason, and the same example without
the damage must pass."""
import json

import pytest
from test_control import CLIPS, FakeDetector, project  # noqa: F401
from test_final_measurement import LateDetector, choose, freeze, ready  # noqa: F401

import evaluate
import evaluate_ttfd
from avd.common import sha256
from avd.control import NotReady, load_decision, preflight


def change(file, **kwargs):
    file.write_text(json.dumps({**json.loads(file.read_text()), **kwargs}))


def decision(p):
    return p / "results/final/decision.json"


def args(p, out="results/final"):
    return ["--decision", str(decision(p)), "--clips", *CLIPS, "--out", str(p / out)]


# ---- the undamaged example

def test_a_complete_example_is_frozen_and_checked(ready):  # noqa: F811
    freeze(ready)
    d = load_decision(decision(ready))
    preflight(d, CLIPS, video=True, tracks=True)
    assert {f"data/tracks/{c}.json" for c in CLIPS} | {"results/final/model.json", "results/kd/selection.json"} <= set(d.frozen)
    assert not list(decision(ready).parent.glob("*.part"))


# ---- 1. tracks belong to the decision

@pytest.mark.parametrize("damage", [
    lambda t: change(t, fps=5.0), lambda t: t.write_text(t.read_text() + " "), lambda t: t.write_text(t.read_text().replace("0.9", "0.8", 1))])
def test_a_track_file_changed_after_the_freeze_stops_the_time_metrics(ready, monkeypatch, damage):  # noqa: F811
    freeze(ready)
    damage(ready / "data/tracks/eval2.json")
    monkeypatch.setattr(evaluate_ttfd, "load_detector", lambda d: pytest.fail("the model was loaded"))
    with pytest.raises(NotReady, match="data/tracks/eval2.json has changed since the decision was frozen"):
        evaluate_ttfd.main(args(ready))


# ---- 2. the weights belong to the choice

@pytest.mark.parametrize("other", [dict(winner="kd"), dict(protocol_id="another"), dict(conf=0.12), dict(note="written again")])
def test_a_choice_made_after_the_import_is_refused(ready, other):  # noqa: F811
    change(ready / "results/kd/selection.json", **other)
    with pytest.raises(NotReady, match="the detector was accepted for another choice"):
        freeze(ready)
    assert not decision(ready).exists()
    choose(ready, **other)  # the detector of this very choice is imported: now it passes
    freeze(ready)


@pytest.mark.parametrize("damage, match", [
    (dict(variant="kd"), "variant"), (dict(training={"protocol_id": "another"}), "protocol_id"), (dict(sha256="0" * 64), "other weights"),
    (dict(checks={}), "acceptance"), (dict(parameters=500_000), "500 000")])
def test_a_model_file_that_contradicts_itself_is_refused(ready, damage, match):  # noqa: F811
    change(ready / "results/final/model.json", **damage)
    with pytest.raises(NotReady, match=match):
        freeze(ready)


def test_a_trial_is_refused_in_the_choice_and_in_the_model(ready):  # noqa: F811
    change(ready / "results/final/model.json", trial=True)
    with pytest.raises(NotReady, match="model.json: weights of a trial"):
        freeze(ready)
    choose(ready, trial=True)
    change(ready / "results/final/model.json", trial=False)
    with pytest.raises(NotReady, match="selection.json: the choice was made in a trial"):
        freeze(ready)
    choose(ready)
    freeze(ready)


# ---- 3. everything about the inputs is known before the detector is loaded

@pytest.mark.parametrize("damage, match", [
    (dict(fps=2.0), "eval2: 2.0 frames per second were extracted, the table needs 1"), (dict(native_fps=25.0), "eval2: the video has 30.00 fps, meta.json says 25"),
    (dict(n=4), "eval2: 3 frames in the folder, meta.json says 4"), (dict(width=1280), "eval2/00001.jpg: 1920x1080, but meta.json says 1280x1080"),
    (dict(fps="1"), "eval2: meta.json has no usable fps")])
def test_wrong_frame_data_is_found_before_the_detector(ready, monkeypatch, damage, match):  # noqa: F811
    change(ready / "data/frames/eval2/meta.json", **damage)
    monkeypatch.setattr(evaluate, "load_detector", lambda d: pytest.fail("the inputs should have been refused before loading a model"))
    with pytest.raises(NotReady, match=match):
        freeze(ready)
        evaluate.main(args(ready))
    assert not decision(ready).exists()


@pytest.mark.parametrize("damage, match", [
    (dict(fps=5.0), "fps 5.0 is not 30.0 / 3"), (dict(native_fps=25.0), "made at 25.0 fps, the video has 30"), (dict(index=[0, 3, 9]), "not evenly spaced"),
    (dict(index=[]), "no dense frames"), (dict(reviewed={"00001.jpg": 15, "00002.jpg": 45}), "does not cover every measured frame"),
    (dict(reviewed={"00001.jpg": 15, "00002.jpg": 45, "00003.jpg": 76}), "00003.jpg is not among the dense frames"),
    (dict(tracks={"0": []}), "no entry for 29 of 30 dense frames"), (dict(source={"video_sha256": "0", "teacher_sha256": "t"}), "made from another video"),
    (dict(source={}), "does not say what it was made from")])
def test_unusable_tracks_are_found_at_the_freeze(ready, damage, match):  # noqa: F811
    change(ready / "data/tracks/eval2.json", **damage)
    with pytest.raises(NotReady, match=match):
        freeze(ready)
    assert not decision(ready).exists()


def test_dense_tracks_may_have_another_rate_than_the_labels(ready):  # noqa: F811
    """Ten dense frames per second next to one labelled frame per second is the normal case; one dense frame per second could time nothing."""
    t = json.loads((ready / "data/tracks/eval.json").read_text())
    assert t["fps"] == 10 and json.loads((ready / "data/frames/eval/meta.json").read_text())["fps"] == 1.0
    freeze(ready)
    decision(ready).unlink()
    index = list(range(15, 90, 30))
    change(ready / "data/tracks/eval.json", fps=1.0, step=30, index=index, tracks={str(i): t["tracks"]["0"] for i in index})
    with pytest.raises(NotReady, match="1.0 dense frames per second are too few"):
        freeze(ready)


def test_a_broken_video_is_found_before_the_detector(ready):  # noqa: F811
    video = ready / "data/videos/eval2.mp4"
    good = video.read_bytes()
    video.write_bytes(b"not a video")
    change(ready / "data/tracks/eval2.json", source={"video_sha256": sha256(video), "teacher_sha256": "t"})
    with pytest.raises(NotReady, match="eval2.mp4 cannot be read"):
        freeze(ready)
    video.write_bytes(good)
    change(ready / "data/tracks/eval2.json", source={"video_sha256": sha256(video), "teacher_sha256": "t"})
    freeze(ready)


# ---- 4. a failed freeze leaves nothing, an interrupted measurement goes on

def test_a_failed_freeze_can_be_repeated(ready):  # noqa: F811
    labels = {c: (ready / f"data/labels/{c}.json").read_text() for c in CLIPS}
    for c in CLIPS:  # only the near vehicles are left: the band 200-400 m is empty in both clips
        (ready / f"data/labels/{c}.json").write_text(json.dumps({n: b[:1] for n, b in json.loads(labels[c]).items()}))
    with pytest.raises(NotReady, match="no reference vehicle at 200-400m"):
        freeze(ready)
    assert [p.name for p in decision(ready).parent.iterdir()] == ["model.json"]
    for c in CLIPS:
        (ready / f"data/labels/{c}.json").write_text(labels[c])
    freeze(ready)
    assert decision(ready).exists()


class Dies(FakeDetector):
    """The machine stops at the given call."""

    def __init__(self, at: int, base=FakeDetector, **k):
        super().__init__()
        self.at, self.inner = at, base(**k)

    def predict(self, img, **settings):
        self.calls += 1
        if self.calls == self.at:
            raise KeyboardInterrupt
        return self.inner.predict(img, **settings)


def test_measurement_goes_on_after_an_unfinished_second_clip(ready, monkeypatch):  # noqa: F811
    freeze(ready)
    out = ready / "results/final"
    monkeypatch.setattr(evaluate, "load_detector", lambda d: Dies(at=5))
    with pytest.raises(KeyboardInterrupt):
        evaluate.main(args(ready))
    first = out / "predictions/eval.json"
    before = first.read_bytes(), first.stat().st_mtime_ns
    assert not (out / "predictions/eval2.json").exists() and not (out / "metrics.json").exists() and not list(out.rglob("*.part"))

    second = FakeDetector()
    monkeypatch.setattr(evaluate, "load_detector", lambda d: second)
    evaluate.main(args(ready))
    assert second.calls == 3 and (first.read_bytes(), first.stat().st_mtime_ns) == before  # only the missing clip was predicted
    whole = FakeDetector()
    monkeypatch.setattr(evaluate, "load_detector", lambda d: whole)
    evaluate.main(args(ready, "uninterrupted"))
    assert json.loads((out / "metrics.json").read_text()) == json.loads((ready / "uninterrupted/metrics.json").read_text())
    with pytest.raises(NotReady, match="measured once"):
        evaluate.main(args(ready))


def test_time_measurement_goes_on_after_an_unfinished_second_clip(ready, monkeypatch):  # noqa: F811
    freeze(ready)
    out = ready / "results/final"
    monkeypatch.setattr(evaluate_ttfd, "load_detector", lambda d: Dies(at=40, base=LateDetector, per_clip=30))
    with pytest.raises(KeyboardInterrupt):
        evaluate_ttfd.main(args(ready))
    assert (out / "predictions_dense/eval.json").exists() and not (out / "ttfd.json").exists()
    second = LateDetector(per_clip=30)
    monkeypatch.setattr(evaluate_ttfd, "load_detector", lambda d: second)
    evaluate_ttfd.main(args(ready))
    assert second.calls == 30
    near = json.loads((out / "ttfd.json").read_text())["clips"]["all"]["bands"]["0-200m"]
    assert near["ttfd_mean_s"] == pytest.approx(0.4) and near["tracks"] == 2


def test_when_everything_is_predicted_the_model_is_not_loaded_again(ready, monkeypatch):  # noqa: F811
    freeze(ready)

    def stop(*a):
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(evaluate, "load_detector", lambda d: FakeDetector())
        m.setattr(evaluate, "measure", stop)
        with pytest.raises(KeyboardInterrupt):
            evaluate.main(args(ready))
    monkeypatch.setattr(evaluate, "load_detector", lambda d: pytest.fail("the model was loaded"))
    evaluate.main(args(ready))
    assert (ready / "results/final/metrics.json").exists()


@pytest.mark.parametrize("damage, match", [
    (lambda f: change(f, decision_sha256="0" * 64), "belongs to another decision"), (lambda f: change(f, device="cuda"), "was predicted on cuda"),
    (lambda f: change(f, frames={}), "does not hold the measured frames"), (lambda f: f.write_text("{"), "cannot be read")])
def test_foreign_predictions_are_neither_used_nor_replaced(ready, monkeypatch, damage, match):  # noqa: F811
    freeze(ready)
    monkeypatch.setattr(evaluate, "load_detector", lambda d: Dies(at=5))
    with pytest.raises(KeyboardInterrupt):
        evaluate.main(args(ready))
    f = ready / "results/final/predictions/eval.json"
    damage(f)
    kept = f.read_bytes()
    monkeypatch.setattr(evaluate, "load_detector", lambda d: pytest.fail("the model was loaded"))
    with pytest.raises(NotReady, match=match):
        evaluate.main(args(ready))
    assert f.read_bytes() == kept
