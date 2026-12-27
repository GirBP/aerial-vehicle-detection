import json

import pytest

import import_final
from avd.archive import Refused, write_zip
from avd.common import TRAIN_CLIPS, digest, load_json, save_json, sha256
from avd.control import ACCEPTANCE, acceptance_problems, choice_of
from avd.detector import Inference
from avd.kdrun import FILES
from import_final import agreement, clean_checkpoint, main

A, B = [10.0, 10.0, 50.0, 30.0, 0.8], [100.0, 100.0, 150.0, 130.0, 0.4]


def test_agreement_counts_partners_on_both_sides():
    near = [v + 0.2 for v in A[:4]] + [0.81]
    assert agreement([A, B], [near, B], 0.1) == 1.0
    assert agreement([A, B], [A], 0.1) == pytest.approx(2 / 3)
    assert agreement([A], [[*A[:4], 0.7]], 0.1) == 0.0  # the same place, another score
    assert agreement([A], [[200, 200, 240, 220, 0.8]], 0.1) == 0.0
    assert agreement([], [], 0.1) == 1.0 and agreement([A], [], 0.1) == 0.0
    assert agreement([A, B], [A], 0.5) == 1.0  # boxes below the threshold of the decision do not matter


def test_cleaned_checkpoint_keeps_the_weights_and_drops_the_history(tmp_path):
    import torch
    from ultralytics import YOLO

    from avd.common import CONFIGS
    from avd.training import weights_digest
    m = YOLO(str(CONFIGS / "wide.yaml"))
    m.model.names = {0: "vehicle"}
    m.model.args = {"data": "/content/secret/data.yaml", "project": "/content/jobs", "imgsz": 640, "task": "detect"}
    m.model.half()
    history = {"train_args": {"data": "/content/secret/data.yaml"}, "git": {"origin": "https://example.org/private"}, "optimizer": None}
    torch.save({"model": m.model, **history}, tmp_path / "raw.pt")
    clean_checkpoint(tmp_path / "raw.pt", tmp_path / "clean.pt")
    assert weights_digest(YOLO(str(tmp_path / "clean.pt")).model) == weights_digest(YOLO(str(tmp_path / "raw.pt")).model)
    body = (tmp_path / "clean.pt").read_bytes()
    assert b"/content" not in body and b"example.org" not in body and b"wide.yaml" not in body


def test_an_archive_of_another_choice_is_refused(tmp_path):
    choice = {"winner": "kd", "protocol_id": "p", "conf": 0.1, "trial": False, "inference": Inference().as_dict()}
    save_json(choice, tmp_path / "selection.json")
    save_json({**choice, "conf": 0.2}, tmp_path / "other.json")
    z = write_zip(tmp_path / "kd_final.zip", {"selection.json": tmp_path / "other.json"}, {"runs": ["kd_none_s0"]})
    args = [str(z), "--selection", str(tmp_path / "selection.json"), "--weights", str(tmp_path / "w.pt"), "--out", str(tmp_path / "out")]
    with pytest.raises(Refused, match="another choice"):
        main(args)
    (tmp_path / "w.pt").write_text("an earlier detector")
    with pytest.raises(Refused, match="imported once"):
        main(args)
    assert (tmp_path / "w.pt").read_text() == "an earlier detector" and not (tmp_path / "out").exists()
    assert json.loads((tmp_path / "selection.json").read_text())["conf"] == 0.1 and sha256(z)


NAMES = {c: ["00001.jpg"] for c in TRAIN_CLIPS}
SEEN = {"pred": [A, B], "scale": 1.0}


@pytest.fixture
def delivery(tmp_path, monkeypatch):
    """kd_final.zip of a finished run, the choice behind it, and a detector that opens on its own and finds the same boxes."""
    monkeypatch.setattr(import_final, "ROOT", tmp_path)
    monkeypatch.setattr(import_final, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(import_final, "clean_checkpoint", lambda source, target: target.write_bytes(b"clean " + source.read_bytes()))
    answer = {"parameters": 474_131, "names": {"0": "vehicle"}, "type": "DetectionModel", "project_modules": [], "boxes": {f"{c}/00001.jpg": [A, B] for c in TRAIN_CLIPS}}
    monkeypatch.setattr(import_final, "alone", lambda *a: answer)

    def make(**choice):
        protocol = {"settings": 1}
        choice = {"winner": "kd", "conf": 0.1, "protocol_id": digest(protocol), "trial": False, "inference": Inference().as_dict(), **choice}
        save_json(choice, tmp_path / "selection.json")
        run = tmp_path / "runs" / "kd_none_s0"
        save_json({c: {n: SEEN for n in names} for c, names in NAMES.items()}, run / "predictions.json")
        save_json([], run / "epochs.json")
        (run / "weights.pt").write_bytes(b"weights")
        (run / "results.csv").write_text("")
        rec = {"run_id": "kd_none_s0", "status": "done", "variant": "kd", "held_out": "", "seed": 0, "protocol": protocol, "protocol_id": digest(protocol),
               "files": {f: sha256(run / f) for f in FILES}, "environment": {}, "train_seconds": 1, "peak_memory": None, "fold": {}, "initial_weights": "w"}
        save_json(rec, run / "record.json")
        files = {f"runs/kd_none_s0/{f}": run / f for f in [*FILES, "record.json"]} | {"selection.json": tmp_path / "selection.json"}
        return write_zip(tmp_path / "kd_final.zip", files, {"runs": ["kd_none_s0"]})
    return tmp_path, make, answer


def run_import(root, z, *extra):
    main([str(z), "--selection", str(root / "selection.json"), *extra])


def left(root) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for d in ("weights", "results") for p in (root / d).rglob("*") if p.is_file())


def test_accepted_weights_are_bound_to_the_choice(delivery):
    root, make, _ = delivery
    run_import(root, make())
    weights, model, selection = root / "weights/vehicle_wide.pt", root / "results/final/model.json", root / "selection.json"
    m = load_json(model)
    assert m["selection"] == choice_of(selection) and m["selection"]["sha256"] == sha256(selection) and m["sha256"] == sha256(weights)
    assert m["trial"] is False and m["variant"] == "kd" and list(m["checks"]) == ACCEPTANCE
    assert acceptance_problems(weights, model, selection) == []
    assert left(root) == ["results/final/model.json", "weights/vehicle_wide.pt"]
    save_json({**load_json(selection), "conf": 0.2}, selection)
    assert any("another choice" in p for p in acceptance_problems(weights, model, selection))


def test_an_earlier_acceptance_is_never_touched(delivery):
    """A second import into the same folder, under another file name, must not replace or delete the model.json of the first."""
    root, make, _ = delivery
    z = make()
    run_import(root, z)
    model = root / "results/final/model.json"
    before = model.read_bytes()
    for extra in ([], ["--weights", str(root / "weights/second.pt")]):
        with pytest.raises(Refused, match="imported once"):
            run_import(root, z, *extra)
    assert model.read_bytes() == before and left(root) == ["results/final/model.json", "weights/vehicle_wide.pt"]


def test_an_import_cut_off_before_the_last_step_can_be_repeated(delivery):
    """The power fails after model.json is written and before the weights get their name."""
    root, make, _ = delivery
    z = make()
    run_import(root, z)
    (root / "weights/vehicle_wide.pt").unlink()
    run_import(root, z)
    assert acceptance_problems(root / "weights/vehicle_wide.pt", root / "results/final/model.json", root / "selection.json") == []


def test_a_trial_never_enters_the_final_folders(delivery, tmp_path):
    root, make, _ = delivery
    z = make(trial=True)
    aside = ["--weights", str(root / "trial/w.pt"), "--out", str(root / "trial/final")]
    for extra in ([], aside[:2], aside[2:], ["--weights", str(root / "weights/other.pt"), *aside[2:]], [*aside[:2], "--out", str(root / "results/final/trial")]):
        with pytest.raises(Refused, match="a trial never goes into"):
            run_import(root, z, *extra)
        assert left(root) == []
    run_import(root, z, *aside)
    assert load_json(root / "trial/final/model.json")["trial"] is True and left(root) == []


def test_a_choice_without_the_mark_of_a_trial_is_not_trusted(delivery):
    root, make, _ = delivery
    z = make(trial=None)
    with pytest.raises(Refused, match="a trial never goes into"):
        run_import(root, z)


@pytest.mark.parametrize("wrong, match", [
    (dict(parameters=500_000), "fewer than 500 000 parameters"), (dict(names={"0": "car"}), "one class, vehicle"),
    (dict(project_modules=["avd"]), "nothing of this project"),
    (dict(boxes={f"{c}/00001.jpg": [] for c in TRAIN_CLIPS}), "boxes agree")])
def test_refused_weights_leave_nothing(delivery, wrong, match):
    root, make, answer = delivery
    z = make()
    good = dict(answer)
    answer.update(wrong)
    with pytest.raises(Refused, match=match):
        run_import(root, z)
    assert left(root) == []
    answer.update(good)  # and the import can be repeated
    run_import(root, z)
    assert left(root) == ["results/final/model.json", "weights/vehicle_wide.pt"]


@pytest.mark.parametrize("where", ["clean_checkpoint", "alone", "agreement", "save_atomic"])
def test_an_exception_at_any_step_leaves_no_unchecked_weights(delivery, monkeypatch, where):
    root, make, _ = delivery
    z = make()

    def fails(*a, **k):
        raise RuntimeError("no space left")
    with monkeypatch.context() as m:
        if where == "clean_checkpoint":  # stops after a part of the file is written
            m.setattr(import_final, where, lambda source, target: target.write_bytes(b"half") and fails())
        else:
            m.setattr(import_final, where, fails)
        with pytest.raises(RuntimeError, match="no space"):
            run_import(root, z)
    assert left(root) == []
    run_import(root, z)
    assert left(root) == ["results/final/model.json", "weights/vehicle_wide.pt"]
