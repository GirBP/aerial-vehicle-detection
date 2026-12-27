"""Runs of the paired series: complete or repeated, scored on the held-out clip only; the merge refuses everything that is not a full equal set."""
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from ultralytics import YOLO

import merge_kd
from avd import detector, distance, kdrun, merging, selection, trainset
from avd.archive import Refused, write_zip
from avd.common import TRAIN_CLIPS, digest, load_json, save_json, sha256
from avd.distill import KDConfig
from avd.kdrun import FILES, PARTS, Plan, problems_of, protocol, run_id, train_one

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "colab"))
import kd_train  # noqa: E402

GOLD = ["00001.jpg", "00002.jpg"]
CAR = [100.0, 100.0, 158.0, 123.0]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Two golden frames and four tiles per clip; the control clips are absent on purpose: reading one would fail."""
    rng = np.random.default_rng(0)
    for module in (kdrun, merging, detector, distance, trainset):
        for name in ("FRAMES", "GOLDEN", "LABELS", "TILES"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, tmp_path / name.lower())
    monkeypatch.setattr(merge_kd, "OUT", tmp_path / "merged")
    monkeypatch.setattr(kd_train, "JOBS", tmp_path / "jobs")
    distance.frame_size.cache_clear()
    save_json({c: GOLD for c in TRAIN_CLIPS}, tmp_path / "golden")
    for c in TRAIN_CLIPS:
        save_json({"width": 640, "height": 384, "fps": 1.0, "n": 2}, tmp_path / f"frames/{c}/meta.json")
        save_json({n: [[*CAR, 1.0, 0.0]] for n in GOLD}, tmp_path / f"labels/{c}.json")
        for n in GOLD:
            cv2.imwrite(str(tmp_path / f"frames/{c}/{n}"), rng.integers(0, 255, (384, 640, 3), np.uint8))
        for i in range(4):
            for kind in ("images", "labels"):
                (tmp_path / "tiles" / kind / "train").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(tmp_path / f"tiles/images/train/{c}_{i:05d}_0_0.jpg"), rng.integers(0, 255, (160, 160, 3), np.uint8))
            (tmp_path / f"tiles/labels/train/{c}_{i:05d}_0_0.txt").write_text("0 0.5 0.5 0.2 0.1")
    yield tmp_path
    distance.frame_size.cache_clear()


@pytest.fixture(scope="module")
def teacher(tmp_path_factory):
    path = tmp_path_factory.mktemp("t") / "teacher.pt"
    torch.manual_seed(1)
    YOLO("yolo26n.yaml").save(path)
    return path


def tiny(teacher) -> Plan:
    return Plan(epochs=1, batch=4, kd=KDConfig(teacher_sha256=sha256(teacher)), smoke=True, imgsz=160)


def test_a_run_reads_only_the_held_out_clip_and_proves_its_files(project, teacher, monkeypatch):
    read, real = [], kdrun.read_image
    monkeypatch.setattr(kdrun, "read_image", lambda p: read.append(Path(p)) or real(p))
    folder = train_one("kd", "B", 0, tiny(teacher), project / "out", project / "jobs", teacher, "cpu", 0)
    assert [p.parent.name + "/" + p.name for p in read] == ["B/00001.jpg", "B/00002.jpg"]
    r = load_json(folder / "record.json")
    assert problems_of(folder, r["protocol_id"]) == [] and set(load_json(folder / "predictions.json")) == {"B"}
    assert r["fold"]["clips"] == ["A", "C", "D"] and r["predicted_clips"] == ["B"] and not r["seen_in_training"]
    assert r["parameters"] == 474_131 and r["teacher"]["unchanged"] and len(r["batch_fingerprints"]) == 1
    text = "".join((folder / f).read_text() for f in ("record.json", "predictions.json", "epochs.json"))
    assert '"ap' not in text.lower()  # a run is not scored where it is trained, on any clip
    assert str(Path.home()) not in text and str(project) not in text  # no local paths travel with the results

    (folder / "weights.pt").write_bytes(b"cut off")
    assert problems_of(folder) == [f"{folder.name}: weights.pt is damaged, its hash differs"]
    (folder / "record.json").unlink()
    assert "not finished" in problems_of(folder)[0]


def test_final_training_uses_all_clips_and_says_that_it_has_seen_them(project, teacher):
    folder = train_one("control", "", 0, tiny(teacher), project / "out", project / "jobs", teacher, "cpu", 0)
    r = load_json(folder / "record.json")
    assert folder.name == "control_none_s0" and r["fold"]["clips"] == TRAIN_CLIPS and r["seen_in_training"] and r["teacher"] is None


def fake_run(root: Path, variant: str, c: str, seed: int = 0, score: float = 0.9, plan: Plan | None = None, **change) -> Path:
    """A complete run on disk without a training."""
    name, proto = run_id(variant, c, seed), protocol(plan or Plan())
    f = root / "runs" / name
    f.mkdir(parents=True)
    save_json({c: {n: {"pred": [[*(3 * v for v in CAR), score]], "scale": 3.0} for n in GOLD}}, f / "predictions.json")
    save_json([{"epoch": 1}], f / "epochs.json")
    (f / "weights.pt").write_text(name)
    (f / "results.csv").write_text("epoch")
    rec = {"run_id": name, "status": "done", "variant": variant, "held_out": c, "seed": seed, "protocol": proto, "protocol_id": digest(proto), "parameters": 474_131,
           "environment": {"gpu": "L4"}, "rule_code": kdrun.rule_code(),
           "fold": {"clips": [x for x in TRAIN_CLIPS if x != c], "digest": c}, "initial_weights": f"w{seed}", "seen_in_training": False,
           "batch_fingerprints": [f"{c}{seed}{e}" for e in range(proto["settings"]["epochs"])], "predicted_clips": [c], "total_seconds": 60.0,
           "files": {x: sha256(f / x) for x in FILES}, **change}
    save_json(rec, f / "record.json")
    return f


def archive(root: Path, name: str) -> Path:
    files = {p.relative_to(root).as_posix(): p for p in (root / "runs").rglob("*") if p.is_file()}
    return write_zip(root.parent / name, files, {"part": name})


def parts(project, tweak=None, **scores) -> list[Path]:
    out = []
    for part in ("1", "2"):
        root = project / f"part{part}"
        shutil.rmtree(root, ignore_errors=True)
        for c in PARTS[part]:
            for v in ("control", "kd"):
                fake_run(root, v, c, score=scores.get(v, 0.9), **(tweak(v, c) if tweak else {}))
        out.append(archive(root, f"kd_part{part}.zip"))
    return out


def merge(files, *extra):
    merge_kd.main([*map(str, files), *extra])


def test_two_parts_are_joined_and_the_rule_is_applied(project, capsys):
    merge(parts(project))
    s = load_json(project / "merged/selection.json")
    assert s["winner"] == "control" and s["protocol_id"] == digest(protocol(Plan())) and len(list((project / "merged/runs").iterdir())) == 8
    assert "Обрано: **без KD**" in (project / "merged/summary.md").read_text() and "Це один seed" in capsys.readouterr().out
    with pytest.raises(Refused, match="the choice is made once"):
        merge(parts(project))


def test_one_archive_with_everything_is_accepted(project):
    for c in TRAIN_CLIPS:
        for v in ("control", "kd"):
            fake_run(project / "one", v, c)
    merge([archive(project / "one", "kd_partall.zip")])
    assert (project / "merged/selection.json").exists()


def test_the_work_can_be_finished_without_kd(project):
    for c in TRAIN_CLIPS:
        fake_run(project / "one", "control", c)
    z = archive(project / "one", "kd_partall.zip")
    with pytest.raises(Refused, match="missing runs"):
        merge([z])
    merge([z], "--without-kd")
    assert load_json(project / "merged/selection.json")["winner"] == "control"


@pytest.mark.parametrize("tweak, match", [
    (lambda v, c: {"initial_weights": v}, "started from other weights"), (lambda v, c: {"batch_fingerprints": [v] * 40}, "saw other batches"),
    (lambda v, c: {"environment": {"gpu": v}}, "ran on other hardware"), (lambda v, c: {"environment": {"gpu": "T4" if c in "AB" else "L4"}}, "had different GPUs"),
    (lambda v, c: {"parameters": 1}, "unexpected size"), (lambda v, c: {"seen_in_training": c == "D"}, "training clips"),
    (lambda v, c: {"fold": {"clips": TRAIN_CLIPS, "digest": c}}, "held-out clip was trained on"),
    (lambda v, c: {"predicted_clips": TRAIN_CLIPS}, "another clip was predicted"),
    (lambda v, c: {"plan": Plan(epochs=2, batch=4, smoke=True)}, "--smoke"),
    (lambda v, c: {"plan": Plan(epochs=100)}, "another protocol than this project"),
    (lambda v, c: {"plan": Plan(epochs=100)} if c == "C" else {}, "different protocols")])
def test_unequal_series_are_refused(project, tweak, match):
    with pytest.raises(Refused, match=match):
        merge(parts(project, tweak))
    assert not (project / "merged/selection.json").exists()


def test_a_later_change_of_the_metrics_is_reported_not_refused(project, monkeypatch):
    """The trainings stay valid when the scoring code changes; the summary says that it has changed since the package was built."""
    z = parts(project, lambda v, c: {"rule_code": {**kdrun.rule_code(), "src/avd/metrics.py": "an earlier version"}})
    merge(z)
    s = load_json(project / "merged/selection.json")
    assert s["rule_changed_since_packing"] == ["src/avd/metrics.py"] and "src/avd/metrics.py" in (project / "merged/summary.md").read_text()


def test_unchanged_metrics_leave_no_remark(project):
    merge(parts(project))
    assert load_json(project / "merged/selection.json")["rule_changed_since_packing"] == [] and "змінився" not in (project / "merged/summary.md").read_text()


def test_the_training_protocol_covers_what_shapes_a_training():
    code = set(protocol(Plan())["code"])
    assert {f"src/avd/{m}.py" for m in ("training", "distill", "crossval", "detector", "tiles", "trainset", "images", "kdrun", "common")} | {"configs/wide.yaml"} == code
    assert set(kdrun.rule_code()) == {f"src/avd/{m}.py" for m in ("selection", "metrics", "boxes", "distance")}


def test_a_different_gpu_is_accepted_only_on_request(project):
    z = parts(project, lambda v, c: {"environment": {"gpu": "T4" if c in "AB" else "L4"}})
    merge(z, "--allow-different-gpu")
    assert "L4, T4" in (project / "merged/summary.md").read_text()


def test_missing_repeated_and_damaged_results_are_refused(project):
    one, two = parts(project)
    with pytest.raises(Refused, match="missing runs.*control_noC_s0"):
        merge([one])
    with pytest.raises(Refused, match="more than one archive"):
        merge([one, two, shutil.copy(one, project / "again.zip")])
    cut = project / "cut.zip"
    cut.write_bytes(two.read_bytes()[:-200])
    with pytest.raises(Refused, match="cannot be read"):
        merge([one, cut])
    changed = project / "changed.zip"
    with zipfile.ZipFile(two) as src, zipfile.ZipFile(changed, "w") as dst:
        for n in src.namelist():
            dst.writestr(n, b"{}" if n == "runs/kd_noD_s0/predictions.json" else src.read(n))
    with pytest.raises(Refused, match="damaged files.*kd_noD_s0"):
        merge([one, changed])
    with pytest.raises(Refused, match="cannot be read"):
        merge([one, project / "absent.zip"])


@pytest.mark.parametrize("prediction, match", [
    ({"A": {n: {"pred": [], "scale": 1.0} for n in GOLD}}, "other frames"), ({"D": {"00001.jpg": {"pred": [], "scale": 1.0}}}, "other frames"),
    ({"D": {n: {"pred": [[1, 1, 2, 2, float("nan")]], "scale": 1.0} for n in GOLD}}, "broken box"),
    ({"D": {n: {"pred": [[1, 1, 2, 2, 0.001]], "scale": 1.0} for n in GOLD}}, "broken box")])
def test_predictions_of_other_clips_or_broken_ones_are_refused(project, prediction, match):
    parts(project)
    f = project / "part2/runs/kd_noD_s0"
    save_json(prediction, f / "predictions.json")
    r = load_json(f / "record.json")
    r["files"]["predictions.json"] = sha256(f / "predictions.json")
    save_json(r, f / "record.json")
    with pytest.raises(Refused, match=match):
        merge([project / "kd_part1.zip", archive(project / "part2", "kd_part2.zip")])


class Args:
    """Arguments of the driver."""

    def __init__(self, out, **k):
        self.out, self.part, self.seeds, self.without_kd, self.smoke, self.teacher, self.device, self.workers = out, "1", [0], False, False, "", "cpu", 0
        self.selection = None
        self.__dict__.update(k)


def home(out, plan: Plan | None = None) -> Path:
    """Where the driver keeps a series."""
    plan = plan or Plan()
    return out / f"{'smoke' if plan.smoke else 'full'}-{digest(protocol(plan))[:12]}"


def tree(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.fixture
def driver(project, monkeypatch):
    """The real driver with a stand-in for the child process. It trains nothing, writes the files of a complete run, and can die on request."""
    monkeypatch.setattr(kd_train, "environment", lambda device: {"gpu": "L4"})
    monkeypatch.setattr(kd_train, "check_versions", lambda: None)
    monkeypatch.setattr(kd_train, "get_teacher", lambda a: "teacher.pt")
    trained, deaths = [], []

    def child(a, *args, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"log of a {'trial' if a.smoke else 'full'} run")
        if args[0] == "check-one":
            save_json({"problems": [], "variants": {v: {"seconds_per_epoch": 1.0, "peak_gb": 1.0} for v in ("control", "kd")}}, log.with_suffix(".json"))
            return 0
        v, c, plan = args[args.index("--variant") + 1], args[args.index("--held-out") + 1], kd_train.plan_of(a)
        name, root = run_id(v, c, 0), home(a.out, plan)
        trained.append(("smoke " if plan.smoke else "full ") + name)
        if name in deaths:
            deaths.remove(name)
            (root / "runs" / name).mkdir(parents=True)
            (root / "runs" / name / "weights.pt").write_text("half")
            raise KeyboardInterrupt
        shutil.rmtree(root / "runs" / name, ignore_errors=True)
        fake_run(root, v, c, plan=plan, score=0.4 if plan.smoke else 0.9)
        return 0
    monkeypatch.setattr(kd_train, "child", child)

    def everything(**k):
        for step in (kd_train.check, kd_train.run, kd_train.pack):
            step(Args(project / "out", **k))
    return project / "out", everything, trained, deaths


def test_a_trial_between_two_full_series_leaves_no_trace(driver, monkeypatch):
    """real -> smoke -> real in one folder of Google Drive, both notebooks, with an interruption of the second part."""
    out, everything, trained, deaths = driver
    everything(part="1")
    deaths.append("kd_noC_s0")
    with pytest.raises(KeyboardInterrupt):
        everything(part="2")
    full, trial = home(out), home(out, kdrun.SMOKE)
    assert full != trial and len(trained) == 6
    before = tree(full)

    everything(part="1", smoke=True)
    everything(part="2", smoke=True)
    assert tree(full) == before  # not one byte and not one date of the full series has changed
    assert len(trained) == 14 and {t.split()[0] for t in trained[6:]} == {"smoke"}

    kept = tree(trial)
    del trained[:]
    everything(part="1")
    assert trained == []  # everything of the first part is recognised after the trial
    everything(part="2")
    assert trained == ["full kd_noC_s0", "full control_noD_s0", "full kd_noD_s0"]  # the interrupted run and those after it
    assert tree(trial) == kept
    zips = {p.relative_to(out).as_posix() for p in out.rglob("*.zip")}
    assert zips == {f"{h.name}/kd_part{n}_{h.name}.zip" for h in (full, trial) for n in "12"}
    merge([full / f"kd_part{n}_{full.name}.zip" for n in "12"])
    s = load_json(merge_kd.OUT / "selection.json")
    assert s["conf"] == 0.9 and s["protocol_id"].startswith(full.name.removeprefix("full-"))  # the scores of the full runs, not of the trial
    monkeypatch.setattr(merge_kd, "OUT", out / "again")
    with pytest.raises(Refused, match="--smoke"):  # one archive of each kind
        merge([full / f"kd_part1_{full.name}.zip", trial / f"kd_part2_{trial.name}.zip"])


def test_a_later_protocol_gets_its_own_folder(driver, monkeypatch):
    out, everything, _, _ = driver
    everything(part="1")
    old = home(out)
    before = tree(old)
    monkeypatch.setattr(kd_train, "Plan", lambda: Plan(epochs=50))
    kd_train.check(Args(out))
    assert kd_train.series(Args(out)) != old and kd_train.series(Args(out)).name.startswith("full-") and tree(old) == before


def test_archives_of_other_content_have_other_names(driver):
    out, everything, _, _ = driver
    everything(part="1")
    both = tree(home(out))
    kd_train.pack(Args(out, without_kd=True))
    names = {p.name for p in home(out).glob("*.zip")}
    assert names == {f"kd_part1_{home(out).name}.zip", f"kd_part1_control-only_{home(out).name}.zip"}
    assert both.items() <= tree(home(out)).items()


def test_a_complete_run_is_never_trained_over(project, monkeypatch):
    """The last guard, in the process that trains: whatever started it, a finished run stays."""
    monkeypatch.setattr(kd_train, "train_one", lambda *a, **k: pytest.fail("a training was about to replace a finished run"))
    a = Args(project / "out", variant="control", held_out="A")
    for plan in (Plan(), Plan(epochs=50)):  # of this protocol, and of another one, copied into the folder by hand
        shutil.rmtree(home(a.out), ignore_errors=True)
        fake_run(home(a.out), "control", "A", plan=plan)
        with pytest.raises(SystemExit, match="holds a complete run"):
            kd_train.one(a)


def test_an_unfinished_run_is_trained_again(project, monkeypatch):
    called = []
    monkeypatch.setattr(kd_train, "train_one", lambda *a, **k: called.append(a))
    a = Args(project / "out", variant="control", held_out="A")
    (fake_run(home(a.out), "control", "A") / "record.json").unlink()
    kd_train.one(a)
    assert called[0][:3] == ("control", "A", 0) and called[0][4] == home(a.out)


def test_final_training_reads_the_choice_from_the_folder_of_its_series(driver):
    out, _, trained, _ = driver
    save_json({"winner": "kd", "protocol_id": digest(protocol(Plan()))}, home(out) / "selection.json")
    save_json({"winner": "control", "protocol_id": digest(protocol(kdrun.SMOKE))}, home(out, kdrun.SMOKE) / "selection.json")
    kd_train.final(Args(out))
    kd_train.final(Args(out, smoke=True))
    assert trained == ["full kd_none_s0", "smoke control_none_s0"]
    zips = {p.relative_to(out).as_posix() for p in out.rglob("*.zip")}
    full, trial = home(out).name, home(out, kdrun.SMOKE).name
    assert zips == {f"{full}/kd_final_kd_{full}.zip", f"{trial}/kd_final_control_{trial}.zip"}


def test_interrupted_series_goes_on_with_the_incomplete_run_only(project, monkeypatch):
    out, trained = project / "out", []
    pid = digest(protocol(Plan()))
    passed = {"passed": True, "protocol_id": pid, "environment": {"gpu": "L4"}, "folds": {c: {"variants": {"control": 1, "kd": 1}} for c in "AB"}}
    save_json(passed, home(out) / "check_part1/check.json")
    monkeypatch.setattr(kd_train, "environment", lambda device: {"gpu": "L4"})
    monkeypatch.setattr(kd_train, "get_teacher", lambda a: "teacher.pt")

    def child(a, *args, log):
        v, c = args[args.index("--variant") + 1], args[args.index("--held-out") + 1]
        trained.append(run_id(v, c, 0))
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("log")
        if trained == ["control_noA_s0", "kd_noA_s0"]:  # the session dies in the middle of the second training
            (home(out) / "runs/kd_noA_s0").mkdir(parents=True)
            (home(out) / "runs/kd_noA_s0/weights.pt").write_text("half")
            raise KeyboardInterrupt
        shutil.rmtree(home(out) / "runs" / trained[-1], ignore_errors=True)
        fake_run(home(out), v, c)
        return 0
    monkeypatch.setattr(kd_train, "child", child)
    with pytest.raises(KeyboardInterrupt):
        kd_train.run(Args(out))
    kd_train.run(Args(out))
    assert trained == ["control_noA_s0", "kd_noA_s0", "kd_noA_s0", "control_noB_s0", "kd_noB_s0"]
    kd_train.run(Args(out))
    assert len(trained) == 5  # nothing is trained twice
    kd_train.pack(Args(out))
    assert zipfile.ZipFile(home(out) / f"kd_part1_{home(out).name}.zip").testzip() is None

    (home(out) / "runs/kd_noB_s0/predictions.json").write_text("{}")
    with pytest.raises(SystemExit, match="kd_noB_s0: predictions.json is damaged"):
        kd_train.pack(Args(out))


def test_success_is_judged_by_the_files(project, monkeypatch, capsys):
    out = project / "out"
    passed = {"passed": True, "protocol_id": digest(protocol(Plan())), "environment": {"gpu": "L4"}, "folds": {c: {"variants": {"control": 1, "kd": 1}} for c in "AB"}}
    save_json(passed, home(out) / "check_part1/check.json")
    monkeypatch.setattr(kd_train, "environment", lambda device: {"gpu": "L4"})
    monkeypatch.setattr(kd_train, "get_teacher", lambda a: "teacher.pt")

    def child(a, *args, log):  # ends "successfully" without results
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("DONE")
        return 0
    monkeypatch.setattr(kd_train, "child", child)
    with pytest.raises(SystemExit, match="not finished"):
        kd_train.run(Args(out))
    assert "no record.json" in capsys.readouterr().out


def test_nothing_long_starts_without_a_passed_check(project, monkeypatch):
    monkeypatch.setattr(kd_train, "environment", lambda device: {"gpu": "L4"})
    good = {"passed": True, "protocol_id": digest(protocol(Plan())), "environment": {"gpu": "L4"}, "folds": {c: {"variants": {"control": 1, "kd": 1}} for c in "AB"}}
    for change in (None, {"passed": False}, {"protocol_id": "other"}, {"environment": {"gpu": "T4"}}, {"folds": {"A": good["folds"]["A"]}}):
        if change:
            save_json(good | change, project / "out/check/check.json")
        with pytest.raises(SystemExit, match="run the check first"):
            kd_train.run(Args(project / "out"))


def test_a_series_does_not_go_on_with_another_gpu(project, monkeypatch):
    out = project / "out"
    fake_run(home(out), "control", "A", environment={"gpu": "T4"})
    monkeypatch.setattr(kd_train, "environment", lambda device: {"gpu": "L4"})
    good = {"passed": True, "protocol_id": digest(protocol(Plan())), "environment": {"gpu": "L4"}, "folds": {c: {"variants": {"control": 1, "kd": 1}} for c in "AB"}}
    save_json(good, home(out) / "check_part1/check.json")
    monkeypatch.setattr(kd_train, "get_teacher", lambda a: pytest.fail("a training was about to start"))
    with pytest.raises(SystemExit, match="control_noA_s0 was made with .*T4"):
        kd_train.run(Args(out))


def test_two_notebooks_can_share_one_folder(project, monkeypatch):
    """Both parts write to the same Google Drive: neither may touch the check of the other."""
    out = project / "out"
    monkeypatch.setattr(kd_train, "environment", lambda device: {"gpu": "L4"})
    monkeypatch.setattr(kd_train, "check_versions", lambda: None)
    monkeypatch.setattr(kd_train, "get_teacher", lambda a: "teacher.pt")

    def child(a, *args, log):
        save_json({"problems": [], "variants": {v: {"seconds_per_epoch": 1.0, "peak_gb": 1.0} for v in ("control", "kd")}}, log.with_suffix(".json"))
        return 0
    monkeypatch.setattr(kd_train, "child", child)
    kd_train.check(Args(out))
    kd_train.check(Args(out, part="2"))
    assert kd_train.passed_check(Args(out), {"gpu": "L4"}) and kd_train.passed_check(Args(out, part="2"), {"gpu": "L4"})
    assert not kd_train.passed_check(Args(out, part="all"), {"gpu": "L4"})


def test_stopping_the_driver_stops_the_training(tmp_path):
    """The notebook ends the driver with SIGTERM; the training below it must not stay on the GPU."""
    import signal
    import subprocess
    import time
    pid = tmp_path / "pid"
    training = f"import os, time, pathlib; pathlib.Path({str(pid)!r}).write_text(str(os.getpid())); time.sleep(60)"
    code = (f"import sys; sys.path.insert(0, {str(Path(kd_train.__file__).parent)!r}); import kd_train, pathlib\n"
            f"kd_train.stop_children_on_sigterm()\n"
            f"class A: out, device, workers, teacher, smoke, without_kd = 'o', 'cpu', 0, '', False, False\n"
            f"kd_train.sys.executable, kd_train.__file__ = {sys.executable!r}, '-c'\n"
            f"kd_train.child(A, {training!r}, log=pathlib.Path({str(tmp_path / 'log')!r}))")
    p = subprocess.Popen([sys.executable, "-c", code])
    for _ in range(200):
        if pid.exists() and pid.read_text():
            break
        time.sleep(0.05)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=10) != 0
    child = int(pid.read_text())
    for _ in range(100):
        alive = subprocess.run(["ps", "-p", str(child), "-o", "stat="], capture_output=True, text=True).stdout.strip()
        if not alive or alive.startswith("Z"):
            return
        time.sleep(0.05)
    pytest.fail("the training goes on without its driver")


def test_final_training_needs_the_choice_of_the_merge(project):
    with pytest.raises(SystemExit, match="selection.json is needed"):
        kd_train.final(Args(project / "out", selection=None))
    save_json({"winner": "kd", "protocol_id": "other"}, project / "selection.json")
    with pytest.raises(SystemExit, match="another protocol"):
        kd_train.final(Args(project / "out", selection=str(project / "selection.json")))


def test_the_parts_cover_every_clip_once():
    assert sorted(PARTS["1"] + PARTS["2"]) == PARTS["all"] == TRAIN_CLIPS and selection.CANDIDATES == ["control", "kd"]


# ---- one notebook: everything from the check to the final detector without a hand in between

STEPS = ("check", "run", "pack", "choose", "final", "collect")


def whole(out, **k):
    for step in STEPS:
        getattr(kd_train, step)(Args(out, part="all", **k))


def test_one_environment_goes_from_the_check_to_the_result(driver, tmp_path, monkeypatch):
    out, _, trained, _ = driver
    whole(out)
    h = home(out)
    assert len(trained) == 9 and trained[-1] == "full control_none_s0"  # both variants find the same here, so the simpler one wins
    result = h / f"avd_kd_results_{h.name}.zip"
    with zipfile.ZipFile(result) as z:
        assert set(z.namelist()) == {f"kd_partall_{h.name}.zip", f"kd_final_control_{h.name}.zip", "selection.json", "summary.md", "MANIFEST.json"}
    # at home the choice is made again from the same runs, and it is the same choice
    monkeypatch.setattr(merge_kd, "OUT", tmp_path / "at_home")
    merge([result])
    assert load_json(tmp_path / "at_home/selection.json") == load_json(h / "selection.json")

    before = tree(h)
    monkeypatch.setattr(kd_train, "get_teacher", lambda a: pytest.fail("the teacher is not needed any more"))
    whole(out)
    assert len(trained) == 9 and tree(h) == before  # a second start trains nothing and rewrites nothing


def test_an_interrupted_night_goes_on_where_it_stopped(driver):
    out, _, trained, deaths = driver
    deaths += ["kd_noC_s0", "control_none_s0"]
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            whole(out)
    whole(out)
    assert sorted(trained) == sorted([f"full {run_id(v, c, 0)}" for c in TRAIN_CLIPS for v in ("control", "kd")] + ["full kd_noC_s0"] + ["full control_none_s0"] * 2)


def test_the_choice_is_made_once(driver):
    out, _, trained, _ = driver
    whole(out)
    f = home(out) / "selection.json"
    save_json({**load_json(f), "conf": 0.123}, f)
    kept = f.read_bytes()
    with pytest.raises(SystemExit, match="the choice is made once"):
        kd_train.choose(Args(out, part="all"))
    assert f.read_bytes() == kept


def test_a_part_of_the_series_is_not_enough_for_a_choice(driver):
    out, everything, _, _ = driver
    everything(part="1")
    with pytest.raises(SystemExit, match="needs all four folds"):
        kd_train.choose(Args(out, part="1"))
    with pytest.raises(SystemExit, match="there is no .*kd_partall"):
        kd_train.choose(Args(out, part="all"))
    assert not (home(out) / "selection.json").exists()


def test_result_without_the_final_training_or_without_kd(driver):
    out, _, trained, _ = driver
    for step in ("check", "run", "pack", "choose", "collect"):
        getattr(kd_train, step)(Args(out, part="all", without_kd=True))
    h = home(out)
    assert not any("kd_no" in t for t in trained)
    with zipfile.ZipFile(h / f"avd_kd_results_{h.name}.zip") as z:
        assert set(z.namelist()) == {f"kd_partall_control-only_{h.name}.zip", "selection.json", "summary.md", "MANIFEST.json"}


def test_a_refused_archive_stops_before_the_final_training(driver, monkeypatch):
    out, _, trained, _ = driver
    for step in ("check", "run", "pack"):
        getattr(kd_train, step)(Args(out, part="all"))
    monkeypatch.setattr(merging, "PARAMETERS", 1)
    with pytest.raises(SystemExit, match="REFUSED: .*unexpected size"):
        kd_train.choose(Args(out, part="all"))
    assert not (home(out) / "selection.json").exists() and len(trained) == 8


def test_numbers_are_written_so_that_another_processor_agrees():
    """The choice is computed in Colab and again at home. Sums of floats differ there in the last digit, the files must not."""
    a = {"x": 0.1 + 0.2, "y": [1 / 3, None, True, 3, "s"], 0: {"z": 0.09}}
    b = {"x": 0.3, "y": [1 / 3 + 1e-16, None, True, 3, "s"], 0: {"z": 0.09}}
    assert a != b and merging.tidy(a) == merging.tidy(b) and merging.tidy(a)[0]["z"] == 0.09 and merging.tidy(a)["y"][2] is True


def test_another_gpu_is_refused_before_the_check(driver, monkeypatch, capsys):
    """After a break Colab may give another GPU. The series cannot go on there, and the check of the first GPU must stay as it was."""
    out, _, trained, deaths = driver
    deaths.append("kd_noB_s0")
    with pytest.raises(KeyboardInterrupt):
        whole(out)
    before, n = tree(home(out)), len(trained)
    monkeypatch.setattr(kd_train, "environment", lambda device: {"gpu": "T4"})
    monkeypatch.setattr(kd_train, "get_teacher", lambda a: pytest.fail("a check was about to start"))
    with pytest.raises(SystemExit, match="control_noA_s0 was made with .*L4.*now it is .*T4"):
        kd_train.check(Args(out, part="all"))
    assert tree(home(out)) == before and len(trained) == n


def test_only_the_final_training_is_left_after_a_break(driver, monkeypatch):
    """With eight complete runs nothing is checked and nothing is compared again, so the final training may go to any GPU."""
    out, _, trained, deaths = driver
    deaths.append("control_none_s0")
    with pytest.raises(KeyboardInterrupt):
        whole(out)
    kept = {k: v for k, v in tree(home(out)).items() if "none" not in k}
    monkeypatch.setattr(kd_train, "environment", lambda device: {"gpu": "A100"})
    del trained[:]
    whole(out)
    after = tree(home(out))
    assert trained == ["full control_none_s0"] and {k: after[k] for k in kept} == kept


def test_the_forecast_counts_the_final_training():
    seconds = [{"control": 6.0, "kd": 18.0}] * 4  # 96 s an epoch over the four folds; the slower variant on four clips instead of three: 24 s
    text = kd_train.forecast(Args(None, part="all"), seconds)
    assert "8 trainings will take about 64 min" in text and "the final one up to 16 min more" in text
    assert "final" not in kd_train.forecast(Args(None, part="1"), seconds[:2])


def test_a_relative_path_to_the_teacher_reaches_the_training(project, monkeypatch):
    """The trainings start in another folder than the driver."""
    from avd import distill
    (project / "own.pt").write_text("weights")
    monkeypatch.setattr(distill, "TEACHER_SHA256", sha256(project / "own.pt"))
    monkeypatch.chdir(project)
    assert kd_train.get_teacher(Args(project / "out", teacher="own.pt")) == (project / "own.pt").resolve()
