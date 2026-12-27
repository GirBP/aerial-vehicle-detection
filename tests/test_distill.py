"""Distillation: the two variants differ by one loss term and by nothing else, and the checkpoint holds the student alone."""
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss

from avd import distill, training
from avd.common import CONFIGS, sha256
from avd.distill import Distiller, KDConfig, level_error, level_term, load_teacher, neck_features
from avd.training import PairTrainer, train, train_settings, weights_digest

PARAMS = 474_131
ORIGINALS = Detect.forward, DetectionModel.loss, DetectionModel.forward, v8DetectionLoss.get_assigned_targets_and_loss, v8DetectionLoss.__call__
SMALL = dict(epochs=2, batch=4, device="cpu", workers=0, imgsz=160, nbs=4)  # nbs = batch: a step after every batch


@pytest.fixture(scope="module")
def teacher_file(tmp_path_factory):
    """A small network with the levels of YOLO26x and random weights: the tests need neither a download nor a large model."""
    torch.manual_seed(1)
    path = tmp_path_factory.mktemp("teacher") / "teacher.pt"
    YOLO("yolo26n.yaml").save(path)
    return path


@pytest.fixture(scope="module")
def kd(teacher_file):
    return KDConfig(teacher_sha256=sha256(teacher_file))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    rng, d = np.random.default_rng(0), tmp_path_factory.mktemp("ds")
    for kind in ("images", "labels"):
        (d / kind / "train").mkdir(parents=True)
    for i in range(8):
        img, rows = rng.integers(60, 120, (160, 160, 3), dtype=np.uint8), []
        for _ in range(4):
            x, y = rng.integers(20, 140, 2)
            w, h = rng.integers(10, 30, 2)
            cv2.rectangle(img, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), (230, 230, 230), -1)
            rows.append(f"0 {x / 160:.5f} {y / 160:.5f} {w / 160:.5f} {h / 160:.5f}")
        cv2.imwrite(str(d / f"images/train/{i}.jpg"), img)
        (d / f"labels/train/{i}.txt").write_text("\n".join(rows))
    (d / "data.yaml").write_text(f"path: {d}\ntrain: images/train\nval: images/train\nnames:\n  0: vehicle\n")
    return d / "data.yaml"


@pytest.fixture(scope="module")
def runs(data, kd, teacher_file, tmp_path_factory):
    """The control and the distilled run with one seed, and what the distilled one looked like before the first step."""
    out, seen = tmp_path_factory.mktemp("runs"), {}

    def before(trainer):
        d = trainer.distiller
        seen.update(teacher=weights_digest(d.teacher), adapters=weights_digest(d.adapters), items=[], ema=[n for n, _ in trainer.ema.ema.named_modules()])

    control, c = train(data, out / "control", None, **SMALL)
    make = training.PairTrainer.__init__

    def spy(self, *a, **k):
        make(self, *a, **k)
        self.add_callback("on_train_start", before)
        self.add_callback("on_train_batch_end", lambda t: seen["items"].append((sorted(t.loss_items), t.loss.isfinite().item())))
    training.PairTrainer.__init__ = spy
    try:
        distilled, t = train(data, out / "kd", kd, teacher_file, **SMALL)
    finally:
        training.PairTrainer.__init__ = make
    return dict(control=control, c=c, kd=distilled, t=t, seen=seen, out=out)


def weights(path) -> str:
    return weights_digest(YOLO(str(path)).model)


def test_error_is_zero_for_equal_maps_and_one_for_unrelated_ones():
    torch.manual_seed(0)
    a, b = torch.randn(2, 4, 8, 32, 32)
    assert level_error(a, a).max() == 0
    assert level_error(a, a * 3.5 + 7).max() < 1e-4  # brightness and contrast of a channel do not matter
    assert level_error(a, b).mean().item() == pytest.approx(1, abs=0.05) and level_error(a, b).shape == (4, 32, 32)


def test_term_from_moments_equals_the_mean_of_the_error_map():
    """The training uses the frugal form, the checks before it the map: value and gradient must be the same."""
    torch.manual_seed(0)
    scale, shift = torch.rand(1, 6, 1, 1) * 5, torch.randn(1, 6, 1, 1) * 3  # channels far from zero mean and unit variance, as real ones are
    t = torch.randn(3, 6, 20, 24) * scale + shift
    t[:, 5] = 0.7  # a channel that never changes must not divide by zero
    s = (0.4 * t + torch.randn_like(t)).requires_grad_()
    keep = t.clone()
    a, b = level_error(s, t).mean(), level_term(s, t)
    ga, gb = torch.autograd.grad(a, s)[0], torch.autograd.grad(b, s)[0]
    assert b.item() == pytest.approx(a.item(), rel=1e-5) and torch.allclose(ga, gb, atol=1e-8, rtol=1e-3)
    assert torch.equal(t, keep)  # the maps of the teacher are left as they were


def test_training_uses_the_same_number_as_the_checks(teacher_file, kd):
    student, d = pair(teacher_file, kd)
    img = torch.rand(5, 3, 64, 64)
    feats = student(img)["feats"]
    assert d.term(feats, img).item() == pytest.approx(sum(e.mean().item() for e in d.errors(feats, img)), rel=1e-5)


def test_features_are_the_input_of_the_head():
    m, x = YOLO(str(CONFIGS / "wide.yaml")).model.eval(), torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        ours, theirs = neck_features(m, x), m(x)[1]["feats"]
    assert [tuple(f.shape) for f in ours] == [(2, 64, 16, 16), (2, 80, 8, 8), (2, 80, 4, 4)]
    assert all(torch.equal(a, b) for a, b in zip(ours, theirs))


def pair(teacher_file, kd):
    student = YOLO(str(CONFIGS / "wide.yaml")).model.train()
    return student, Distiller(student, load_teacher(teacher_file, "cpu", kd.teacher_sha256), kd)


def test_levels_meet_cell_by_cell(teacher_file, kd):
    """A square painted at one place changes the same cells of the student's and of the teacher's maps."""
    student, d = pair(teacher_file, kd)
    student.eval()
    img = torch.full((1, 3, 256, 256), 0.5)
    marked = img.clone()
    marked[:, :, 60:76, 180:196] = 1.0  # centre: row 68, column 188
    with torch.no_grad():
        s = [(a - b).abs().sum(1)[0] for a, b in zip(neck_features(student, marked), neck_features(student, img))]
        t = [(a - b).abs().sum(1)[0] for a, b in zip(d.teacher_features(marked), d.teacher_features(img))]
    for level, (a, b) in enumerate(zip(s, t)):
        stride = (4, 8, 16)[level]
        assert a.shape == b.shape == (256 // stride, 256 // stride)
        for m in (a, b):
            rows, cols = torch.meshgrid(torch.arange(m.shape[0]), torch.arange(m.shape[1]), indexing="ij")
            w = m ** 2 / (m ** 2).sum()
            centre = [float(((v + 0.5) * stride * w).sum()) for v in (rows, cols)]
            assert centre == pytest.approx([68, 188], abs=1.5 * stride)


def test_wrong_geometry_or_a_trainable_teacher_is_refused(teacher_file, kd):
    student = YOLO(str(CONFIGS / "wide.yaml")).model
    teacher = load_teacher(teacher_file, "cpu", kd.teacher_sha256)
    with pytest.raises(ValueError, match="levels do not meet"):
        Distiller(student, teacher, KDConfig(scale=1.0))
    with pytest.raises(ValueError, match="frozen"):
        Distiller(student, teacher.train(), kd)


def test_both_models_get_the_same_augmented_tile(teacher_file, kd):
    student, d = pair(teacher_file, kd)
    got, first = [], d.teacher.model[0]
    first.register_forward_pre_hook(lambda m, x: got.append(x[0]))
    img = torch.rand(6, 3, 64, 64)
    d.teacher_features(img)
    assert [len(x) for x in got] == [4, 2]  # parts of at most `chunk` images
    assert torch.equal(torch.cat(got), F.interpolate(img, scale_factor=2, mode="bilinear", align_corners=False))


def test_teacher_file_is_checked_before_it_is_opened(tmp_path, monkeypatch):
    (tmp_path / "yolo26x.pt").write_bytes(b"something else")
    monkeypatch.setattr("ultralytics.YOLO", lambda *a: pytest.fail("opened"))
    with pytest.raises(ValueError, match="not the expected teacher"):
        load_teacher(tmp_path / "yolo26x.pt", "cpu")
    with pytest.raises(FileNotFoundError):
        load_teacher(tmp_path / "none.pt", "cpu")


def test_control_is_the_stock_trainer(data, runs, tmp_path):
    m = YOLO(str(CONFIGS / "wide.yaml"))
    args = {**train_settings(SMALL["epochs"], SMALL["batch"], 0), "imgsz": 160, "nbs": 4}
    m.train(trainer=DetectionTrainer, data=str(data), project=str(tmp_path), name="run", exist_ok=True, device="cpu", workers=0, verbose=False, **args)
    assert weights(tmp_path / "run/weights/last.pt") == weights(runs["control"])


def test_control_never_touches_a_teacher(data, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "load_teacher", lambda *a: pytest.fail("the control needs no teacher"))
    monkeypatch.setattr(training, "Distiller", lambda *a: pytest.fail("the control needs no adapters"))
    _, t = train(data, tmp_path, None, "no such file.pt", **{**SMALL, "epochs": 1})
    assert t.distiller is None and not isinstance(t.model.criterion, distill.DistillCriterion)


def test_both_variants_start_equal_and_see_equal_batches(runs):
    c, t = runs["c"], runs["t"]
    assert c.initial_weights == t.initial_weights
    assert c.audit.epochs == t.audit.epochs and len(set(c.audit.epochs)) == SMALL["epochs"]
    assert [r["optimizer_steps"] for r in c.epoch_log] == [r["optimizer_steps"] for r in t.epoch_log] == [2, 2]
    groups = lambda tr: [(g["param_group"], len(g["params"]), g["weight_decay"]) for g in tr.optimizer.param_groups]
    assert groups(t)[:-1] == groups(c) and groups(t)[-1] == ("kd", 3, 0.0)


def test_batches_stay_equal_with_several_data_workers(data, kd, teacher_file, runs, tmp_path, monkeypatch):
    """Colab prepares the batches in several processes; on this computer Ultralytics switches them off, so they are switched on by hand."""
    init, used = PairTrainer.__init__, []

    def with_workers(self, *a, **k):
        init(self, *a, **k)
        self.args.workers = 2
        self.add_callback("on_train_start", lambda t: used.append(t.train_loader.num_workers))
    monkeypatch.setattr(PairTrainer, "__init__", with_workers)
    c = train(data, tmp_path / "c", None, **SMALL)[1]
    t = train(data, tmp_path / "t", kd, teacher_file, **SMALL)[1]
    assert used == [2, 2] and c.audit.epochs == t.audit.epochs and len(set(c.audit.epochs)) == SMALL["epochs"]
    assert c.audit.epochs != runs["c"].audit.epochs  # other processes draw other augmentations, so the workers really did the work


def test_only_the_student_and_the_adapters_learn(runs):
    d, seen = runs["t"].distiller, runs["seen"]
    assert weights_digest(d.teacher) == seen["teacher"] and not d.teacher.training
    assert weights_digest(d.adapters) != seen["adapters"]
    assert weights(runs["kd"]) != weights(runs["control"])  # the term does reach the student
    assert all(finite and items == ["box_loss", "cls_loss", "dfl_loss"] for items, finite in seen["items"]) and len(seen["items"]) == 4
    assert all(len(r["kd_levels_last"]) == 3 and r["adapter_norm_mean"] > 0 for r in runs["t"].epoch_log)
    assert not [n for n in seen["ema"] if "teacher" in n or "adapter" in n]


def test_a_zero_weight_gives_the_control(data, kd, teacher_file, runs, tmp_path):
    """The teacher runs, the adapters exist, but the term is multiplied by zero: every weight of the student equals the control bit by bit."""
    zero = KDConfig(weight=0.0, teacher_sha256=kd.teacher_sha256)
    path, _ = train(data, tmp_path, zero, teacher_file, **SMALL)
    assert weights(path) == weights(runs["control"])


@pytest.mark.parametrize("which", ["kd", "control"])
def test_checkpoint_opens_without_teacher_and_without_this_package(runs, which):
    code = ("import sys; from ultralytics import YOLO; m = YOLO(sys.argv[1]).model; "
            "print(sum(p.numel() for p in m.parameters()), type(m).__name__, m.names, any(k.split('.')[0] == 'avd' for k in sys.modules))")
    r = subprocess.run([sys.executable, "-c", code, str(runs[which])], capture_output=True, text=True, cwd=runs["out"])
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[-1] == f"{PARAMS} DetectionModel {{0: 'vehicle'}} False"
    assert runs[which].stat().st_size < 3e6


def test_nothing_in_ultralytics_is_patched(runs):
    assert ORIGINALS == (Detect.forward, DetectionModel.loss, DetectionModel.forward, v8DetectionLoss.get_assigned_targets_and_loss, v8DetectionLoss.__call__)


def test_recovery_takes_the_adapters_back_with_the_student(data, kd, teacher_file, tmp_path, monkeypatch):
    seen = {}

    def spoil(trainer):  # as if the second epoch had ended with a broken loss
        if trainer.epoch == 1 and not seen:
            state = {k: v.clone() for k, v in trainer.saved_adapters.items()}
            with torch.no_grad():
                for p in trainer.distiller.adapters.parameters():
                    p.fill_(float("nan"))
            trainer.loss = torch.tensor(float("nan"))
            seen["saved"] = state

    def check(trainer):
        if trainer.epoch == 1 and "at_start" not in seen and seen:
            seen["at_start"] = {k: v.clone() for k, v in trainer.distiller.adapters.state_dict().items()}
            seen["moments"] = [bool(trainer.optimizer.state[p]["exp_avg"].isfinite().all()) for p in trainer.distiller.adapters.parameters()]
    make = training.PairTrainer.__init__

    def with_spies(self, *a, **k):
        make(self, *a, **k)
        self.add_callback("on_train_epoch_end", spoil)
        self.add_callback("on_train_epoch_start", check)
    monkeypatch.setattr(training.PairTrainer, "__init__", with_spies)
    path, t = train(data, tmp_path, kd, teacher_file, **SMALL)
    assert all(torch.equal(seen["saved"][k], v) for k, v in seen["at_start"].items()) and seen["moments"] == [True] * 3
    assert all(p.isfinite().all() for p in t.distiller.adapters.parameters())
    assert isinstance(t.model.criterion, distill.DistillCriterion)  # the student goes on learning from the teacher
    assert not isinstance(getattr(t.ema.ema, "criterion", None), distill.DistillCriterion)  # its averaged copy, made anew, does not hold one
    assert path.stat().st_size < 3e6
    # the broken epoch was trained again: the log holds each epoch once, and the record can tell what happened
    assert t.recoveries == 1 and [r["epoch"] for r in t.epoch_log] == [1, 2] and len(t.audit.epochs) == 2


def test_a_smaller_batch_after_running_out_of_memory_is_refused(data, tmp_path, monkeypatch):
    def full(self, batch):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(PairTrainer, "preprocess_batch", full)
    with pytest.raises(RuntimeError, match="the run is stopped"):
        train(data, tmp_path, None, **SMALL)
