"""The paired series kd / control: its protocol, one run, and the proof that a run on disk is complete.

A run is one training: a variant, a held-out clip, a seed. It is written to its folder in the results directory (Google Drive in Colab), and
record.json comes last, with the hashes of all the other files. Only a run whose record and files agree counts as done; anything else is
trained again from the start, because the state of the adapters is not saved for a resume.
"""
from __future__ import annotations

import platform
import shutil
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

from avd import selection
from avd.common import FRAMES, GOLDEN, LABELS, ROOT, TRAIN_CLIPS, digest, load_json, save_json, sha256
from avd.crossval import make_fold
from avd.detector import Inference, check_budget, predict_frame
from avd.distill import KDConfig
from avd.images import read_image
from avd.trainset import check_fold, tiles_digest

TILES = ROOT / "data" / "yolo_v2"
PARTS = {"1": ["A", "B"], "2": ["C", "D"], "all": TRAIN_CLIPS}  # clips held out in each notebook; "all" is the sequential run on one machine
from avd.teachers import MODES as VARIANTS, HASHES  # control, kd
FILES = ["weights.pt", "predictions.json", "results.csv", "epochs.json"]
ULTRALYTICS = "8.4.226"
# Everything that shapes a training or a prediction. The two notebooks and the merge must hold the same versions of these files.
CODE = ["configs/wide.yaml"] + [f"src/avd/{m}.py" for m in ("common", "crossval", "detector", "distill", "images", "kdrun", "tiles", "training", "trainset", "teachers")]
# The code that scores the predictions afterwards. A later change does not spoil a training, but the summary of the merge names it.
RULE_CODE = [f"src/avd/{m}.py" for m in ("boxes", "distance", "metrics", "selection")]


@dataclass(frozen=True)
class Plan:
    """What is the same for all runs of a series. `smoke` marks a quick trial of the machinery whose numbers mean nothing."""
    epochs: int = 40
    batch: int = 12
    kd: KDConfig = KDConfig()
    smoke: bool = False
    imgsz: int = 640
    fraction: float = 1.0  # share of the tiles, below 1 only in a trial
    nbs: int = 64  # gradients are collected over about this many tiles before a step (the default of Ultralytics); a short trial needs more steps

    def overrides(self) -> dict:
        """Settings of Ultralytics that a trial changes."""
        return {"imgsz": self.imgsz, "fraction": self.fraction, "nbs": self.nbs}


SMOKE = Plan(epochs=2, batch=4, smoke=True, imgsz=320, fraction=0.06, nbs=4)


def run_id(variant: str, held_out: str, seed: int) -> str:
    return f"{variant}_no{held_out or 'ne'}_s{seed}"


def protocol(plan: Plan) -> dict:
    """The full description of the series; two results are comparable only if it is the same."""
    from avd.training import VARIANT, train_settings
    settings = {k: v for k, v in train_settings(plan.epochs, plan.batch, 0).items() if k != "seed"} | plan.overrides()
    return {"arch": "wide", "checkpoint": "last", "smoke": plan.smoke, "settings": settings, "base_variant": VARIANT, "kd": {**{k:v for k,v in plan.kd.as_dict().items() if k!="teacher_sha256"}, "teachers":HASHES, "variants":list(VARIANTS),"split":"half","joint":"mean"},
            "inference": asdict(Inference()), "ultralytics": ULTRALYTICS, "tiles_digest": tiles_digest(TILES), "golden_sha256": sha256(GOLDEN),
            "labels_sha256": {c: sha256(LABELS / f"{c}.json") for c in TRAIN_CLIPS}, "selection_rule": digest([selection.__doc__, selection.THRESHOLDS]),
            "code": {p: sha256(ROOT / p) for p in CODE}}


def rule_code() -> dict:
    return {p: sha256(ROOT / p) for p in RULE_CODE}


def environment(device: str) -> dict:
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else device
    return {"python": platform.python_version(), "system": platform.system(), "gpu": gpu, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            **{p: version(p) for p in ("torch", "torchvision", "ultralytics", "numpy")}, "opencv": __import__("cv2").__version__}


def check_versions():
    if version("ultralytics") != ULTRALYTICS:
        raise RuntimeError(f"ultralytics {version('ultralytics')} is installed, the protocol needs {ULTRALYTICS}")


def problems_of(folder: Path, protocol_id: str | None = None) -> list[str]:
    """Empty for a complete run. Otherwise what is wrong with it."""
    rec = folder / "record.json"
    if not rec.is_file():
        return [f"{folder.name}: no record.json, the run was not finished"]
    try:
        r = load_json(rec)
        name = run_id(r["variant"], r["held_out"], r["seed"])
        out = [] if name == folder.name else [f"{folder.name}: the record belongs to {name}"]
        if r["status"] != "done" or digest(r["protocol"]) != r["protocol_id"]:
            out.append(f"{folder.name}: the record is damaged")
        if protocol_id and r["protocol_id"] != protocol_id:
            out.append(f"{folder.name}: trained under another protocol")
        if set(r["files"]) != set(FILES):
            out.append(f"{folder.name}: the record lists other files: {sorted(r['files'])}")
    except (KeyError, ValueError, TypeError) as e:
        return [f"{folder.name}: record.json cannot be read ({type(e).__name__}: {e})"]
    for f, h in r["files"].items():
        if not (folder / f).is_file():
            out.append(f"{folder.name}: {f} is missing")
        elif sha256(folder / f) != h:
            out.append(f"{folder.name}: {f} is damaged, its hash differs")
    return out


def fold_for(held_out: str, jobs: Path) -> tuple[Path, dict]:
    """One fold serves both variants, so they read the very same files."""
    fold = jobs / f"fold_{held_out or 'none'}"
    make_fold(TILES, fold, held_out)
    return fold, check_fold(fold, TILES, held_out)


def predict_golden(model, clip: str, device: str) -> dict:
    """Predictions of one clip, without the reference: it is joined when the results are merged."""
    out = {}
    for name in sorted(load_json(GOLDEN)[clip]):
        boxes, s = predict_frame(model, read_image(FRAMES / clip / name), device)
        out[name] = {"pred": boxes, "scale": s}
    return out


def train_one(variant: str, held_out: str, seed: int, plan: Plan, out: Path, jobs: Path, teacher: Path, device: str, workers: int) -> Path:
    """One complete run. `held_out` is empty for the final training on all four clips; then the predictions are of clips it has seen."""
    import torch
    from ultralytics import YOLO

    from avd.training import train, weights_digest
    if variant not in VARIANTS or held_out or variant!=__import__("os").environ["KD_MODE"]:
        raise ValueError(f"unknown variant {variant}")
    check_versions()
    name, t0, proto = run_id(variant, held_out, seed), time.time(), protocol(plan)
    fold, fold_info = fold_for(held_out, jobs)
    work, target = jobs / name, out / "runs" / name
    shutil.rmtree(work, ignore_errors=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    last, trainer = train(fold / "data.yaml", work, plan.kd, teacher, epochs=plan.epochs, batch=plan.batch, seed=seed, device=device,
                          workers=workers, **plan.overrides())
    train_seconds = time.time() - t0
    if trainer.batch_size != plan.batch or len(trainer.epoch_log) != plan.epochs:
        raise RuntimeError(f"{name}: trained with batch {trainer.batch_size} for {len(trainer.epoch_log)} epochs, the protocol asks for {plan.batch} and {plan.epochs}")
    teacher_check = None
    if trainer.distiller:
        teacher_check = trainer.distiller.verify()
        if not teacher_check["unchanged"]:
            raise RuntimeError(f"{name}: the teacher changed during the training")
    gb = lambda n: round(n / 2**30, 2)
    peak = {"allocated_gb": gb(torch.cuda.max_memory_allocated()), "reserved_gb": gb(torch.cuda.max_memory_reserved())} if torch.cuda.is_available() else None
    trainer.distiller = trainer.model = None
    model = YOLO(str(last))
    params = check_budget(model.model)
    clips = [held_out] if held_out else TRAIN_CLIPS
    predictions = {c: predict_golden(model, c, device) for c in clips}

    shutil.rmtree(target, ignore_errors=True)  # what an interrupted run left there; a complete one is never trained again
    target.mkdir(parents=True)
    shutil.copy(last, target / "weights.pt")
    shutil.copy(work / "run" / "results.csv", target / "results.csv")
    save_json(predictions, target / "predictions.json")
    save_json(trainer.epoch_log, target / "epochs.json")
    record = {"run_id": name, "status": "done", "variant": variant, "held_out": held_out, "seed": seed, "protocol_id": digest(proto), "protocol": proto,
              "rule_code": rule_code(), "recoveries": trainer.recoveries, "environment": environment(device), "fold": fold_info,
              "initial_weights": trainer.initial_weights, "batch_fingerprints": trainer.audit.epochs,
              "teacher": teacher_check, "parameters": params, "predicted_clips": clips, "seen_in_training": not held_out, "train_seconds": round(train_seconds, 1),
              "total_seconds": round(time.time() - t0, 1), "peak_memory": peak, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "files": {f: sha256(target / f) for f in FILES}}
    tmp = target / "record.part"
    save_json(record, tmp)
    tmp.rename(target / "record.json")
    wrong = problems_of(target, digest(proto))
    if wrong:
        raise RuntimeError("; ".join(wrong))
    return target


def _clean_teacher(path: Path, kd: KDConfig, device: str):
    import torch

    from avd.distill import load_teacher
    return load_teacher(path, torch.device(f"cuda:{device}" if device.isdigit() else device), kd.teacher_sha256)
