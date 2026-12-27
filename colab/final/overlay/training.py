"""One trainer for both variants of the paired comparison: with distillation and without it.

PairTrainer without a KDConfig is the stock Ultralytics trainer that also writes down what it did. With one it adds the distillation term and
nothing else: the initial weights, the tiles, their augmentation, the detection loss, the optimizer of the student and the clipping are the
same. BatchAudit proves it run by run: the fingerprints of the batches of the two variants must be equal (merge_kd.py compares them).
"""
from __future__ import annotations

import hashlib
import time
from copy import deepcopy
from functools import partial
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from avd.common import CONFIGS
from avd.crossval import VARIANTS
from avd.detector import TRAIN_ARGS, check_budget
from avd.distill import DistillCriterion, Distiller, KDConfig, load_teacher, preserve_rng

MAX_NORM = 10.0  # Ultralytics clips the gradient of the student to this norm; the adapters are clipped separately to the same value
VARIANT = "all"  # avd/crossval.py: doubtful objects stay as they are, half of the tiles turned by 90 degrees, stronger scale and colour changes


def weights_digest(module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class BatchAudit:
    """Fingerprint of everything the student sees, epoch by epoch: file names, boxes after augmentation, every eighth pixel."""

    def __init__(self):
        self.epochs, self.now = [], hashlib.sha256()

    def add(self, batch):
        self.now.update("\n".join(Path(f).name for f in batch["im_file"]).encode())
        for k in ("batch_idx", "cls", "bboxes"):
            self.now.update(batch[k].cpu().contiguous().numpy().tobytes())
        self.now.update(batch["img"][:, :, ::8, ::8].cpu().contiguous().numpy().tobytes())

    def close_epoch(self):
        self.epochs.append(self.now.hexdigest())
        self.now = hashlib.sha256()


class PairTrainer(DetectionTrainer):
    def __init__(self, *a, kd: KDConfig | None = None, teacher: str | Path | None = None, **k):
        self.kd, self.teacher_path, self.distiller = kd, teacher, None
        self.audit, self.epoch_log, self.step, self.builds, self.saved_adapters, self.recoveries = BatchAudit(), [], self._empty_step(), 0, None, 0
        super().__init__(*a, **k)
        self.add_callback("on_train_epoch_end", PairTrainer.close_epoch)

    @staticmethod
    def _empty_step() -> dict:
        return {"steps": 0, "clipped": 0, "norm_sum": 0.0, "norm_max": 0.0, "adapter_norm_sum": 0.0, "kd_sum": None, "batches": 0, "t": time.time()}

    # ---- set-up

    def _build_train_pipeline(self):
        self.builds += 1
        if self.builds > 1:  # Ultralytics halves the batch when memory runs out: such a run is not comparable with the others
            raise RuntimeError("out of memory: the batch would become smaller, the run is stopped instead")
        super()._build_train_pipeline()

    def build_optimizer(self, model, *a, **k):
        opt = super().build_optimizer(model, *a, **k)
        if self.kd:
            with preserve_rng():
                from avd.teachers import Teachers
                self.distiller = Teachers(self, model)
            # The adapters learn at the rate of the normalisation layers: no weight decay, no special warm-up as for biases
            like = min((g for g in opt.param_groups if g.get("param_group") == "bn"), key=lambda g: g["lr"])
            opt.add_param_group({**{n: v for n, v in like.items() if n != "params"}, "params": list(self.distiller.adapters.parameters()),
                                 "weight_decay": 0.0, "param_group": "kd"})
        return opt

    def _setup_train(self):
        super()._setup_train()  # the averaged copy of the student (EMA), which becomes the checkpoint, is made here, before the loss is replaced
        self.initial_weights = weights_digest(self.model)
        if self.distiller:
            self.model.criterion = DistillCriterion(self.model.init_criterion(), self.distiller)

    # ---- training steps

    def preprocess_batch(self, batch):
        self.audit.add(batch)
        self.step["batches"] += 1
        return super().preprocess_batch(batch)

    def optimizer_step(self):
        scale = self.scaler.get_scale() if self.scaler.is_enabled() else 1.0
        norm = float(torch.nn.utils.get_total_norm([p.grad for p in self.model.parameters() if p.grad is not None])) / scale
        self.step["steps"] += 1
        self.step["clipped"] += norm > MAX_NORM
        self.step["norm_sum"] += norm
        self.step["norm_max"] = max(self.step["norm_max"], norm)
        if self.distiller:  # Ultralytics clips the student only
            self.step["adapter_norm_sum"] += float(torch.nn.utils.clip_grad_norm_(self.distiller.adapters.parameters(), MAX_NORM * scale)) / scale
        super().optimizer_step()

    def close_epoch(self):
        """Callback: one line of the log per epoch."""
        self.audit.close_epoch()
        s, n = self.step, max(self.step["steps"], 1)
        row = {"epoch": self.epoch + 1, "loss": {k: round(float(v), 5) for k, v in (self.tloss or {}).items()}, "optimizer_steps": s["steps"],
               "clipped_steps": s["clipped"], "grad_norm_mean": round(s["norm_sum"] / n, 4), "grad_norm_max": round(s["norm_max"], 4),
               "seconds": round(time.time() - s["t"], 2), "batches": s["batches"]}
        if self.distiller:
            row |= {"kd_levels_last": [round(float(v), 5) for v in self.distiller.last], "adapter_norm_mean": round(s["adapter_norm_sum"] / n, 4)}
        row["teachers"] = self.distiller.seen[self.epoch]
        if not all(__import__("math").isfinite(x) for x in [*row["loss"].values(), *row["kd_levels_last"], row["grad_norm_mean"], row["adapter_norm_mean"]]):
            raise FloatingPointError("nonfinite training")
        self.epoch_log.append(row)
        print("PROGRESS", self.distiller.mode, "epoch", row["epoch"], "teacher", row["teachers"], "sec", row["seconds"], flush=True)
        self.step = self._empty_step()

    # ---- checkpoints

    def save_model(self):
        if self.distiller:
            self.saved_adapters = deepcopy(self.distiller.adapters.state_dict())
        return super().save_model()

    def _handle_nan_recovery(self, epoch):
        """Ultralytics takes the student and the optimizer back to last.pt and trains the epoch again; the adapters go back to the same moment."""
        recovered = super()._handle_nan_recovery(epoch)
        if recovered:
            self.recoveries += 1
            self.epoch_log.pop()  # the broken epoch leaves the log and the fingerprints: each epoch stands there once
            self.audit.epochs.pop()
            if self.distiller:
                self.distiller.adapters.load_state_dict(self.saved_adapters)
        return recovered


def train_settings(epochs: int, batch: int, seed: int) -> dict:
    """Arguments of Ultralytics that both variants share."""
    return {**TRAIN_ARGS, **VARIANTS[VARIANT]["args"], "epochs": epochs, "batch": batch, "seed": seed, "cache": "ram", "val": False,
            "close_mosaic": min(TRAIN_ARGS["close_mosaic"], epochs - 1)}


def train(data_yaml: str | Path, project: str | Path, kd: KDConfig | None, teacher: str | Path | None = None, *, arch: str = "wide", epochs: int = 40,
          batch: int = 12, seed: int = 0, device: str = "0", workers: int = 4, **overrides) -> tuple[Path, PairTrainer]:
    """Trains from scratch and returns the last checkpoint (never the best one) and the trainer with its log. `overrides` are for tests."""
    model = YOLO(str(CONFIGS / f"{arch}.yaml"))
    check_budget(model.model)
    model.train(trainer=partial(PairTrainer, kd=kd, teacher=teacher), data=str(data_yaml), project=str(project), name="run", exist_ok=True, device=device,
                workers=workers, verbose=False, **{**train_settings(epochs, batch, seed), **overrides})
    return Path(project) / "run" / "weights" / "last.pt", model.trainer
