"""Feature distillation: during training the student also learns to reproduce the feature maps of a large frozen teacher.

Teacher: YOLO26x with its public weights (Objects365, then COCO), no aerial data. Student: `wide`.

For every training step both models see the same augmented tile; the teacher gets it enlarged twice. Its maps of strides 8, 16 and 32 then fall
on the student's maps of strides 4, 8 and 16 cell by cell. A 1x1 adapter per level turns the student's channels into the teacher's. Both maps
are standardised per channel over the batch, and the term is half of their mean squared difference: 0 for equal maps, 1 for unrelated ones.

Nothing in Ultralytics is patched. DistillCriterion replaces the `criterion` attribute of one model object, and the teacher and the adapters
stay in the trainer, so a checkpoint holds the student alone and opens without this module.
"""
from __future__ import annotations

import contextlib
import random
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from avd.common import sha256

# https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.pt, the digest that GitHub publishes for this file
TEACHER_SHA256 = "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92"


@dataclass(frozen=True)
class KDConfig:
    weight: float = 5.0  # chosen on training tiles by the rule of avd/kdcheck.py (results/kd_check/weight.json) before any held-out clip was scored
    scale: float = 2.0  # enlargement of the tile for the teacher; the strides must meet, see Distiller
    chunk: int = 4  # images per pass of the teacher: only memory and speed depend on it
    half: bool = True  # teacher in 16-bit floats on CUDA; the student and the loss stay in 32 bits
    teacher_sha256: str = TEACHER_SHA256

    def as_dict(self) -> dict:
        return asdict(self)


@contextlib.contextmanager
def preserve_rng():
    """The random numbers of the training stay the same whatever happens inside: loading a teacher must not change the student's examples."""
    state = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    try:
        yield
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])
        if state[3] is not None:
            torch.cuda.set_rng_state_all(state[3])
        if mps is not None:
            torch.mps.set_rng_state(mps)


def load_teacher(path: str | Path, device, expected_sha256: str = TEACHER_SHA256) -> nn.Module:
    """The hash is compared before the file is opened: a .pt file runs code when it is loaded."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"teacher weights {path} are missing")
    got = sha256(path)
    if got != expected_sha256:
        raise ValueError(f"{path} is not the expected teacher: sha256 {got}, expected {expected_sha256}")
    from ultralytics import YOLO
    m = YOLO(str(path)).model.to(device).float().eval().requires_grad_(False)
    return m.to(memory_format=torch.channels_last) if torch.device(device).type == "cuda" else m


def head_channels(model) -> list[int]:
    """Channels of the feature maps that enter the detection head."""
    return [branch[0].conv.in_channels for branch in model.model[-1].cv2]


def neck_features(model, x) -> list[torch.Tensor]:
    """The feature maps that enter the detection head; the head itself is not run."""
    kept, head = [], model.model[-1]
    for m in model.model[:-1]:
        if m.f != -1:
            x = kept[m.f] if isinstance(m.f, int) else [x if j == -1 else kept[j] for j in m.f]
        x = m(x)
        kept.append(x if m.i in model.save or m.i in head.f else None)
    return [kept[j] for j in head.f]


EPS = 1e-6


def standardize(x):
    """Zero mean and unit variance for every channel over the batch and the map."""
    var, mean = torch.var_mean(x, dim=(0, 2, 3), keepdim=True, correction=0)
    return (x - mean) / (var + EPS).sqrt()


def level_error(s, t) -> torch.Tensor:
    """Half of the squared difference of the standardised maps, averaged over channels: one value per cell, shape (batch, height, width)."""
    return (standardize(s) - standardize(t)).square().mean(1) / 2


def level_term(s, t) -> torch.Tensor:
    """The mean of level_error, computed from variances and the covariance. The maps of the teacher are large (384 channels at stride 4);
    this way the backward pass keeps one copy of each instead of five."""
    dims = (0, 2, 3)
    vs = torch.var(s, dim=dims, correction=0)
    vt, mt = torch.var_mean(t, dim=dims, keepdim=True, correction=0)
    covariance, vt = (s * (t - mt)).mean(dims), vt.flatten()  # with a centred teacher the mean of the student drops out
    return ((vs / (vs + EPS) + vt / (vt + EPS)) / 2 - covariance / ((vs + EPS) * (vt + EPS)).sqrt()).mean()


class Distiller:
    """The frozen teacher, the adapters and the distillation term for one student."""

    def __init__(self, student, teacher: nn.Module, cfg: KDConfig, seed: int = 0):
        self.cfg, self.teacher, self.device = cfg, teacher, next(student.parameters()).device
        s_strides, t_strides = student.stride.tolist(), [v / cfg.scale for v in teacher.stride.tolist()]
        if s_strides != t_strides:
            raise ValueError(f"levels do not meet: the student has strides {s_strides}, the teacher {t_strides} in pixels of the student's tile")
        if any(p.requires_grad for p in teacher.parameters()) or teacher.training:
            raise ValueError("the teacher must be frozen and in eval mode")
        rng = torch.Generator().manual_seed(seed)  # an own generator: the numbers of the training are not touched
        self.adapters = nn.ModuleList(nn.Conv2d(a, b, 1, bias=False) for a, b in zip(head_channels(student), head_channels(teacher), strict=True))
        for conv in self.adapters:
            nn.init.kaiming_uniform_(conv.weight, a=5 ** 0.5, generator=rng)
        self.adapters.to(self.device)
        self.last = None  # per-level values of the latest step

    @torch.no_grad()
    def teacher_features(self, img) -> list[torch.Tensor]:
        enlarge = lambda x: F.interpolate(x, scale_factor=self.cfg.scale, mode="bilinear", align_corners=False)
        half = self.cfg.half and img.device.type == "cuda"
        with torch.autocast(img.device.type, dtype=torch.float16, enabled=True) if half else contextlib.nullcontext():
            parts = [neck_features(self.teacher, enlarge(b)) for b in img.split(self.cfg.chunk)]
        return [torch.cat(level).float() for level in zip(*parts)]

    def compare(self, how, student_feats, img) -> list[torch.Tensor]:
        """`how`(adapted student, teacher) for each of the three levels."""
        out = []
        with torch.autocast(img.device.type, enabled=False):
            for conv, s, t in zip(self.adapters, student_feats, self.teacher_features(img), strict=True):
                if s.shape[2:] != t.shape[2:]:
                    raise ValueError(f"maps do not meet: student {tuple(s.shape)}, teacher {tuple(t.shape)}")
                out.append(how(conv(s.float()), t))
        return out

    def errors(self, student_feats, img) -> list[torch.Tensor]:
        """Maps of level_error, for the checks before the training: they show where the term comes from."""
        return self.compare(level_error, student_feats, img)

    def term(self, student_feats, img) -> torch.Tensor:
        """Sum over the levels, from 0 to about 3; not weighted."""
        levels = torch.stack(self.compare(level_term, student_feats, img))
        self.last = levels.detach()
        return levels.sum()


class DistillCriterion:
    """The student's own detection loss with the distillation term appended. The reported loss items stay those of the detection loss."""

    def __init__(self, base, distiller: Distiller):
        self.base, self.distiller = base, distiller

    def __deepcopy__(self, memo):
        """A copy of the student carries the plain detection loss. Ultralytics copies the live model when it recovers from a broken loss, and
        that copy is validated and saved: it must not drag the teacher along."""
        return deepcopy(self.base, memo)

    def __call__(self, preds, batch):
        loss, items = self.base(preds, batch)
        k = self.distiller.term(preds["feats"], batch["img"]) * self.distiller.cfg.weight * batch["img"].shape[0]  # the detection loss is multiplied by the batch too
        return torch.cat([loss, k.view(1).to(loss.dtype)]), items
