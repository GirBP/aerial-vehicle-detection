'''Extension to the isolated copy of the original A–D training package.'''
import os
from pathlib import Path
import torch
from avd.distill import Distiller, load_teacher, TEACHER_SHA256

HASHES = {"m": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7", "x": TEACHER_SHA256}
MODES = ("m", "m_then_x", "x_then_m", "joint")

def active(mode, epoch, n):
    if mode == "joint":
        return "mx"
    if mode == "m":
        return "m"
    return mode.split("_then_")[int(epoch >= n // 2)]

class Teachers:
    def __init__(self, trainer, student):
        from avd.training import weights_digest
        self.trainer, self.cfg = trainer, trainer.kd
        self.mode = os.environ["KD_MODE"]
        assert self.mode in MODES
        self.parts = {}
        self.before = {}
        self.seen = {}
        for name in ("m" if self.mode == "m" else "mx"):
            path = Path(trainer.teacher_path) / f"yolo26{name}.pt"
            model = load_teacher(path, trainer.device, HASHES[name])
            self.before[name] = weights_digest(model)
            self.parts[name] = Distiller(student, model, self.cfg, trainer.args.seed)
        self.adapters = torch.nn.ModuleDict({k:v.adapters for k,v in self.parts.items()})
        self.last = None

    def term(self, feats, img):
        epoch = self.trainer.epoch
        keys = active(self.mode, epoch, self.trainer.epochs)
        self.seen[epoch] = keys
        losses = [self.parts[k].term(feats, img) for k in keys]
        self.last = torch.stack([self.parts[k].last for k in keys]).mean(0)
        return sum(losses) / len(keys)

    def verify(self):
        from avd.training import weights_digest
        n = self.trainer.epochs
        assert self.seen == {i:active(self.mode,i,n) for i in range(n)}
        for k,p in self.parts.items():
            assert weights_digest(p.teacher)==self.before[k] and not p.teacher.training
        return {"sha256":{k:HASHES[k] for k in self.parts}, "unchanged":True,
                "schedule":[self.seen[i] for i in range(n)], "reduction":"mean over active teachers"}
