"""Checks of the distillation term on real training tiles, before any paid run. Held-out clips and control clips are not used.

  gradient_scales   detection loss and distillation term on real augmented batches: values, gradient norms on the student, their angle
  area_shares       which part of the term comes from vehicles, doubtful objects and background
  teacher_signals   does the teacher still tell vehicles from background after the flips, turns and mosaics of the training?
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel

from avd.common import CONFIGS, TILE, TRAIN_CLIPS
from avd.crossval import rot90_labels, rotated
from avd.distance import frame_size
from avd.tiles import tile_labels
from avd.training import PairTrainer, train_settings
from avd.trainset import tile_files, training_labels

VEHICLE, DOUBTFUL = 0, 1
MAX_ZONE = 0.01  # share of the frame: a larger doubtful zone is a group or a mistake, not one object
# The weight of the term, chosen on training tiles before any held-out clip is scored: the smallest of WEIGHTS with which, near the end of a
# training, the gradient of the term is at least LATE_FLOOR of the gradient of the detection loss on every fold, and never above CEILING.
# Weaker, the student would hardly notice the teacher; stronger, the teacher would be in command.
WEIGHTS, LATE_FLOOR, CEILING = (1.0, 2.0, 5.0, 10.0), 0.25, 1.0
COCO_VEHICLES = [2, 5, 7]


def tiles_with_doubt(tiles: Path, out: Path) -> Path:
    """The training tiles with the doubtful objects added as class 1. The pictures and the random numbers of the augmentation stay the same."""
    shutil.rmtree(out, ignore_errors=True)
    for kind in ("images", "labels"):
        (out / kind / "train").mkdir(parents=True)
    zones = {c: {n[:-4]: f["ignore"] for n, f in training_labels(c).items()} for c in TRAIN_CLIPS}
    for p in tile_files(tiles):
        if p.suffix == ".jpg":
            os.link(p, out / "images" / "train" / p.name)
            continue
        clip, frame, tx, ty = p.stem.split("_")
        w, h = frame_size(clip)
        s = 1920 / max(w, h)
        small = [[v * s for v in z[:4]] for z in zones[clip][frame] if (z[2] - z[0]) * (z[3] - z[1]) <= MAX_ZONE * w * h]
        text = "\n".join(tile_labels(small, int(tx), int(ty)))
        text = rot90_labels(text) if rotated(p.stem) else text
        (out / "labels" / "train" / p.name).write_text("\n".join(x for x in (p.read_text(), *(f"1{row[1:]}" for row in text.splitlines())) if x))
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/train\nnames:\n  0: vehicle\n  1: doubtful\n")
    return out / "data.yaml"


class CheckTrainer(PairTrainer):
    """The real loader, loss and distiller, without training. The data have two classes, the model keeps one: with one class in the data
    Ultralytics would call every tile with a doubtful object corrupt and leave it out."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        return DetectionModel(cfg, nc=1, ch=self.data["channels"], verbose=False)

    def set_model_attributes(self):
        self.model.nc, self.model.names, self.model.args = 1, {0: "vehicle"}, self.args


def ready_trainer(data_yaml: Path, work: Path, kd, teacher, batch: int, device: str, seed: int = 0) -> CheckTrainer:
    t = CheckTrainer(overrides={**train_settings(40, batch, seed), "model": str(CONFIGS / "wide.yaml"), "data": str(data_yaml), "project": str(work), "name": "check",
                                "exist_ok": True, "device": device, "workers": 0, "verbose": False, "task": "detect", "mode": "train"}, kd=kd, teacher=teacher)
    t._setup_train()
    t._model_train()
    want = len(list((data_yaml.parent / "images" / "train").glob("*.jpg")))
    if len(t.train_loader.dataset) != want:
        raise RuntimeError(f"the loader took {len(t.train_loader.dataset)} of {want} tiles")
    return t


def split_batch(batch: dict) -> tuple[dict, torch.Tensor]:
    """The batch as the detection loss of both variants sees it (vehicles only), and the doubtful boxes [image, x, y, w, h]."""
    doubt = batch["cls"].view(-1) == DOUBTFUL
    only = {**batch, **{k: batch[k][~doubt] for k in ("cls", "bboxes", "batch_idx")}}
    return only, torch.cat([batch["batch_idx"][doubt].view(-1, 1), batch["bboxes"][doubt]], 1)


def cells(boxes: torch.Tensor, n: int, h: int, w: int) -> torch.Tensor:
    """Cells whose centre lies in one of the boxes [image, x, y, w, h] (relative units); shape (n, h, w)."""
    out = torch.zeros(n, h, w, dtype=torch.bool)
    ys, xs = (torch.arange(h) + 0.5) / h, (torch.arange(w) + 0.5) / w
    for i, x, y, bw, bh in boxes.cpu().tolist():
        out[int(i)] |= ((ys - y).abs() <= bh / 2)[:, None] & ((xs - x).abs() <= bw / 2)[None]
    return out


def fit_adapters(distiller, batches: list[torch.Tensor], model):
    """Least squares instead of a long training: the best linear map from the student's channels to the standardised maps of the teacher."""
    with torch.no_grad():
        pairs = [(model(img)["feats"], distiller.teacher_features(img)) for img in batches]
        for i, conv in enumerate(distiller.adapters):
            flat = lambda x: x.permute(1, 0, 2, 3).flatten(1).T.cpu().double()
            s, t = (torch.cat([flat(p[k][i].float()) for p in pairs]) for k in (0, 1))
            s, t = s - s.mean(0), (t - t.mean(0)) / (t.std(0, correction=0) + 1e-6)
            ridge = 1e-3 * s.square().mean(0).sum() * torch.eye(s.shape[1], dtype=s.dtype)
            w = torch.linalg.solve(s.T @ s / len(s) + ridge / s.shape[1], s.T @ t / len(s))
            conv.weight.copy_(w.T[..., None, None].to(conv.weight))


def norm(grads) -> float:
    return float(torch.stack([g.float().square().sum() for g in grads if g is not None]).sum().sqrt())


def measure_batch(t: CheckTrainer, batch: dict) -> dict:
    """Both terms on one augmented batch: values, gradients on the student, and the shares of the areas."""
    batch, doubt = split_batch(batch)
    d, params = t.distiller, [p for p in t.model.parameters() if p.requires_grad]
    preds = t.model(batch["img"])
    loss, _ = t.model.criterion.base(preds, batch)
    maps = d.errors(preds["feats"], batch["img"])
    term = torch.stack([m.mean() for m in maps]).sum()
    g_det = torch.autograd.grad(loss.sum(), params, retain_graph=True, allow_unused=True)
    g_kd = torch.autograd.grad(term * d.cfg.weight * len(batch["img"]), [*params, *d.adapters.parameters()], allow_unused=True)
    g_kd, g_adapters = g_kd[:len(params)], g_kd[len(params):]
    dot = sum(float((a.float() * b.float()).sum()) for a, b in zip(g_det, g_kd) if a is not None and b is not None)
    n_det, n_kd = norm(g_det), norm(g_kd)
    vehicles = torch.cat([batch["batch_idx"].view(-1, 1), batch["bboxes"]], 1)
    shares = []
    for m in maps:
        car = cells(vehicles, *m.shape)
        dbt = cells(doubt, *m.shape) & ~car
        m = m.detach().float().cpu()
        total = float(m.sum())
        shares.append({k: {"area": round(float(mask.float().mean()), 4), "of_term": round(float(m[mask].sum()) / total, 4)}
                       for k, mask in (("vehicles", car), ("doubtful", dbt), ("background", ~(car | dbt)))})
    ok = bool(torch.isfinite(loss).all() and torch.isfinite(term) and np.isfinite([n_det, n_kd, norm(g_adapters)]).all())
    return {"detection_loss": round(float(loss.sum()) / len(batch["img"]), 4), "kd_term": round(float(term), 4), "kd_levels": [round(float(m.mean()), 4) for m in maps],
            "grad_detection": round(n_det, 3), "grad_kd": round(n_kd, 3), "ratio": round(n_kd / n_det, 4), "cosine": round(dot / (n_det * n_kd), 4),
            "grad_adapters": round(norm(g_adapters), 3), "finite": ok, "vehicles": len(vehicles), "doubtful": len(doubt), "area_shares": shares}


def choose_weight(ratios: dict) -> dict:
    """ratios: {fold: {"start": r, "late": r}} measured with weight 1; the gradient of the term grows in proportion to the weight."""
    for w in WEIGHTS:
        if all(r["late"] * w >= LATE_FLOOR for r in ratios.values()):
            top = max(v * w for r in ratios.values() for v in r.values())
            return {"weight": w, "late": {c: round(r["late"] * w, 3) for c, r in ratios.items()}, "largest": round(top, 3), "allowed": top <= CEILING}
    return {"weight": None, "allowed": False}


def gradient_scales(t: CheckTrainer, batches: int, trained=None) -> list[dict]:
    """On `batches` real batches. With `trained` (weights of an earlier run on the same clips) the late phase: that student with fitted adapters."""
    loader = iter(t.train_loader)
    if trained is not None:
        t.model.load_state_dict(trained)
        fit_adapters(t.distiller, [t.preprocess_batch(next(loader))["img"] for _ in range(2)], t.model)
    return [measure_batch(t, t.preprocess_batch(next(loader))) for _ in range(batches)]


# ---- what the teacher sees after the augmentation

def turn(x: torch.Tensor, name: str) -> torch.Tensor:
    """The transforms of the training on pictures or maps (..., height, width)."""
    return {"as filmed": lambda v: v, "left-right": lambda v: v.flip(-1), "up-down": lambda v: v.flip(-2), "turned by 90": lambda v: v.rot90(-1, (-2, -1))}[name](x)


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Chance that a vehicle cell scores above a background cell."""
    order = np.argsort(score, kind="stable")
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    p = positive.sum()
    return float((rank[positive].sum() - p * (p + 1) / 2) / (p * (len(score) - p)))


def busiest_tiles(tiles: Path, per_clip: int) -> dict[str, list[Path]]:
    """Upright tiles with the most vehicles, a fixed rule; one per frame, so that they differ."""
    out = {}
    for c in TRAIN_CLIPS:
        rows = sorted((-len(p.read_text().splitlines()), p.name, p) for p in (tiles / "labels" / "train").glob(f"{c}_*.txt") if not rotated(p.stem))
        seen, out[c] = set(), []
        for _, _, p in rows:
            frame = p.stem.split("_")[1]
            if frame not in seen and len(out[c]) < per_clip:
                seen.add(frame)
                out[c].append(p)
    return out


def teacher_signals(distiller, tiles: Path, per_clip: int = 2) -> dict:
    """Vehicle against background on the maps of the teacher, for every transform.

    The direction "vehicle" is the difference of the mean features of vehicle and background cells on tiles of the other three clips, as filmed.
    AUC 1 = a cell of a vehicle always lies further along it than a cell of background, 0.5 = no signal. Next to it, how many vehicles the
    teacher still boxes (score over 0.1, IoU of at least 0.5): boxes can disappear while the features stay.
    """
    from avd.boxes import iou_matrix
    chosen, names = busiest_tiles(tiles, per_clip), ["as filmed", "left-right", "up-down", "turned by 90", "mosaic of 4"]
    dev, data = distiller.device, {}
    for c, files in chosen.items():
        rgb = [cv2.imread(str(tiles / "images" / "train" / f"{p.stem}.jpg"))[..., ::-1].copy() for p in files]
        img = torch.stack([torch.from_numpy(v).permute(2, 0, 1) for v in rgb]).float() / 255
        boxes = [np.array([[float(v) for v in r.split()[1:]] for r in p.read_text().splitlines()]) for p in files]
        grid = lambda b, n: cells(torch.tensor(np.concatenate([[[0, *row]] for row in b])), 1, n, n)[0]
        for name in names[:4]:
            data[c, name] = [(turn(im, name), {n: turn(grid(b, n), name) for n in (160, 80, 40)}, xyxy(b, name)) for im, b in zip(img, boxes)]
        # a mosaic as in the training, here with the tiles of the clip at half size
        k = [i % len(files) for i in range(4)]
        half = F.interpolate(img, scale_factor=0.5, mode="area")
        picture = torch.cat([torch.cat([half[k[0]], half[k[1]]], 2), torch.cat([half[k[2]], half[k[3]]], 2)], 1)
        placed = np.concatenate([boxes[i] / 2 + [0.5 * (q % 2), 0.5 * (q // 2), 0, 0] for q, i in enumerate(k)])
        data[c, "mosaic of 4"] = [(picture, {n: grid(placed, n) for n in (160, 80, 40)}, xyxy(placed, "as filmed"))]
    feats = {k: [[f[0].flatten(1).T.cpu().numpy() for f in distiller.teacher_features(im[None].to(dev))] for im, _, _ in v] for k, v in data.items()}
    masks = {k: [[m[n].flatten().numpy() for n in (160, 80, 40)] for _, m, _ in v] for k, v in data.items()}
    out = {}
    for name in names:
        per_level = []
        for level in range(3):
            values = []
            for c in TRAIN_CLIPS:
                x = np.concatenate([f[level] for o in TRAIN_CLIPS if o != c for f in feats[o, "as filmed"]])
                y = np.concatenate([m[level] for o in TRAIN_CLIPS if o != c for m in masks[o, "as filmed"]])
                direction = (x[y].mean(0) - x[~y].mean(0)) / (x.std(0) + 1e-6) ** 2
                tx, ty = np.concatenate([f[level] for f in feats[c, name]]), np.concatenate([m[level] for m in masks[c, name]])
                if ty.any():
                    values.append(auc(tx @ direction, ty))
            per_level.append(round(float(np.mean(values)), 3))
        found = total = 0
        for c in TRAIN_CLIPS:
            for im, _, gt in data[c, name]:
                big = F.interpolate(im[None].to(dev), scale_factor=2.0, mode="bilinear", align_corners=False)
                with torch.no_grad():
                    y = distiller.teacher(big)[0][0]
                y = y.T if y.shape[0] == 84 else y  # anchors x (4 + 80)
                score = y[:, 4:][:, COCO_VEHICLES].max(1).values
                keep = score > 0.1
                b = y[keep, :4].cpu().numpy() / 2
                b = np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1) if len(b) else b.reshape(-1, 4)
                found += int((iou_matrix(gt, b).max(1) >= 0.5).sum()) if len(b) else 0
                total += len(gt)
        out[name] = {"auc_by_level_4_8_16": per_level, "boxed_by_teacher": f"{found}/{total}"}
    return {"tiles": {c: [p.stem for p in v] for c, v in chosen.items()}, "transforms": out}


def xyxy(boxes: np.ndarray, name: str) -> np.ndarray:
    """Relative x, y, w, h -> pixels of the transformed tile."""
    x, y, w, h = boxes.T
    if name == "left-right":
        x = 1 - x
    elif name == "up-down":
        y = 1 - y
    elif name == "turned by 90":
        x, y, w, h = 1 - y, x, h, w
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1) * TILE
