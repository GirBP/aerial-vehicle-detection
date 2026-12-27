"""Навчання wide з пропуском сумнівних зон і перевірка на золотих кадрах A-D. train_new.py <дані> <назва> <епох> [ключ=значення …]

У функції втрат зони класу 1 і машини, вужчі за MIN_PX пікселів, не карають модель: ні за рамку, ні за її відсутність.
Так само вона пропускає машини, корінь із площі яких виходить за межі SIZE_MIN…SIZE_MAX: їх модель побачить на іншому розмірі кадру.
"""
import json, os, random, sys, time
from pathlib import Path
ROOT = Path(os.environ.get("AVD", Path(__file__).resolve().parents[2])); sys.path.insert(0, str(ROOT / "src"))
import cv2, numpy as np, torch, ultralytics.utils.loss as L
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from avd.common import TRAIN_CLIPS
from avd.detector import TRAIN_ARGS, check_budget, golden_frames
from avd.metrics import evaluate, f1, sweep
MIN_PX, MAX_GT, SIZE_MIN, SIZE_MAX = 4.0, *(int(os.environ.get(k, v)) for k, v in (("MAX_GT", 100), ("SIZE_MIN", 0), ("SIZE_MAX", 10000))); _loss = L.v8DetectionLoss.get_assigned_targets_and_loss
def doubt_mask(batch, zone, n, h4, w4, device):
    m = torch.zeros(n, h4, w4)  # клітинки кроку 4 пікселі, яких торкається зона
    if zone.any():
        b = batch["bboxes"][zone].float().cpu(); i = batch["batch_idx"].view(-1)[zone].long().cpu().tolist()
        x1, x2 = ((b[:, 0] - b[:, 2] / 2) * w4).floor().clamp(0, w4 - 1).int().tolist(), ((b[:, 0] + b[:, 2] / 2) * w4).floor().clamp(0, w4 - 1).int().tolist()
        y1, y2 = ((b[:, 1] - b[:, 3] / 2) * h4).floor().clamp(0, h4 - 1).int().tolist(), ((b[:, 1] + b[:, 3] / 2) * h4).floor().clamp(0, h4 - 1).int().tolist()
        a = m.numpy()
        for k, p, q, r, s in zip(i, x1, y1, x2, y2): a[k, q:s + 1, p:r + 1] = 1
    return m.to(device)
def crowd(idx, zone):
    """Понад MAX_GT машин на зразок: зайві, вибрані випадково, стають сумнівними зонами, бо пам'ять росте з їхньою кількістю."""
    i = idx.long().cpu(); z = zone.cpu(); out = torch.zeros_like(z)
    for k, c in zip(*(v.tolist() for v in i[~z].unique(return_counts=True))):
        if c > MAX_GT: j = ((i == k) & ~z).nonzero().view(-1); out[j[torch.randperm(c)[MAX_GT:]]] = True
    return out.to(zone.device)
def patched(self, preds, batch, **kw):
    f = preds["feats"]; n, (h4, w4) = f[0].shape[0], f[0].shape[2:]; st = float(self.stride[0]); b = batch["bboxes"]
    zone = (batch["cls"].view(-1) > 0) | (b[:, 2] * w4 * st < MIN_PX) | (b[:, 3] * h4 * st < MIN_PX)
    area = b[:, 2] * w4 * st * b[:, 3] * h4 * st; zone = zone | (area < SIZE_MIN ** 2) | (area > SIZE_MAX ** 2)
    zone = zone | crowd(batch["batch_idx"].view(-1), zone); m = doubt_mask(batch, zone, n, h4, w4, f[0].device)
    flat = torch.cat([m[:, k // 2::k, k // 2::k].reshape(n, -1) for k in (int(s / self.stride[0]) for s in self.stride)], 1)[..., None]
    keep = ~zone; real = {**batch, "cls": batch["cls"][keep], "bboxes": b[keep], "batch_idx": batch["batch_idx"][keep]}; bce = self.bce
    self.bce = lambda p, t: bce(p, t) * (1 - flat * (t.sum(-1, keepdim=True) <= 0))
    try: return _loss(self, preds, real, **kw)
    finally: self.bce = bce
L.v8DetectionLoss.get_assigned_targets_and_loss = patched
class Turned(YOLODataset):
    """Половину зразків повертає на 90° за годинниковою стрілкою (крок 11: повороти піднімають AP). Разом із відбиттями це дає всі 8 положень."""
    def get_image_and_label(self, index, full=False):
        l = super().get_image_and_label(index, full)
        if full or random.random() >= 0.5: return l
        i = l["instances"]; b = i.bboxes; assert i._bboxes.format == "xywh" and i.normalized
        i._bboxes.bboxes = np.stack([1 - b[:, 1], b[:, 0], b[:, 3], b[:, 2]], 1).astype(b.dtype)
        l["img"] = cv2.rotate(l["img"], cv2.ROTATE_90_CLOCKWISE); l.update({k: l[k][::-1] for k in ("ori_shape", "resized_shape", "ratio_pad")}); return l
class Trainer(DetectionTrainer):
    """Дані мають два класи, а модель — один: зони класу 1 бачить лише функція втрат."""
    turn = True
    def build_dataset(self, img_path, mode="train", batch=None):
        d = super().build_dataset(img_path, mode, batch)
        if mode == "train" and self.turn: d.__class__ = Turned
        return d
    def get_model(self, cfg=None, weights=None, verbose=True):
        m = DetectionModel(cfg, nc=1, ch=self.data["channels"], verbose=False)
        if weights: m.load(weights)
        return m
    def set_model_attributes(self):
        self.model.nc, self.model.names, self.model.args = 1, {0: "vehicle"}, self.args
def score(model, device, verbose=True):
    fr = {c: golden_frames(model, c, device) for c in TRAIN_CLIPS}; allf = [x for c in TRAIN_CLIPS for x in fr[c]]; res, ap = sweep(allf); thr = max(res, key=lambda t: f1(res[t])); r = res[thr]
    out = {"ap": round(ap, 4), "clip_ap": {c: round(sweep(fr[c])[1], 4) for c in TRAIN_CLIPS}, "conf": thr, "f1": round(f1(r), 4), "bands": {b: {k: round(r[b][k] or 0, 3) for k in ("detection_rate", "precision")} for b in r if b != "_meta"}}
    if verbose: print(json.dumps(out, ensure_ascii=False), flush=True)
    return out, fr
if __name__ == "__main__":
    data, name, ep = sys.argv[1], sys.argv[2], int(sys.argv[3]); kv = dict(a.split("=") for a in sys.argv[4:]); num = lambda v: float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v
    cfg = kv.pop("cfg", str(ROOT / "configs/wide.yaml")); init = kv.pop("init", None); seed = int(kv.pop("seed", 0)); batch = int(kv.pop("batch", 16)); workers = int(kv.pop("workers", 4)); amp = kv.pop("amp", "0") == "1"; Trainer.turn = kv.pop("rot", "1") == "1"
    dev = os.environ.get("DEV") or ("cuda" if torch.cuda.is_available() else "mps"); runs = Path(__file__).resolve().parent / "runs"
    args = {**TRAIN_ARGS, "scale": 0.9, "hsv_h": 0.03, "hsv_s": 0.9, "hsv_v": 0.6, "amp": amp, **{k: num(v) for k, v in kv.items()}}
    t = time.time(); m = YOLO(cfg)
    if init: m.load(init); args["pretrained"] = True  # із pretrained=False з TRAIN_ARGS Ultralytics відкидає завантажені ваги й починає з нуля
    check_budget(m.model)
    m.train(trainer=Trainer, data=f"{data}/data.yaml", epochs=ep, batch=batch, seed=seed, device=0 if dev == "cuda" else dev, workers=workers, val=False, project=str(runs), name=name, exist_ok=True, verbose=False, save_period=-1, **args)
    t = time.time() - t; best = YOLO(str(runs / name / "weights/last.pt")); print("навчання", round(t), "с, параметрів", check_budget(best.model)); out, fr = score(best, dev)
    (runs / name / "score.json").write_text(json.dumps({"name": name, "data": data, "epochs": ep, "seed": seed, "args": args, "init": init, "rot": Trainer.turn, "size_range": [SIZE_MIN, SIZE_MAX], "train_s": round(t), **out})); (runs / name / "pred.json").write_text(json.dumps(fr, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)))
