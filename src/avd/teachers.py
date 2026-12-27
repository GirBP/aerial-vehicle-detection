"""Teacher detectors behind one interface, and labelling a frame with them on native-resolution tiles.

Boxes are [x1, y1, x2, y2, conf, prompt_idx] in native pixels; prompt_idx points into PROMPTS.
"""
import contextlib
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics.engine.results import Boxes
from ultralytics.nn import text_model

from avd.common import MODELS, ROOT
from avd.tiles import tile_origins

# The CLIP text encoder is kept in the project: the default folder comes from the user's global Ultralytics settings
text_model.WEIGHTS_DIR = ROOT / "weights"

TILE, OVERLAP, EDGE, BATCH = 1280, 0.25, 3, 2
PROMPTS = ["car", "truck", "bus", "van", "motorcycle"]
COCO = {2: 0, 7: 1, 5: 2, 3: 4}  # COCO class id -> index in PROMPTS (car, truck, bus, van, motorcycle)
HF = {"grounding-dino-base": "IDEA-Research/grounding-dino-base", "grounding-dino-tiny": "IDEA-Research/grounding-dino-tiny",
      "owlv2-base": "google/owlv2-base-patch16-ensemble", "owlv2-large": "google/owlv2-large-patch14-ensemble"}


class HFTeacher:
    def __init__(self, name: str):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.dino = "dino" in name
        self.proc = AutoProcessor.from_pretrained(HF[name])
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(HF[name]).eval()
        self.dev = None

    def _to(self, device: str):
        if self.dev != device:
            self.model.to(device)
            self.dev = device

    @torch.no_grad()
    def predict(self, imgs, conf=0.05, device="cpu", **_):
        imgs = imgs if isinstance(imgs, list) else [imgs]
        self._to(device)
        out = []
        for img in imgs:  # one at a time: these models are heavy and the tiles are large
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if self.dino:
                inp = self.proc(images=rgb, text=" . ".join(PROMPTS) + " .", return_tensors="pt").to(device)
                res = self.proc.post_process_grounded_object_detection(self.model(**inp), inp.input_ids, threshold=conf,
                                                                       text_threshold=conf, target_sizes=[(h, w)])[0]
                names = res.get("text_labels", res.get("labels"))
                # a phrase like "car truck" counts as its first known word; an empty one is dropped
                cls = [next((i for i, p in enumerate(PROMPTS) if p in str(n).split()), -1) for n in names]
            else:
                inp = self.proc(images=rgb, text=[[f"a photo of a {p}" for p in PROMPTS]], return_tensors="pt").to(device)
                side = max(h, w)  # OWLv2 pads the image to a square, boxes come back in that square
                res = self.proc.post_process_grounded_object_detection(self.model(**inp), threshold=conf, target_sizes=[(side, side)])[0]
                cls = res["labels"].tolist()
            keep = [i for i, c in enumerate(cls) if c >= 0]
            box = res["boxes"].float().cpu()[keep]
            box[:, [0, 2]] = box[:, [0, 2]].clamp(0, w)
            box[:, [1, 3]] = box[:, [1, 3]].clamp(0, h)
            ok = (box[:, 2] - box[:, 0] > 1) & (box[:, 3] - box[:, 1] > 1) & ((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]) < 0.5 * h * w)
            out.append(SimpleNamespace(orig_shape=(h, w), boxes=SimpleNamespace(
                xyxy=box[ok], conf=res["scores"].float().cpu()[keep][ok], cls=torch.tensor(cls, dtype=torch.float32)[keep][ok])))
        return out


class CocoOnly:
    """A COCO detector restricted to vehicle classes, answering with PROMPTS indices like the open-vocabulary ones."""

    def __init__(self, model):
        self.model = model

    def predict(self, *a, **k):
        res = self.model.predict(*a, classes=list(COCO), **k)
        for r in res:
            d = r.boxes.data.clone()  # inference tensors cannot be edited in place
            d[:, 5] = torch.tensor([COCO[int(c)] for c in r.boxes.cls], device=d.device)
            r.boxes = Boxes(d, r.orig_shape)
        return res


def build(name: str):
    """Teacher by name (a Hugging Face key or a weights file). Weights are looked for, and downloaded, in MODELS."""
    MODELS.mkdir(exist_ok=True)
    with contextlib.chdir(MODELS):  # Ultralytics resolves weights and text encoders against the current folder
        return _build(name)


def _build(name: str):
    if name in HF:
        return HFTeacher(name)
    from ultralytics import RTDETR, YOLO, YOLOE, YOLOWorld
    if "world" in name:
        m = YOLOWorld(name)
        m.set_classes(PROMPTS)
        return m
    if "yoloe" in name:
        m = YOLOE(name)
        m.set_classes(PROMPTS, m.get_text_pe(PROMPTS))
        return m
    if "rtdetr" in name:
        return CocoOnly(RTDETR(name))
    return CocoOnly(YOLO(name))


def label_frame(model, img, conf, device):
    H, W = img.shape[:2]
    tiles, origins = [], []
    for y in tile_origins(H, TILE, OVERLAP):
        for x in tile_origins(W, TILE, OVERLAP):
            tiles.append(img[y:y + TILE, x:x + TILE])
            origins.append((x, y))
    out = []
    for i in range(0, len(tiles), BATCH):
        res = model.predict(tiles[i:i + BATCH], imgsz=TILE, conf=conf,
                            device=device, verbose=False)
        for r, (ox, oy) in zip(res, origins[i:i + BATCH]):
            b = r.boxes
            for (x1, y1, x2, y2), c, k in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
                th, tw = r.orig_shape
                # drop boxes cut by an inner tile border: the overlap guarantees another tile sees them whole
                cut = ((x1 < EDGE and ox > 0) or (y1 < EDGE and oy > 0) or
                       (x2 > tw - EDGE and ox + tw < W) or (y2 > th - EDGE and oy + th < H))
                if not cut:
                    out.append([x1 + ox, y1 + oy, x2 + ox, y2 + oy, c, k])
    # full-frame pass catches objects larger than the tile overlap
    r = model.predict(img, imgsz=TILE, conf=conf, device=device, verbose=False)[0]
    for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                      r.boxes.cls.cpu().numpy()):
        out.append([x1, y1, x2, y2, c, k])
    if not out:
        return []
    a = torch.tensor(np.array(out, dtype=np.float32))
    keep = nms(a[:, :4], a[:, 4], 0.55)  # class-agnostic: everything is "vehicle"
    return [[round(float(v), 2) for v in row] for row in a[keep].tolist()]
