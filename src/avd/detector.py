"""The trained detector: parameter budget and the one way a frame becomes boxes. Every script and notebook predicts through this module."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from avd.common import FRAMES, GOLDEN, LABELS, MIN_SCORE, TILE, WORK_LONG, load_json
from avd.distance import view_of
from avd.images import read_image
from avd.tiles import to_working_size

PARAM_LIMIT = 500_000
# Settings shared by every training, so that runs stay comparable; what varies (epochs, batch, seed, device) is passed next to them
TRAIN_ARGS = dict(imgsz=TILE, pretrained=False, scale=0.5, mosaic=1.0, close_mosaic=5, fliplr=0.5, flipud=0.5, degrees=0.0, amp=False, patience=0, plots=False)
SINGLE = "single scale"


@dataclass(frozen=True)
class Inference:
    """How a frame becomes boxes. A threshold is valid only for the values it was chosen with, so they are saved next to it and compared."""
    long_side: int = WORK_LONG  # the frame is resized to it with cv2.INTER_AREA; Ultralytics pads the other side to a multiple of 32
    min_score: float = MIN_SCORE
    nms_iou: float = 0.6
    max_det: int = 1000
    merge: str = SINGLE  # how boxes found at several frame sizes are joined: only one size is used

    def __post_init__(self):
        wrong = [name for name, ok in (("long_side", isinstance(self.long_side, int) and 320 <= self.long_side <= 3840 and self.long_side % 32 == 0),
                                       ("min_score", 0 < self.min_score < 1), ("nms_iou", 0 < self.nms_iou < 1),
                                       ("max_det", isinstance(self.max_det, int) and self.max_det >= 1), ("merge", self.merge == SINGLE)) if not ok]
        if wrong:
            raise ValueError(f"unusable inference settings: { {n: getattr(self, n) for n in wrong} }")

    def as_dict(self) -> dict:
        return asdict(self)


def count_params(model) -> int:
    """All parameters, frozen ones too."""
    return sum(p.numel() for p in model.parameters())


def check_budget(model) -> int:
    n = count_params(model)
    if n >= PARAM_LIMIT:
        raise ValueError(f"{n:,} parameters: over the {PARAM_LIMIT:,} budget")
    return n


def predict_frame(model, img, device: str, cfg: Inference = Inference()) -> tuple[list, float]:  # noqa: B008  (frozen, so sharing is safe)
    """Boxes [x1, y1, x2, y2, conf] at the working resolution and the scale native -> working."""
    img, s = to_working_size(img, cfg.long_side)
    r = model.predict(img, imgsz=cfg.long_side, conf=cfg.min_score, iou=cfg.nms_iou, device=device, verbose=False, max_det=cfg.max_det)[0]
    return [[*map(float, b), float(c)] for b, c in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist())], s


def golden_frames(model, clip: str, device: str) -> list[dict]:
    """Predictions next to the hand-checked boxes for the golden frames of a clip, in the format of metrics.evaluate."""
    labels, out = load_json(LABELS / f"{clip}.json"), []
    for name in sorted(load_json(GOLDEN)[clip]):
        pred, s = predict_frame(model, read_image(FRAMES / clip / name), device)
        out.append({"gt": [[v * s for v in b[:4]] for b in labels[name]], "pred": pred, "view": view_of(clip, name, s)})
    return out
