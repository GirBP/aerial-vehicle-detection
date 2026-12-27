"""How many vehicles of A-D are too large for the head of `wide`? Reads training clips only.

A side of a decoded box is at most 2 * (reg_max - 1) * stride pixels of the network input: 96 px for reg_max 4 at the coarsest stride 16.
For a vehicle w x h the best possible IoU is min(w, 96) * min(h, 96) / (w * h); below 0.5 it cannot be found, whatever the training.

  1. the limit itself, decoded by the real head;
  2. whole frames at 1920 px, as in inference: golden frames and all labels;
  3. training tiles after augmentation, together with the size mask of an earlier prototype (vehicles whose square root of the area is above
     72 px were left out of the loss) - what it would remove here.

  -> results/size_limits.json
"""
import random

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data import build_yolo_dataset
from ultralytics.utils import DEFAULT_CFG

from avd.common import CONFIGS, GOLDEN, RESULTS, ROOT, TILE, TRAIN_CLIPS, WORK_LONG, load_json, save_json
from avd.distance import bands_of, frame_size, view_of
from avd.training import train_settings
from avd.trainset import training_labels

TILES, MASK_PX, PASSES = ROOT / "data" / "yolo_v2", 72, 2


def side_limit(model) -> float:
    """The largest side the head can decode: all four distances at the last bin of the distribution, at every anchor."""
    head = model.model[-1]
    feats = [torch.zeros(1, 1, int(TILE / s), int(TILE / s)) for s in head.stride]
    n = sum(f.shape[2] * f.shape[3] for f in feats)
    boxes = torch.full((1, 4 * head.reg_max, n), -50.0)
    boxes[:, head.reg_max - 1::head.reg_max] = 50.0
    decoded = head._get_decode_boxes({"boxes": boxes, "feats": feats})[0]  # x, y, w, h
    return float(decoded[2:].max())


def best_iou(w, h, limit: float) -> np.ndarray:
    return np.minimum(w, limit) * np.minimum(h, limit) / (w * h)


def summary(wh: np.ndarray, limit: float) -> dict:
    w, h = wh.T
    q = best_iou(w, h, limit)
    return {"boxes": len(wh), "a_side_over_the_limit": int((np.maximum(w, h) > limit).sum()), "cannot_reach_iou_0.5": int((q < 0.5).sum()),
            "longest_side_percentiles_50_95_100": [round(float(v), 1) for v in np.percentile(np.maximum(w, h), [50, 95, 100])] if len(wh) else None}


def main():
    model = YOLO(str(CONFIGS / "wide.yaml")).model
    limit = side_limit(model)
    head = model.model[-1]
    out = {"head": {"reg_max": head.reg_max, "strides": head.stride.tolist(), "side_limit_px": round(limit, 3),
                    "formula_px": 2 * (head.reg_max - 1) * int(head.stride.max())}}
    print(out["head"])

    whole = {}
    for c in TRAIN_CLIPS:
        s, golden = WORK_LONG / max(frame_size(c)), set(load_json(GOLDEN)[c])
        rows = {"golden": [], "golden_0_400m": [], "all_labels": []}
        for n, f in training_labels(c).items():
            wh = [[(b[2] - b[0]) * s, (b[3] - b[1]) * s] for b in f["labels"]]
            rows["all_labels"] += wh
            if n in golden:
                rows["golden"] += wh
                rows["golden_0_400m"] += [v for v, b in zip(wh, bands_of(f["labels"], view_of(c, n))) if b is not None]
        whole[c] = {k: summary(np.array(v).reshape(-1, 2), limit) for k, v in rows.items()}
    counts = ("boxes", "a_side_over_the_limit", "cannot_reach_iou_0.5")
    whole["A-D"] = {k: {m: sum(whole[c][k][m] for c in TRAIN_CLIPS) for m in counts} for k in ("golden", "golden_0_400m", "all_labels")}
    out["whole_frames_1920"] = whole
    for c, r in whole.items():
        print(c, r["golden_0_400m"], "| all labels:", {k: r["all_labels"][k] for k in ("boxes", "cannot_reach_iou_0.5")})

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    cfg = get_cfg(DEFAULT_CFG, {**train_settings(40, 12, 0), "task": "detect"})
    data = {"names": {0: "vehicle"}, "nc": 1, "channels": 3}
    ds = build_yolo_dataset(cfg, str(TILES / "images" / "train"), 12, data, mode="train", stride=32)
    wh = np.concatenate([ds[i]["bboxes"].numpy()[:, 2:] * TILE for _ in range(PASSES) for i in range(len(ds))])
    size, reach = np.sqrt(wh.prod(1)), best_iou(*wh.T, limit)
    out["augmented_tiles_640"] = {**summary(wh, limit), "examples": PASSES * len(ds), "share_that_cannot_reach_iou_0.5": round(float((reach < 0.5).mean()), 4),
                                  "old_mask_px": MASK_PX, "removed_by_old_mask": int((size > MASK_PX).sum()),
                                  "removed_although_reachable": int(((size > MASK_PX) & (reach >= 0.5)).sum()),
                                  "left_although_unreachable": int(((size <= MASK_PX) & (reach < 0.5)).sum())}
    print("after augmentation:", out["augmented_tiles_640"])
    save_json(out, RESULTS / "size_limits.json")


if __name__ == "__main__":
    main()
