"""Labels of the training frames (avd/trainset.py) -> YOLO tile dataset at the working resolution.

  --holdout   golden frames are the validation set and are not trained on (used to compare architectures)
  default     every training frame is trained on (the final run, after everything is chosen)
  --no-paint  ignore zones stay as they are (data/yolo_all_nopaint by default), to test whether painting them hurts
  --rotate    every other tile is stored turned by 90 degrees, as the variant `all` of avd/crossval.py wants it

Ignore zones (objects the workflow could not decide on) are painted with the mean colour of the frame, so they are
neither positives nor background. A zone that covers a label is left alone: the label wins. The eval clip is never read.

The set of the final trainings:  build_dataset_auto.py --no-paint --rotate --out yolo_v2
"""
import argparse
import random
import shutil

import numpy as np

from avd.boxes import iou_matrix
from avd.common import EVAL_CLIPS, FRAMES, ROOT, TRAIN_CLIPS, save_json
from avd.crossval import make_fold
from avd.images import read_image
from avd.tiles import to_working_size, write_data_yaml, write_tiles
from avd.trainset import tiles_digest, training_labels

MAX_ZONE = 0.01  # share of the frame area


def paint_ignore(img, labels, ignore):
    """Returns how many zones were painted."""
    lab = np.array(labels, float).reshape(-1, 4)
    mean = img.reshape(-1, 3).mean(0)
    n = 0
    for z in ignore:
        if (z[2] - z[0]) * (z[3] - z[1]) > MAX_ZONE * img.shape[0] * img.shape[1]:
            continue  # a zone this large is a group or a mistake, not one doubtful vehicle
        if len(lab):
            cx, cy = (lab[:, 0] + lab[:, 2]) / 2, (lab[:, 1] + lab[:, 3]) / 2
            inside = (cx >= z[0]) & (cx <= z[2]) & (cy >= z[1]) & (cy <= z[3])
            if inside.any() or iou_matrix(np.array([z], float), lab).max() > 0.3:
                continue
        x1, y1, x2, y2 = (int(round(v)) for v in z)
        img[max(0, y1):y2, max(0, x1):x2] = mean
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--no-paint", action="store_true")
    ap.add_argument("--rotate", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.holdout and a.rotate:
        ap.error("--rotate is for the final trainings, which have no holdout")
    out = ROOT / "data" / (a.out or ("yolo_holdout" if a.holdout else "yolo_all") + ("_nopaint" if a.no_paint else ""))
    random.seed(0)
    if out.exists():
        shutil.rmtree(out)
    stats = {"painted_ignore_zones": 0, "paint": not a.no_paint}
    for clip in TRAIN_CLIPS:
        assert clip not in EVAL_CLIPS
        for name, fr in training_labels(clip).items():
            split = "val" if a.holdout and fr["source"] == "human" else "train"
            img, s = to_working_size(read_image(FRAMES / clip / name))
            boxes = [[v * s for v in b[:4]] for b in fr["labels"]]
            if not a.no_paint:
                stats["painted_ignore_zones"] += paint_ignore(img, boxes, [[v * s for v in z[:4]] for z in fr["ignore"]])
            n_tiles, n_boxes = write_tiles(out, split, f"{clip}_{name[:-4]}", img, boxes)
            st = stats.setdefault(split, {"frames": 0, "tiles": 0, "boxes": 0})
            st["frames"] += n_tiles > 0
            st["tiles"] += n_tiles
            st["boxes"] += n_boxes
    val = "images/val" if a.holdout else "images/train"  # Ultralytics wants a val path even when validation is off
    write_data_yaml(out, val)
    if a.rotate:  # the same two steps as in step 3: tiles first, then half of them turned and written again
        plain = out.with_name(out.name + ".plain")
        shutil.rmtree(plain, ignore_errors=True)
        out.rename(plain)
        make_fold(plain, out, "", rotate=True)
        shutil.rmtree(plain)
        stats["rotated"] = True
    stats["digest"] = tiles_digest(out)
    save_json(stats, out / "stats.json")
    print(out.name, stats)


if __name__ == "__main__":
    main()
