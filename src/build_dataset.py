"""Labels (native px) -> YOLO tile dataset at the working resolution.

Split (fixed, decided before any training): the last VAL_FRAC of every TRAIN clip in time
is validation. The eval clip is never read here.
"""
import argparse
import random
import shutil

from avd.common import EVAL_CLIPS, FRAMES, LABELS, LABELS_RAW, TRAIN_CLIPS, YOLO_DS, load_json, save_json
from avd.images import read_image
from avd.tiles import to_working_size, write_data_yaml, write_tiles

VAL_FRAC = 0.25


def split_frames(names):
    names = sorted(names)
    k = int(round(len(names) * (1 - VAL_FRAC)))
    return names[:k], names[k:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="use unreviewed teacher labels (iteration 0 only)")
    ap.add_argument("--conf", type=float, default=0.3, help="teacher confidence cut when --raw")
    a = ap.parse_args()
    random.seed(0)
    if YOLO_DS.exists():
        shutil.rmtree(YOLO_DS)
    stats = {}
    split_map = {}
    for clip in TRAIN_CLIPS:
        assert clip not in EVAL_CLIPS
        labels = load_json((LABELS_RAW if a.raw else LABELS) / f"{clip}.json")
        tr, va = split_frames(labels)
        split_map[clip] = {"train": tr, "val": va}
        for split, names in (("train", tr), ("val", va)):
            for name in names:
                img, s = to_working_size(read_image(FRAMES / clip / name))
                boxes = [[v * s for v in b[:4]] for b in labels[name] if (not a.raw or b[4] >= a.conf)]
                n_tiles, n_boxes = write_tiles(YOLO_DS, split, f"{clip}_{name[:-4]}", img, boxes)
                st = stats.setdefault(split, {"tiles": 0, "boxes": 0})
                st["tiles"] += n_tiles
                st["boxes"] += n_boxes
    write_data_yaml(YOLO_DS, "images/val")
    save_json(split_map, YOLO_DS / "split.json")
    print(stats)


if __name__ == "__main__":
    main()
