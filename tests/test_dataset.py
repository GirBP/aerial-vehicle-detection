import random

import cv2
import numpy as np
import pytest

from avd.common import EVAL_CLIPS, TILE, TRAIN_CLIPS
from avd.images import read_image
from avd.tiles import OVERLAP, tile_grid, tile_labels, tile_origins, to_working_size, write_tiles
from build_dataset import split_frames
from build_dataset_auto import paint_ignore


def test_eval_clip_is_not_a_training_clip():
    assert not set(EVAL_CLIPS) & set(TRAIN_CLIPS)


def test_validation_is_the_end_of_the_clip():
    names = [f"{i:05d}.jpg" for i in range(1, 21)]
    train, val = split_frames(reversed(names))
    assert (len(train), len(val)) == (15, 5)
    assert max(train) < min(val)


@pytest.mark.parametrize("size", [300, 640, 1080, 1920])
def test_tiles_cover_the_whole_side(size):
    for origins in (tile_origins(size, TILE, OVERLAP), tile_grid(size, TILE, 60)):
        covered = np.zeros(size, bool)
        for o in origins:
            covered[o:o + TILE] = True
        assert covered.all() and origins[0] == 0 and origins[-1] == max(0, size - TILE)


def test_tile_labels_shift_clip_and_drop():
    line = tile_labels([[740, 100, 804, 132]], 640, 0)[0].split()
    assert [float(v) for v in line] == pytest.approx([0, (772 - 640) / 640, 116 / 640, 0.1, 0.05])
    assert tile_labels([[600, 10, 700, 50]], 640, 0) != []  # 60 % visible: clipped and kept
    assert tile_labels([[600, 10, 660, 50]], 640, 0) == []  # a third visible: dropped
    assert tile_labels([[10, 10, 12, 40]], 0, 0) == []  # thinner than 3 px


def test_write_tiles_keeps_every_validation_tile(tmp_path):
    random.seed(0)
    img = np.zeros((1080, 1920, 3), np.uint8)
    tiles, boxes = write_tiles(tmp_path, "val", "A_00001", img, [[10, 10, 50, 30]])
    assert (tiles, boxes) == (8, 1)
    assert len(list((tmp_path / "images/val").glob("*.jpg"))) == len(list((tmp_path / "labels/val").glob("*.txt"))) == 8


def test_working_size_scale():
    img, s = to_working_size(np.zeros((2160, 3840, 3), np.uint8))
    assert s == 0.5 and img.shape[:2] == (1080, 1920)


def test_ignore_zone_is_painted_unless_it_covers_a_label():
    img = np.random.default_rng(0).integers(0, 255, (400, 400, 3), np.uint8)
    before = img.copy()
    assert paint_ignore(img, [[100, 100, 120, 110]], [[98, 98, 122, 112], [200, 200, 220, 210]]) == 1
    assert (img[100:110, 100:120] == before[100:110, 100:120]).all()
    assert len(np.unique(img[200:210, 200:220].reshape(-1, 3), axis=0)) == 1


def test_missing_frame_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="nothing.jpg"):
        read_image(tmp_path / "nothing.jpg")
    cv2.imwrite(str(tmp_path / "a.jpg"), np.zeros((4, 4, 3), np.uint8))
    assert read_image(tmp_path / "a.jpg").shape == (4, 4, 3)
