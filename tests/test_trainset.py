"""Training labels come from their sources, not from stale copies, and a held-out clip is absent from its fold in every form."""
import json

import cv2
import numpy as np
import pytest

from avd import trainset
from avd.common import TRAIN_CLIPS
from avd.crossval import make_fold
from avd.trainset import check_fold, clip_of, tiles_digest, training_labels

A, B = [10.0, 10.0, 30.0, 20.0], [50.0, 50.0, 70.0, 60.0]


@pytest.fixture
def labels(tmp_path, monkeypatch):
    for name in ("FRAMES", "GOLDEN", "LABELS", "LABELS_AUTO", "REVIEW"):
        monkeypatch.setattr(trainset, name, tmp_path / name.lower())

    def put(path, obj):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(json.dumps(obj))
    put("golden", {"A": ["00001.jpg"]})
    put("frames/A/meta.json", {"width": 100, "height": 100, "n": 2})
    put("labels/A.json", {"00001.jpg": [[*A, 1.0, 0.0], [*B, 1.0, 0.0]]})
    put("review/A.json", {"00001.jpg": {"reviewed": True, "boxes": [{"b": A, "id": "T0"}, {"b": B, "id": "H1"}]}})
    # the copy of the golden frame was made before the human added the second box
    put("labels_auto/A.json", {"00001.jpg": {"source": "golden", "labels": [A], "ignore": []}, "00002.jpg": {"source": "workflow", "labels": [B], "ignore": [A]}})
    return put


def test_a_stale_copy_of_a_golden_frame_is_not_used(labels):
    t = training_labels("A")
    assert t["00001.jpg"] == {"source": "human", "labels": [A, B], "ignore": []}
    assert t["00002.jpg"] == {"source": "workflow", "labels": [B], "ignore": [A]}


@pytest.mark.parametrize("state, match", [
    ({"reviewed": False, "boxes": []}, "no human has confirmed"),
    ({"reviewed": True, "boxes": [{"b": A, "id": "T0"}, {"b": B, "id": "T0"}]}, "share one id"),
    ({"reviewed": True, "boxes": [{"b": A, "id": "T0"}]}, "differs from data/review"),
    ({"reviewed": True, "boxes": [{"b": A, "id": "T0"}, {"b": [51.0, 50.0, 70.0, 60.0], "id": "H1"}]}, "differs from data/review")])
def test_labels_that_do_not_match_the_editor_are_refused(labels, state, match):
    labels("review/A.json", {"00001.jpg": state})
    with pytest.raises(ValueError, match=match):
        training_labels("A")


def test_control_clips_and_lost_frames_are_refused(labels):
    with pytest.raises(ValueError, match="not a training clip"):
        training_labels("eval2")
    labels("frames/A/meta.json", {"width": 100, "height": 100, "n": 3})
    with pytest.raises(ValueError, match="2 labelled frames of 3"):
        training_labels("A")


@pytest.fixture
def tiles(tmp_path):
    """Three neighbouring frames per clip, two tiles each; every other tile is stored turned, as in the real set."""
    rng, plain = np.random.default_rng(0), tmp_path / "plain"
    for kind in ("images", "labels"):
        (plain / kind / "train").mkdir(parents=True)
    for c in TRAIN_CLIPS:
        for f in range(1, 4):
            for x in (0, 512):
                stem = f"{c}_{f:05d}_{x}_0"
                cv2.imwrite(str(plain / "images/train" / f"{stem}.jpg"), rng.integers(0, 255, (64, 64, 3), np.uint8))
                (plain / "labels/train" / f"{stem}.txt").write_text("0 0.5 0.5 0.1 0.2")
    make_fold(plain, tmp_path / "tiles", "", rotate=True)
    return tmp_path / "tiles"


@pytest.mark.parametrize("held_out", TRAIN_CLIPS)
def test_held_out_clip_is_absent_with_all_its_tiles_neighbours_and_turned_copies(tiles, tmp_path, held_out):
    fold = tmp_path / "fold"
    make_fold(tiles, fold, held_out)
    r = check_fold(fold, tiles, held_out)
    assert r["tiles"] == 18 and held_out not in r["clips"] and len(r["clips"]) == 3
    assert {clip_of(p) for p in fold.rglob("*_*") if p.is_file()} == set(TRAIN_CLIPS) - {held_out}
    pictures = lambda clips: {cv2.rotate(cv2.imread(str(p)), k).tobytes() if k is not None else cv2.imread(str(p)).tobytes()
                              for p in (tiles / "images/train").iterdir() if clip_of(p) in clips for k in (None, 0, 1, 2)}
    assert not pictures({held_out}) & pictures(set(TRAIN_CLIPS) - {held_out})


def test_leaks_and_losses_are_found(tiles, tmp_path):
    fold = tmp_path / "fold"

    def fresh():
        make_fold(tiles, fold, "B")
    fresh()
    (fold / "images/train/B_00001_0_0.jpg").write_bytes(b"x")
    with pytest.raises(ValueError, match="holds tiles of"):
        check_fold(fold, tiles, "B")
    fresh()
    (fold / "images/train/A_00001_0_0.jpg").unlink()
    with pytest.raises(ValueError, match="1 files are missing"):
        check_fold(fold, tiles, "B")
    fresh()
    victim = fold / "images/train/A_00001_0_0.jpg"
    victim.unlink()
    victim.write_bytes((tiles / "images/train/B_00001_0_0.jpg").read_bytes())  # a picture of the held-out clip under a foreign name
    with pytest.raises(ValueError, match="under other names"):
        check_fold(fold, tiles, "B")


def test_final_training_takes_all_four_clips(tiles, tmp_path):
    make_fold(tiles, tmp_path / "all", "")
    r = check_fold(tmp_path / "all", tiles, "")
    assert r["clips"] == TRAIN_CLIPS and r["digest"] == tiles_digest(tiles)
