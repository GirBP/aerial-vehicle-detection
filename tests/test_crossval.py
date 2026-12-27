import cv2
import numpy as np

from avd.common import GOLDEN, TRAIN_CLIPS, load_json
from avd.crossval import VARIANTS, as_text, complete_seeds, make_fold, rot90_labels, rotated, run_name, summarize, summarize_variants, variants_text, with_views
from avd.distance import View, distances

BOX = [100, 100, 160, 130]
VIEW = View(1920, 1080, 90.0)
assert distances([BOX], VIEW)[0] < 200


def frames(found: int, total: int = 10, conf: float = 0.5) -> list:
    """One golden frame with `total` vehicles of which `found` are detected."""
    gt = [[b + 100 * i if j % 2 == 0 else b for j, b in enumerate(BOX)] for i in range(total)]
    return [{"gt": gt, "pred": [[*g, conf] for g in gt[:found]], "view": VIEW}]


def runs(short: list, long: list) -> dict:
    return {(c, e, s): frames(n) for e, counts in ((40, short), (100, long)) for s, n in enumerate(counts) for c in TRAIN_CLIPS}


def test_fold_has_no_tiles_of_the_held_out_clip(tmp_path):
    for c in TRAIN_CLIPS:
        for kind, ext in (("images", "jpg"), ("labels", "txt")):
            p = tmp_path / "all" / kind / "train" / f"{c}_00001_0_0.{ext}"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(c)
    assert make_fold(tmp_path / "all", tmp_path / "fold", "B") == 3
    names = sorted(p.name for p in (tmp_path / "fold").rglob("*_*") if p.is_file())
    assert len(names) == 6 and not any(n.startswith("B") for n in names)


def test_longer_training_needs_a_proven_gain():
    assert summarize(runs([5, 5, 5], [8, 8, 9]), [40, 100], [0, 1, 2])["epochs"] == 100
    assert summarize(runs([5, 5, 5], [5, 5, 5]), [40, 100], [0, 1, 2])["epochs"] == 40
    assert summarize(runs([5, 5, 5], [3, 9, 5]), [40, 100], [0, 1, 2])["epochs"] == 40  # better on average, but not reliably
    assert summarize(runs([8, 8, 8], [5, 5, 5]), [40, 100], [0, 1, 2])["epochs"] == 40


def test_one_seed_is_only_preliminary():
    s = summarize(runs([5], [9]), [40, 100], [0])
    assert s["epochs"] == 40 and not s["final"] and "PRELIMINARY" in as_text(s)


def test_threshold_separates_vehicles_from_false_alarms():
    fr = frames(10, conf=0.5)
    fr[0]["pred"].append([100, 600, 160, 630, 0.3])
    s = summarize({(c, 40, s): fr for c in TRAIN_CLIPS for s in (0, 1, 2)}, [40], [0, 1, 2])
    assert 0.3 < s["conf"] <= 0.5 and s["rows"][40]["f1"] == [1.0] * 3


def test_incomplete_seed_is_left_out():
    d = runs([5, 5], [5, 5])
    del d["C", 100, 1]
    assert complete_seeds(d, [40, 100], [0, 1]) == [0]


def test_saved_frames_get_the_view_of_their_own_frame(monkeypatch):
    for module in ("avd.crossval", "avd.distance"):  # the frames and their sizes are not in git
        monkeypatch.setattr(f"{module}.frame_size", lambda clip: (3840, 2160))
    n = len(load_json(GOLDEN)["C"])
    fr = with_views([{"gt": [], "pred": []}] * n, "C")
    assert fr[0]["view"].width == 1920 and fr[0]["view"].tilt > fr[-1]["view"].tilt  # the camera of clip C rises


def white_box(label: str, size=(640, 480)):
    """Image W x H with the box of a YOLO label line painted white, and the pixel box found back from the image."""
    w, h = size
    _, x, y, bw, bh = map(float, label.split())
    img = np.zeros((h, w, 3), np.uint8)
    img[round((y - bh / 2) * h):round((y + bh / 2) * h), round((x - bw / 2) * w):round((x + bw / 2) * w)] = 255
    return img


def bbox(img) -> list:
    ys, xs = np.nonzero(img[:, :, 0])
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]


def test_rotated_label_follows_the_rotated_image():
    line = "0 0.250000 0.300000 0.100000 0.050000"
    rot = cv2.rotate(white_box(line), cv2.ROTATE_90_CLOCKWISE)
    h, w = rot.shape[:2]
    _, x, y, bw, bh = map(float, rot90_labels(line).split())
    expected = [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]
    assert np.allclose(bbox(rot), expected, atol=1)


def test_rotated_fold_turns_every_other_tile_with_its_labels(tmp_path):
    names = [f"A_{i:05d}_0_0" for i in range(20)]
    for n in names:
        for kind in ("images", "labels"):
            (tmp_path / "all" / kind / "train").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path / "all" / "images" / "train" / f"{n}.jpg"), np.zeros((640, 480, 3), np.uint8))
        (tmp_path / "all" / "labels" / "train" / f"{n}.txt").write_text("0 0.2 0.3 0.1 0.05")
    assert make_fold(tmp_path / "all", tmp_path / "fold", "B", rotate=True) == 20
    turned = [n for n in names if rotated(n)]
    assert 0 < len(turned) < len(names)
    for n in names:
        img = cv2.imread(str(tmp_path / "fold" / "images" / "train" / f"{n}.jpg"))
        label = (tmp_path / "fold" / "labels" / "train" / f"{n}.txt").read_text()
        assert img.shape[:2] == ((480, 640) if n in turned else (640, 480))
        assert label == (rot90_labels("0 0.2 0.3 0.1 0.05") if n in turned else "0 0.2 0.3 0.1 0.05")


def test_base_variant_keeps_the_names_of_step_2():
    assert VARIANTS["base"] == {"tiles": "yolo_all", "rotate": False, "args": {}}
    assert run_name("A", 40, 0) == run_name("A", 40, 0, "base") == "noA_e40_s0"
    assert run_name("A", 40, 0, "all") == "all_noA_e40_s0"


def variant_runs(counts: dict) -> dict:
    """counts: {variant: vehicles found per seed}"""
    return {(v, c, s): frames(n) for v, per_seed in counts.items() for s, n in enumerate(per_seed) for c in TRAIN_CLIPS}


def test_best_variant_is_chosen_only_with_a_proven_gain():
    s = summarize_variants(variant_runs({"base": [3, 3, 3], "all": [8, 8, 9], "rot": [4]}), [0, 1, 2])
    assert s["order"][0] == "all" and s["against_base"]["proven"] and "CHOICE" in variants_text(s)
    s = summarize_variants(variant_runs({"base": [5, 5, 5], "all": [3, 9, 5]}), [0, 1, 2])
    assert s["best"] == "all" and not s["against_base"]["proven"] and "NOT proven" in variants_text(s)
    s = summarize_variants(variant_runs({"base": [8, 8, 8], "aug": [5]}), [0, 1, 2])
    assert s["best"] == "base" and s["against_base"] is None and "BEST: base" in variants_text(s)


def test_variant_with_a_missing_clip_is_left_out():
    d = variant_runs({"base": [5], "rot": [5]})
    del d["rot", "C", 0]
    assert list(summarize_variants(d, [0])["rows"]) == ["base"]
