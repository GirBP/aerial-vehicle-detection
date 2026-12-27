import copy

import cv2
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from avd.distance import View
from avd.metrics import evaluate
from avd.tracks import confirmed, coverage, dense_frames, dense_indices, give_ids, locate, thumb, video_frames, without_doubles
from build_tracks import differences, track_clip

VIEW = View(1920, 1920, 90.0)  # camera straight down
NEAR = [100, 100, 158, 123]  # about 100 m away in VIEW
FAR = [900, 600, 919, 608]  # about 300 m


def scene(seed, shape=(108, 192)):
    """A smooth random picture: neighbouring pixels are alike, as in a photo."""
    small = np.random.default_rng(seed).integers(0, 256, (9, 16), dtype=np.uint8)
    return cv2.resize(small, shape[::-1], interpolation=cv2.INTER_LINEAR)


def row(box, tid, conf=0.9):
    return [*box, conf, 2, tid]


@pytest.fixture(scope="module")
def video():
    return [thumb(scene(s)) for s in range(40)]


def jpeg(img):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_COLOR)


def test_thumb_is_small_grey_and_keeps_the_shape():
    t = thumb(np.zeros((2160, 3840, 3), np.uint8))
    assert t.shape == (54, 96) and t.dtype == np.float32
    assert thumb(np.zeros((3840, 2160, 3), np.uint8)).shape == (96, 54)


def test_locate_finds_shifted_frames_after_jpeg(video):
    assert locate([thumb(jpeg(scene(s))) for s in (4, 14, 24, 34)], video) == [4, 14, 24, 34]


def test_locate_refuses_foreign_unordered_and_repeated_frames(video):
    with pytest.raises(ValueError, match="not in the video"):
        locate([video[4], thumb(scene(1000))], video)
    with pytest.raises(ValueError, match="out of order"):
        locate([video[14], video[4]], video)
    with pytest.raises(ValueError, match="out of order"):
        locate([video[4], video[4]], video)
    with pytest.raises(ValueError, match="shape"):
        locate([video[4].T], video)


def test_dense_indices_contain_reviewed_frames():
    located = [14, 44, 74]
    index = dense_indices(located, 90, 3)
    assert index == list(range(2, 90, 3)) and set(located) <= set(index)


def test_dense_indices_refuse_what_cannot_be_uniform():
    with pytest.raises(ValueError, match="residues"):
        dense_indices([14, 45], 90, 3)
    with pytest.raises(ValueError, match="beyond"):
        dense_indices([14, 44], 40, 3)
    with pytest.raises(ValueError):
        dense_indices([], 90, 3)


def test_dense_indices_refuse_a_wrong_neighbour():
    """The true place is 44; 47 has the same residue, so the labels would go to a frame 0.1 s away without a word."""
    with pytest.raises(ValueError, match="evenly"):
        dense_indices([14, 47, 74], 90, 3)
    assert dense_indices([11, 35, 59, 82], 90, 1) == list(range(90))  # 23.976 fps: a gap of 23 among those of 24 is correct


def test_without_doubles_keeps_the_strongest_box_per_vehicle():
    twin = [v + 1 for v in NEAR]
    assert without_doubles([NEAR, FAR, twin], [0.6, 0.3, 0.9]) == [1, 2]
    assert without_doubles([NEAR, [158, 100, 216, 123]], [0.6, 0.9]) == [0, 1]  # neighbours in a row stay
    assert without_doubles([], []) == []


class FakeTeacher:
    """Runs the callbacks as Ultralytics does. Its tracker numbers boxes over 0.25 by their x and hides the rest."""

    def __init__(self, found):
        self.found, self.callbacks, self.results = iter(found), [], None

    def add_callback(self, event, func):
        assert event == "on_predict_postprocess_end"
        self.callbacks.append(func)

    def track(self, img, **settings):
        assert not settings.get("agnostic_nms")  # it drops a vehicle whose best of all 80 classes is not a vehicle class
        self.results = [Results(img, "", {2: "car", 7: "truck"}, boxes=torch.tensor(next(self.found), dtype=torch.float32).reshape(-1, 6))]
        for f in self.callbacks:
            f(self)
        d = self.results[0].boxes.data
        strong = d[d[:, 4] > 0.25]
        if len(strong):
            self.results[0].update(boxes=torch.cat([strong[:, :4], strong[:, :1] // 100, strong[:, 4:]], dim=1))
        return self.results


def test_track_clip_gives_one_track_per_vehicle_and_counts_what_is_left_out(tmp_path):
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (192, 144))
    for _ in range(3):
        w.write(np.zeros((144, 192, 3), np.uint8))
    w.release()
    car, truck, weak = [*NEAR, 0.9, 2], [101, 100, 159, 123, 0.6, 7], [10, 10, 29, 18, 0.15, 2]
    tracks, left_out = track_clip(FakeTeacher([[car, truck, weak], [weak], []]), path, [0, 1, 2], 1920, "cpu")
    assert tracks == {0: [[*NEAR, 0.9, 2, 1]], 1: [], 2: []}
    assert left_out == {"doubles": 1, "without a number": 2}


def test_video_frames_keeps_native_indices(tmp_path):
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for k in range(12):
        w.write(np.full((48, 64, 3), 20 * k, np.uint8))
    w.release()
    got = {i: img.mean() for i, img in video_frames(path, [2, 5, 11])}
    assert list(got) == [2, 5, 11] and all(abs(v - 20 * i) < 6 for i, v in got.items())
    assert [i for i, _ in video_frames(path)] == list(range(12))
    with pytest.raises(ValueError, match="ended"):
        list(video_frames(path, [5, 12]))
    with pytest.raises(FileNotFoundError):
        list(video_frames(tmp_path / "none.mp4"))


def test_give_ids_is_one_to_one_and_leaves_input_untouched():
    shifted = [v + 2 for v in NEAR]
    labels = {"00001.jpg": [[*NEAR, 1.0, 0], [*shifted, 1.0, 0], [*FAR, 1.0, 0, 55]], "00002.jpg": [[*FAR, 1.0, 0]], "00003.jpg": []}
    tracks = {14: [row(NEAR, 7)], 44: [row(NEAR, 7)], 74: [row(FAR, 9)]}
    before = copy.deepcopy((labels, tracks))
    out = give_ids(labels, {"00001.jpg": 14, "00002.jpg": 44, "00003.jpg": 74}, tracks)
    assert (labels, tracks) == before
    assert all(len(r) == 7 for rows in out.values() for r in rows)
    first, second, third = (r[6] for r in out["00001.jpg"])
    assert first == 7  # the one teacher box goes to the closest reviewed box only
    lonely = [second, third, out["00002.jpg"][0][6]]
    assert all(i < 0 for i in lonely) and len(set(lonely)) == 3
    assert confirmed(out) == {7}  # track 9 lies on no reviewed box
    with pytest.raises(KeyError):
        give_ids(labels, {"00001.jpg": 14, "00002.jpg": 44, "00003.jpg": 75}, tracks)


def test_track_zero_is_a_track():
    out = give_ids({"00001.jpg": [[*NEAR, 1.0, 0]]}, {"00001.jpg": 0}, {0: [row(NEAR, 0)]})
    assert confirmed(out) == {0}


def test_coverage_counts_reviewed_boxes_per_band():
    ids = {"00001.jpg": [row(NEAR, 7), row(FAR, -1)], "00002.jpg": [row(FAR, 8)]}
    c = coverage(ids, dict.fromkeys(ids, VIEW))
    assert c["0-200m"] == {"reviewed_boxes": 1, "with_track": 1, "coverage": 1.0}
    assert c["200-400m"] == {"reviewed_boxes": 2, "with_track": 1, "coverage": 0.5}


def test_delay_in_the_second_band_starts_at_its_entry():
    """Far for samples 0-3 and found at 2, near from sample 4 and found at 7: 0.2 s and 0.3 s, not 0.7 s."""
    index = list(range(2, 32, 3))
    box = {i: FAR if k < 4 else NEAR for k, i in enumerate(index)}
    preds = {i: ([[*box[i], 0.9]] if k in (2, 3) or k >= 7 else [], 1.0) for k, i in enumerate(index)}
    r = evaluate(dense_frames({i: [row(box[i], 5)] for i in index}, {5}, preds, dict.fromkeys(index, VIEW)), fps=10.0, conf_thr=0.5)
    assert (r["200-400m"]["ttfd_mean_s"], r["0-200m"]["ttfd_mean_s"]) == (pytest.approx(0.2), pytest.approx(0.3))


def test_time_to_first_detection_on_dense_frames():
    """Teacher boxes are in native pixels, twice the working size. Track 1 appears at sample 2 and is found from sample 5 on."""
    native = lambda b: [2 * v for v in b]
    index = list(range(1, 25, 3))  # 8 samples
    tracks = {i: ([row(native(NEAR), 1)] if k >= 2 else []) + [row(native(FAR), 2), row(native([500, 500, 558, 523]), 3)]
              for k, i in enumerate(index)}
    preds = {i: ([[*NEAR, 0.9]] if k >= 5 else [[*NEAR, 0.1]], 0.5) for k, i in enumerate(index)}
    shuffled = {i: tracks[i] for i in reversed(index)}  # the order of time comes from the indices, not from the dict
    frames = dense_frames(shuffled, {1, 2}, preds, dict.fromkeys(index, VIEW))
    assert frames[2]["gt"][0] == [*NEAR, 1]
    r = evaluate(frames, fps=10.0, conf_thr=0.5)
    near, far = r["0-200m"], r["200-400m"]
    assert near["ttfd_mean_s"] == near["ttfd_median_s"] == pytest.approx(0.3)
    assert (near["tracks"], near["tracks_never_detected"]) == (1, 0)  # track 3 is not confirmed and does not count
    assert (far["tracks"], far["tracks_never_detected"], far["ttfd_mean_s"]) == (1, 1, None)


def test_a_repeated_run_is_compared_by_content():
    old = {"native_fps": 30.0, "fps": 10.0, "step": 3, "index": [0, 3], "reviewed": {"00001.jpg": 0}, "tracks": {"0": [row(NEAR, 1)], "3": [row(NEAR, 1)]},
           "source": {"video_sha256": "v", "imgsz": 1920, "device": "mps", "versions": {"lap": "0.5.14"}}}
    new = copy.deepcopy(old)
    new["source"] |= {"device": "cuda", "versions": {"lap": "0.5.12"}}
    assert differences(old, new) == []  # another machine is fine as long as the tracks are the same
    new["tracks"]["3"] = [row(NEAR, 2)]  # the same box under another number is another track
    new["source"]["imgsz"] = 1280
    assert differences(old, new) == ["source: imgsz differs", "1 of 2 frames have other boxes or numbers, the first one is 3"]


def test_tracks_need_the_published_teacher_and_are_never_replaced(tmp_path, monkeypatch):
    import build_tracks
    monkeypatch.setattr(build_tracks, "TRACKS", tmp_path)
    monkeypatch.setattr(build_tracks, "track_clip", lambda *a: pytest.fail("the tracker was started"))
    (tmp_path / "yolo26x.pt").write_bytes(b"something else")
    for weights in ("yolo26x.pt", "absent.pt"):
        with pytest.raises(SystemExit, match="is not the published yolo26x.pt"):
            build_tracks.main(["--clip", "A", "--weights", str(tmp_path / weights)])
    with pytest.raises(SystemExit, match="nothing to compare"):
        build_tracks.main(["--clip", "A", "--check"])
    (tmp_path / "A.json").write_text("{}")
    with pytest.raises(SystemExit, match="exists"):
        build_tracks.main(["--clip", "A"])
    assert (tmp_path / "A.json").read_text() == "{}"


def test_real_assignment_package_is_the_pinned_one():
    from importlib.metadata import version
    from pathlib import Path

    import lap
    pinned = [r for r in (Path(__file__).resolve().parent.parent / "requirements.txt").read_text().splitlines() if r.startswith("lap==")]
    assert pinned == [f"lap=={version('lap')}"]
    cost = np.array([[0.1, 0.9], [0.2, 0.3], [0.8, 0.9]])
    _, x, y = lap.lapjv(cost, extend_cost=True, cost_limit=0.5)
    assert x.tolist() == [0, 1, -1] and y.tolist() == [0, 1]
