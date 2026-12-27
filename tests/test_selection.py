import pytest

from avd.common import TRAIN_CLIPS
from avd.distance import View, bands_of
from avd.selection import THRESHOLDS, choose, report, score

VIEW = View(1920, 1920, 90.0)
NEAR = [900, 900, 958, 923]  # about 100 m
FAR = [900, 600, 919, 608]  # about 300 m
assert bands_of([NEAR, FAR], VIEW) == [0, 1]


def shift(b, dx, dy=0):
    return [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy]


def frames(near=(), far=(), near_alarms=(), far_alarms=(), n_near=4, n_far=4) -> list:
    """One frame: `near` and `far` are the scores of the vehicles that are found, the alarms are scores of boxes on empty road."""
    gt = [shift(NEAR, 80 * i) for i in range(n_near)] + [shift(FAR, 40 * i) for i in range(n_far)]
    pred = [[*shift(NEAR, 80 * i), s] for i, s in enumerate(near)] + [[*shift(FAR, 40 * i), s] for i, s in enumerate(far)]
    pred += [[*shift(NEAR, 80 * i, 60), s] for i, s in enumerate(near_alarms)] + [[*shift(FAR, 40 * i, -60), s] for i, s in enumerate(far_alarms)]
    return [{"gt": gt, "pred": pred, "view": VIEW}]


def seed(**k) -> dict:
    return {c: frames(**k) for c in TRAIN_CLIPS}


def test_threshold_maximises_the_mean_of_the_two_band_f1():
    """The near band alone would take 0.90 (four sure hits, many alarms at 0.50); the far vehicles are found only at 0.50."""
    s = score({0: seed(near=[0.9] * 4, far=[0.5] * 4, near_alarms=[0.5] * 4)})
    # at 0.50: near F1 = 8/12, far F1 = 1 -> 0.833; at 0.90: near 1, far 0 -> 0.5
    assert s["conf"] == 0.5 and s["mean_band_f1"] == pytest.approx((8 / 12 + 1) / 2)


def test_counts_are_summed_over_clips_before_f1():
    d = {c: frames(near=[0.9] * 4, far=[0.9] * 4) for c in TRAIN_CLIPS}
    d["D"] = frames(near=[], far=[], near_alarms=[0.9] * 4, n_near=0, n_far=0)
    # near: TP 12, FP 4, FN 0 over the four clips -> 24/28; a mean of per-clip F1 would give another number
    assert score({0: d})["mean_band_f1"] == pytest.approx((24 / 28 + 1) / 2)


def test_of_equal_thresholds_the_highest_is_taken():
    assert score({0: seed(near=[0.73] * 4, far=[0.73] * 4)})["conf"] == 0.73


def test_seeds_are_averaged():
    s = score({0: seed(near=[0.9] * 4, far=[0.9] * 4), 1: seed(near=[0.3] * 4, far=[0.3] * 4)})
    assert s["conf"] == 0.3 and s["mean_band_f1"] == pytest.approx(1.0) and s["seeds"] == [0, 1]


def test_more_complex_candidate_needs_a_better_score():
    same = seed(near=[0.9] * 4, far=[0.9] * 2)
    r = choose({"kd": {0: same}, "control": {0: same}})
    assert r["winner"] == "control"
    r = choose({"control": {0: same}, "kd": {0: seed(near=[0.6] * 4, far=[0.6] * 3)}})
    assert r["winner"] == "kd" and r["conf"] == 0.6 and r["common_conf"] == 0.9
    assert r["at_common_threshold"]["kd"]["bands"]["0-200m"]["tp"] == 0  # at the threshold of the control kd finds nothing here
    assert r["at_own_threshold"]["kd"]["bands"]["200-400m"]["detection_rate"] == pytest.approx(3 / 4)


def test_report_gives_counts_per_clip_and_undefined_values_as_none():
    d = seed(near=[0.9] * 4, far=[0.9] * 4)
    d["D"] = frames(near=[0.9] * 4, n_far=0)
    r = report({0: d}, 0.5)
    assert r["clips"]["D"]["bands"]["200-400m"] == {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "detection_rate": None, "precision": None, "f1": 0.0}
    assert r["bands"]["0-200m"]["gt"] == 16 and r["bands"]["200-400m"]["gt"] == 12 and r["ap"][0] == 1.0


def test_incomplete_or_unequal_input_is_refused():
    full = seed(near=[0.9])
    with pytest.raises(ValueError, match="held-out clips"):
        score({0: {c: full[c] for c in "ABC"}})
    with pytest.raises(ValueError, match="held-out clips"):
        score({0: {**full, "eval": full["A"]}})  # a control clip can never enter the choice
    with pytest.raises(ValueError, match="different seeds"):
        choose({"control": {0: full}, "kd": {0: full, 1: full}})
    with pytest.raises(ValueError, match="candidates"):
        choose({"g1": {0: full}})
    with pytest.raises(ValueError, match="no seed"):
        score({})


def test_grid_is_fixed():
    assert THRESHOLDS[0] == 0.01 and THRESHOLDS[-1] == 0.99 and len(THRESHOLDS) == 99
