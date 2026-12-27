"""avd.errors: the kinds of misses and false alarms must add up to the counts of metrics.evaluate."""
import pytest

from avd.common import BAND_NAMES
from avd.distance import View, distances
from avd.errors import FALSE_KINDS, FOUND, MISS_KINDS, best_possible_iou, explain
from avd.metrics import evaluate

VIEW = View(1920, 1080, 90.0)  # straight down: a 40 px car is at about 146 m, a 20 px car at about 290 m


def car(x, y, long=40):
    return [x, y, x + long, y + long * 0.4]


def frame(gt, pred):
    return {"gt": gt, "pred": pred, "view": VIEW}


def kinds(fr, conf=0.3):
    vehicles, false = explain(fr, conf)
    return [v["kind"] for v in vehicles], [f["kind"] for f in false]


def test_a_vehicle_is_found_when_a_box_above_the_threshold_matches_it():
    assert kinds(frame([car(100, 100)], [[*car(101, 100), 0.9]])) == ([FOUND], [])


def test_a_matching_box_under_the_threshold_is_a_miss_of_its_own_kind():
    assert kinds(frame([car(100, 100)], [[*car(101, 100), 0.2]])) == ([MISS_KINDS[0]], [])


def test_a_loose_box_is_both_an_inexact_miss_and_a_false_alarm_on_the_vehicle():
    assert kinds(frame([car(100, 100)], [[*car(120, 100), 0.9]])) == ([MISS_KINDS[1]], [FALSE_KINDS[0]])


def test_without_any_box_the_vehicle_got_nothing_and_a_far_box_is_background():
    assert kinds(frame([car(100, 100)], [[*car(900, 700), 0.9]])) == ([MISS_KINDS[2]], [FALSE_KINDS[1]])


def test_boxes_under_the_lowest_score_of_the_measurement_do_not_exist():
    assert kinds(frame([car(100, 100)], [[*car(101, 100), 0.001]])) == ([MISS_KINDS[2]], [])


def test_vehicles_and_boxes_beyond_the_bands_are_left_out():
    tiny = car(100, 100, 8)
    assert distances([tiny], VIEW)[0] > 400
    assert explain(frame([tiny], [[*car(900, 700, 8), 0.9]]), 0.3) == ([], [])


def test_the_band_distance_and_size_of_a_vehicle_are_reported():
    (v,), _ = explain(frame([car(100, 100, 20)], []), 0.3)
    assert BAND_NAMES[v["band"]] == "200-400m" and v["long_side"] == 20 and 200 <= v["distance"] < 400


def test_the_kinds_add_up_to_the_counts_of_the_measurement():
    fr = frame([car(100, 100), car(300, 100), car(500, 100, 20), car(700, 100), car(100, 400, 8)],
               [[*car(101, 100), 0.9], [*car(103, 100), 0.8], [*car(300, 100), 0.2], [*car(520, 104, 20), 0.5], [*car(900, 700), 0.6], [*car(100, 400, 8), 0.9]])
    vehicles, false = explain(fr, 0.3)
    counted = evaluate([fr], None, 0.3)
    for b, name in enumerate(BAND_NAMES):
        mine = [v["kind"] for v in vehicles if v["band"] == b]
        assert (mine.count(FOUND), len(mine) - mine.count(FOUND), sum(f["band"] == b for f in false)) == (counted[name]["tp"], counted[name]["fn"], counted[name]["fp"])


def test_a_box_limit_caps_the_iou_only_for_vehicles_larger_than_it():
    assert best_possible_iou(40, 16, 96) == 1
    assert best_possible_iou(192, 96, 96) == pytest.approx(0.5)
    assert best_possible_iou(200, 200, 96) == pytest.approx(0.2304)
