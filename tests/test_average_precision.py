"""AP@0.5: predictions sorted by score over all frames, matched one to one inside a frame, precision interpolated at 101 recall levels."""
import numpy as np
import pytest

from avd.distance import VEHICLE_M, View, distances, focal_px
from avd.metrics import MIN_SCORE, average_precision, evaluate, matched, threshold_table

VIEW = View(1920, 1920, 90.0)  # camera straight down: a vehicle is seen as its length x width


def at(dist: float, x: float = 100, y: float = 100) -> list:
    """Box of a car seen from above at `dist` metres."""
    length, width = (focal_px(VIEW) * m / dist for m in VEHICLE_M[:2])
    return [x, y, x + length, y + width]


def frame(gt=(), pred=()) -> dict:
    return {"gt": [list(g) for g in gt], "pred": [[*b, s] for b, s in pred], "view": VIEW}


CAR, EMPTY_ROAD = at(100), at(100, 900, 900)


def test_false_alarm_above_the_only_hit_halves_ap():
    assert average_precision([frame([CAR], [(EMPTY_ROAD, 0.8), (CAR, 0.6)])]) == pytest.approx(0.50)


def test_hit_at_099_is_ranked_first():
    assert average_precision([frame([CAR], [(EMPTY_ROAD, 0.8), (CAR, 0.99)])]) == pytest.approx(1.0)
    # both lie above the old threshold grid, which ended at 0.94 and could not tell them apart
    assert average_precision([frame([CAR], [(EMPTY_ROAD, 0.99), (CAR, 0.96)])]) == pytest.approx(0.50)


def test_scores_between_two_steps_of_a_threshold_grid_still_count():
    assert average_precision([frame([CAR], [(EMPTY_ROAD, 0.6012), (CAR, 0.6011)])]) == pytest.approx(0.50)


def test_predictions_are_sorted_over_all_frames():
    frames = [frame([CAR], [(CAR, 0.3)]), frame([CAR], [(EMPTY_ROAD, 0.9), (CAR, 0.6)])]
    # order: false alarm 0.9, hit 0.6, hit 0.3 -> precision 1/2 at recall 1/2 and 2/3 at recall 1, interpolated 2/3 everywhere
    assert average_precision(frames) == pytest.approx(2 / 3)
    assert average_precision(frames[::-1]) == pytest.approx(2 / 3)


def test_interpolation_uses_101_recall_levels():
    # one of three vehicles is found: recall 1/3 covers the levels 0.00 ... 0.33, that is 34 of 101
    cars = [at(100, x) for x in (100, 400, 700)]
    assert average_precision([frame(cars, [(cars[0], 0.9)])]) == pytest.approx(34 / 101)


def test_second_box_on_one_vehicle_is_a_false_alarm():
    other = at(100, 500, 500)
    twice = [frame([CAR, other], [(CAR, 0.9), (CAR, 0.8), (other, 0.7)])]
    # precision 1 at recall 1/2 (levels 0.00 ... 0.50) and 2/3 at recall 1
    assert average_precision(twice) == pytest.approx((51 + 50 * 2 / 3) / 101)


def test_equal_scores_form_one_step_whatever_their_order():
    a = [frame([CAR], [(EMPTY_ROAD, 0.5), (CAR, 0.5)])]
    b = [frame([CAR], [(CAR, 0.5), (EMPTY_ROAD, 0.5)])]
    split = [frame([], [(EMPTY_ROAD, 0.5)]), frame([CAR], [(CAR, 0.5)])]
    assert average_precision(a) == average_precision(b) == average_precision(split) == average_precision(split[::-1]) == pytest.approx(0.5)


def test_iou_of_exactly_half_is_a_hit():
    wide = [100, 100, 158, 123]
    half = [100, 100, 129, 123]  # half of the box: IoU = 0.5
    assert average_precision([frame([wide], [(half, 0.9)])]) == pytest.approx(1.0)
    assert average_precision([frame([wide], [([100, 100, 128.9, 123], 0.9)])]) == 0.0


def test_match_never_crosses_frames():
    assert average_precision([frame([CAR], []), frame([], [(CAR, 0.9)])]) == 0.0


def test_empty_frames_and_missing_ground_truth():
    assert average_precision([frame()]) is None  # nothing to find: AP is undefined, not zero
    assert average_precision([frame([], [(CAR, 0.9)])]) is None
    assert average_precision([]) is None
    assert average_precision([frame([CAR], [])]) == 0.0
    assert average_precision([frame(), frame([CAR], [(CAR, 0.9)]), frame()]) == pytest.approx(1.0)
    assert average_precision([frame([], [(EMPTY_ROAD, 0.9)]), frame([CAR], [(CAR, 0.6)])]) == pytest.approx(0.5)  # an alarm on an empty frame counts


def test_bands_are_half_open_and_what_lies_beyond_is_ignored(monkeypatch):
    """Exact limits: here the left side of a box stands for its distance in metres."""
    monkeypatch.setattr("avd.distance.distances", lambda boxes, view: np.array([b[0] for b in boxes]))
    box = lambda dist, y=0: [dist, y, dist + 50, y + 20]
    limits = [0.0, 199.999, 200.0, 399.999, 400.0]
    assert matched([frame([box(d)]) for d in limits]).n_gt.tolist() == [2, 2]  # [0, 200) and [200, 400); 400 m itself is outside
    alarms = matched([frame([], [(box(d), 0.9)]) for d in limits])
    assert alarms.band.tolist() == [0, 0, 1, 1, -1] and not alarms.hit.any()
    assert average_precision([frame([box(100), box(400, 500)], [(box(400, 500), 0.9), (box(100), 0.5)])]) == 1.0  # a pair at 400 m is neither hit nor alarm
    assert average_precision([frame([box(100)], [(box(400, 500), 0.9), (box(100), 0.5)])]) == 1.0  # nor is a lone box at 400 m
    assert average_precision([frame([box(100)], [(box(399.999, 500), 0.9), (box(100), 0.5)])]) == 0.5
    assert average_precision([frame([box(400)], [(box(400), 0.9)])]) is None


def test_hit_belongs_to_the_band_of_the_vehicle_and_alarm_to_its_own():
    car = at(180)  # near the edge of the frame the camera looks at an angle, so the estimate is larger: 204.7 m
    box = [car[0] - 1, car[1] - 1, car[2] + 1, car[3] + 1]  # a slightly larger box looks closer than 200 m
    assert distances([box], VIEW)[0] < 200 < distances([car], VIEW)[0]
    t = matched([frame([car], [(box, 0.9), (at(300, 900, 900), 0.8)])])
    assert t.hit.tolist() == [True, False] and t.band.tolist() == [1, 1]


def test_scores_below_the_minimum_are_never_used():
    assert average_precision([frame([CAR], [(CAR, MIN_SCORE / 2)])]) == 0.0
    assert average_precision([frame([CAR], [(CAR, MIN_SCORE)])]) == pytest.approx(1.0)


def random_frames(seed: int, n: int = 12) -> list:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        gt = [at(rng.uniform(60, 480), *rng.uniform(0, 1700, 2)) for _ in range(rng.integers(0, 9))]
        pred = [([v + d for v, d in zip(g, np.tile(rng.normal(0, 2, 2), 2))], round(float(rng.uniform(0.01, 1)), 2)) for g in gt if rng.random() < 0.7]
        pred += [(at(rng.uniform(60, 480), *rng.uniform(0, 1700, 2)), round(float(rng.uniform(0.01, 1)), 2)) for _ in range(rng.integers(0, 6))]
        out.append(frame(gt, pred))
    return out


@pytest.mark.parametrize("seed", range(4))
def test_threshold_table_agrees_with_evaluate(seed):
    """The table is computed from one matching; evaluate() matches anew at every threshold. The counts must be the same."""
    frames = random_frames(seed)
    thresholds = [0.01, 0.2, 0.5, 0.77, 0.99]
    table = threshold_table(matched(frames), thresholds)
    for i, t in enumerate(thresholds):
        r = evaluate(frames, 1.0, t)
        for b, name in enumerate(("0-200m", "200-400m")):
            assert (table.tp[i, b], table.fp[i, b], table.fn[i, b]) == (r[name]["tp"], r[name]["fp"], r[name]["fn"])


@pytest.mark.parametrize("seed", range(4))
def test_ap_agrees_with_a_plain_reference(seed):
    """The definition written out step by step, without shared code except the matching."""
    frames = random_frames(seed)
    t = matched(frames)
    use = t.band >= 0
    score, hit, n = t.score[use], t.hit[use], int(t.n_gt.sum())
    points = [(float((hit & (score >= s)).sum() / n), float((hit & (score >= s)).sum() / (score >= s).sum())) for s in sorted(set(score))]
    reference = np.mean([max((p for r, p in points if r >= level - 1e-12), default=0.0) for level in np.linspace(0, 1, 101)])
    assert average_precision(frames) == pytest.approx(float(reference))
