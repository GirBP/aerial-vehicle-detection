import numpy as np
import pytest

from avd.boxes import covered, iou, iou_matrix, merge


def test_iou_known_values():
    a, b = [0, 0, 10, 10], [5, 0, 15, 10]  # overlap 50, union 150
    assert iou(a, b) == pytest.approx(1 / 3)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, [20, 20, 30, 30]) == 0.0
    assert iou(a, [10, 0, 20, 10]) == 0.0  # touching edges do not overlap


def test_iou_matrix_agrees_with_iou_and_handles_empty():
    rng = np.random.default_rng(0)
    xy, wh = rng.uniform(0, 50, (6, 2)), rng.uniform(5, 40, (6, 2))
    boxes = np.hstack([xy, xy + wh])
    m = iou_matrix(boxes[:2], boxes)
    assert m.shape == (2, 6)
    for i in range(2):
        for j in range(6):
            assert m[i, j] == pytest.approx(iou(boxes[i], boxes[j]), abs=1e-6)
    assert iou_matrix(np.zeros((0, 4)), boxes).shape == (0, 6)


def test_merge_keeps_the_larger_of_duplicates_and_drops_fragments():
    whole, fragment, other = [0, 0, 40, 20], [2, 2, 14, 18], [100, 100, 120, 110]
    assert covered(fragment, whole) == pytest.approx(1.0)
    assert merge([fragment, other, whole]) == [whole, other]
