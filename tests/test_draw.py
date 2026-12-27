import numpy as np
import pytest

from avd.draw import BLACK, FALSE_ALARM, HIT, LEGEND_H, MISS, add_legend, compare, draw_boxes, draw_missed, frame_number, in_a_row, pick_evenly, side_by_side, video_size

GT = [[20, 20, 40, 32, 1.0, 0], [100, 60, 120, 72, 1.0, 0]]  # the second one is missed
PRED = [[21, 20, 41, 32, 0.9], [60, 100, 80, 112, 0.8]]  # the second one is a false alarm


def canvas():
    return np.full((150, 200, 3), 90, np.uint8)


def has(img, colour) -> bool:
    return bool((img == colour).all(axis=2).any())


def test_inputs_are_not_modified():
    img, gt, pred = canvas(), np.array(GT), np.array(PRED)
    draw_boxes(img, pred, [HIT, HIT], 2)
    draw_missed(img, gt)
    add_legend(img, [("hit", HIT), ("missed", MISS)])
    compare(img, gt, pred)
    assert (img == canvas()).all() and (gt == GT).all() and (pred == PRED).all()


@pytest.mark.parametrize("thickness", [1, 2])
def test_lines_leave_the_vehicle_visible(thickness):
    for out in (draw_boxes(canvas(), GT[:1], [HIT], thickness), draw_missed(canvas(), GT[:1], thickness)):
        assert (out[21:32, 21:40] == 90).all()
        assert not (out == 90).all()


def test_box_at_the_frame_edge_keeps_all_sides():
    out = draw_boxes(canvas(), [[0, 0, 200, 150]], [HIT], 1)
    for side in (out[0], out[-1], out[:, 0], out[:, -1]):
        assert (side == HIT).all()


def test_compare_counts_and_colours():
    out, n = compare(canvas(), GT, PRED)
    assert n == {"hits": 1, "false_alarms": 1, "misses": 1}
    assert has(out[10:45, 10:55], HIT) and has(out[90:125, 50:95], FALSE_ALARM)
    missed = out[50:85, 90:135]
    assert has(missed, MISS) and has(missed, BLACK) and not has(missed, HIT)


def test_compare_follows_the_iou_threshold():
    shifted = [[30, 20, 50, 32, 0.9]]  # IoU 1/3
    assert compare(canvas(), GT[:1], shifted)[1] == {"hits": 0, "false_alarms": 1, "misses": 1}
    assert compare(canvas(), GT[:1], shifted, iou_thr=0.3)[1] == {"hits": 1, "false_alarms": 0, "misses": 0}


def test_compare_with_nothing_to_draw():
    out, n = compare(canvas(), [], [])
    assert n == {"hits": 0, "false_alarms": 0, "misses": 0} and (out == canvas()).all()
    assert compare(canvas(), GT, [])[1] == {"hits": 0, "false_alarms": 0, "misses": 2}
    assert compare(canvas(), [], PRED)[1] == {"hits": 0, "false_alarms": 2, "misses": 0}


def test_ground_truth_and_predictions_stand_side_by_side():
    out, n = side_by_side(canvas(), GT, PRED)
    assert n == {"hits": 1, "false_alarms": 1, "misses": 1} and out.shape == (150 + LEGEND_H, 2 * 200 + 8, 3)
    left, right = out[:150, :200], out[:150, 208:]
    assert has(left[10:45, 10:55], MISS) and has(left[50:85, 90:135], MISS)  # both vehicles of the reference, found or not
    assert not has(left, HIT) and not has(left, FALSE_ALARM)
    assert has(right[10:45, 10:55], HIT) and has(right[90:125, 50:95], FALSE_ALARM) and has(right[50:85, 90:135], MISS)


def test_pictures_in_a_row_share_a_height_and_keep_their_shape():
    a, b = np.full((200, 100, 3), 10, np.uint8), np.full((400, 400, 3), 20, np.uint8)
    out = in_a_row([a, b], 612)
    assert out.shape[1] == 612 and out.shape[0] == pytest.approx(400, abs=2)  # 100:200 and 400:400 at one height h are h/2 + h + 12 wide
    assert (out[5, 5] == 10).all() and (out[5, -5] == 20).all()


def test_legend_goes_below_the_picture():
    out = add_legend(canvas(), [("hit", HIT)])
    assert out.shape == (150 + LEGEND_H, 200, 3)
    assert (out[:150] == canvas()).all() and has(out[150:], HIT)


def test_pick_evenly():
    for total in range(2, 40):
        for n in range(2, total + 1):
            got = pick_evenly(list(range(total)), n)
            steps = np.diff(got)
            assert len(got) == len(set(got)) == n and (got[0], got[-1]) == (0, total - 1)
            assert steps.max() - steps.min() <= 1
    assert pick_evenly(["a", "b"], 5) == ["a", "b"]
    with pytest.raises(ValueError):
        pick_evenly(["a", "b"], 1)


@pytest.mark.parametrize("size", [(2160, 3840), (3840, 2160), (1920, 1080)])
def test_video_size_is_even_and_keeps_the_shape(size):
    w, h = video_size(*size, 1280)
    assert w % 2 == h % 2 == 0 and max(w, h + LEGEND_H) == 1280
    assert abs(w / h - size[0] / size[1]) < 0.01


def test_frame_number_is_the_nearest_frame():
    # 0000k.jpg shows second k - 0.5 at 1 fps
    assert [frame_number(t, 1.0, 31) for t in (0.0, 0.9, 1.1, 14.5, 99.0)] == [1, 1, 2, 15, 31]
