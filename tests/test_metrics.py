import math

from avd.distance import HFOV_DEG, VEHICLE_M, View
from avd.metrics import evaluate as evaluate_views

VIEW = View(1920, 1920, 90.0)  # camera straight down: a vehicle is seen as its length x width
F_PX = (1920 / 2) / math.tan(math.radians(HFOV_DEG) / 2)


def evaluate(frames, *a, **k):
    return evaluate_views([{**f, "view": VIEW} for f in frames], *a, **k)


def box_at(dist_m, x=100, y=100, tid=None):
    """Box of a car seen from above at `dist_m`, lying along the x axis."""
    length, width = (F_PX * m / dist_m for m in VEHICLE_M[:2])
    b = [x, y, x + length, y + width]
    return b + [tid] if tid is not None else b


def test_tp_fn_fp_per_band():
    near, far = box_at(100, 100, 100), box_at(300, 800, 100)
    frames = [{"gt": [near, far], "pred": [near + [0.9]]},  # near hit, far missed
              {"gt": [near, far], "pred": [far + [0.9], box_at(300, 1500, 900) + [0.8]]}]  # far hit, near miss, far FP
    r = evaluate(frames, fps=1.0, conf_thr=0.5)
    assert (r["0-200m"]["tp"], r["0-200m"]["fn"], r["0-200m"]["fp"]) == (1, 1, 0)
    assert (r["200-400m"]["tp"], r["200-400m"]["fn"], r["200-400m"]["fp"]) == (1, 1, 1)
    assert r["200-400m"]["precision"] == 0.5
    assert r["0-200m"]["detection_rate"] == 0.5


def test_conf_threshold_and_ignore_region():
    beyond = box_at(600, 300, 300)  # > 400 m: ignore
    frames = [{"gt": [beyond], "pred": [beyond + [0.9], box_at(100, 900, 500) + [0.2]]}]
    r = evaluate(frames, fps=1.0, conf_thr=0.5)
    for b in ("0-200m", "200-400m"):
        assert (r[b]["tp"], r[b]["fn"], r[b]["fp"]) == (0, 0, 0)
    # unmatched prediction that itself looks > 400 m away is ignored too
    r = evaluate([{"gt": [], "pred": [box_at(600) + [0.9]]}], 1.0, 0.5)
    assert r["200-400m"]["fp"] == 0


def test_false_alarms_per_minute_uses_fps():
    fp = box_at(100, 900, 500) + [0.9]
    frames = [{"gt": [], "pred": [fp]}] + [{"gt": [], "pred": []}] * 59  # 1 FP in 60 frames
    r30 = evaluate(frames, fps=30.0, conf_thr=0.5)  # 2 s of video -> 30 FP/min
    assert abs(r30["0-200m"]["false_alarms_per_min"] - 30.0) < 1e-9
    assert abs(r30["0-200m"]["false_alarms_task_formula"] - 1.0) < 1e-9
    r1 = evaluate(frames, fps=1.0, conf_thr=0.5)
    assert abs(r1["0-200m"]["false_alarms_per_min"] - r1["0-200m"]["false_alarms_task_formula"]) < 1e-9


def test_time_to_first_detection():
    g = box_at(100, 100, 100, tid=7)
    hit = g[:4] + [0.9]
    frames = [{"gt": [g], "pred": []}] * 3 + [{"gt": [g], "pred": [hit]}] * 2
    r = evaluate(frames, fps=10.0, conf_thr=0.5)
    assert abs(r["0-200m"]["ttfd_mean_s"] - 0.3) < 1e-9
    assert r["0-200m"]["tracks"] == 1 and r["0-200m"]["tracks_never_detected"] == 0
    # a second track that is never detected is counted, not averaged
    g2 = box_at(300, 900, 600, tid=8)
    frames = [{"gt": [g, g2], "pred": [hit]}] * 4
    r = evaluate(frames, fps=10.0, conf_thr=0.5)
    assert r["0-200m"]["ttfd_mean_s"] == 0.0
    assert r["200-400m"]["tracks_never_detected"] == 1 and r["200-400m"]["ttfd_mean_s"] is None


def test_one_gt_matched_once():
    g = box_at(100, 100, 100)
    frames = [{"gt": [g], "pred": [g + [0.9], g + [0.8]]}]  # duplicate detection -> 1 TP + 1 FP
    r = evaluate(frames, 1.0, 0.5)
    assert (r["0-200m"]["tp"], r["0-200m"]["fp"]) == (1, 1)
