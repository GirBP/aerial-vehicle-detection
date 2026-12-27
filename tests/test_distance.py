import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from avd.distance import HFOV_DEG, MIN_VIEW_DEG, VEHICLE_M, View, band_of, distances, tilt_of

F_PX = 960 / math.tan(math.radians(HFOV_DEG) / 2)
L, W, H = VEHICLE_M


def box(w_m: float, h_m: float, dist: float, cy: float = 540) -> list:
    w, h = F_PX * w_m / dist, F_PX * h_m / dist
    return [960 - w / 2, cy - h / 2, 960 + w / 2, cy + h / 2]


@pytest.mark.parametrize("dist", [50, 150, 350])
def test_known_vehicle_in_every_pose(dist):
    down = math.radians(30)
    cases = [(box(L, W, dist), 90), (box(W, L, dist), 90),  # from above, across and along the frame
             (box(W, L * math.sin(down) + H * math.cos(down), dist), 30),  # from behind
             (box(L, W * math.sin(down) + H * math.cos(down), dist), 30)]  # from the side
    for b, tilt in cases:
        assert distances([b], View(1920, 1080, tilt))[0] == pytest.approx(dist, rel=0.01)


def test_resolution_does_not_matter():
    b = [700, 600, 760, 640]
    assert distances([b], View(1920, 1080, 30))[0] == pytest.approx(distances([[2 * v for v in b]], View(3840, 2160, 30))[0])


def test_bands():
    assert [band_of(d) for d in (0, 199.9, 200, 399.9, 400)] == [0, 0, 1, 1, None]


def test_no_boxes_and_boxes_above_the_horizon():
    assert len(distances([], View(1920, 1080, 30))) == 0
    assert np.isfinite(distances([[0, 0, 20, 10]], View(1920, 1080, -12))).all()


def test_tilt_is_interpolated_between_frames():
    assert tilt_of("A", 1) == tilt_of("A", 19)
    assert tilt_of("C", 7) > tilt_of("C", 8) > tilt_of("C", 9)


@pytest.mark.parametrize("image, lane_m", [  # distance from the width of the traffic lane next to the vehicle, see docs/distance.md
    (("C", 7, [1591, 1328, 1692, 1480]), 56), (("C", 7, [1789, 596, 1845, 663]), 103), (("C", 7, [1590, 564, 1645, 620]), 100),
    (("B", 13, [1811, 1425, 1847, 1460]), 183), (("B", 13, [1760, 1150, 1780, 1168]), 317)])
def test_agrees_with_lane_width(image, lane_m):
    clip, frame, b = image
    assert 0.8 < distances([b], View(3840, 2160, tilt_of(clip, frame)))[0] / lane_m < 1.5


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_editor_shows_the_same_distance():
    html = (Path(__file__).resolve().parent.parent / "src" / "review_app.html").read_text()
    js = html[html.index("function boxDistance("):html.index("function outline(")]
    boxes = [[10, 20, 90, 70], [1800, 1000, 1830, 1060], [900, 500, 910, 504]]
    meta = {"hfov": HFOV_DEG, "vehicle": VEHICLE_M, "min_view": MIN_VIEW_DEG}
    for tilt in (90.0, 28.0, -12.0):
        call = f"{js}; console.log(JSON.stringify({json.dumps(boxes)}.map(b => boxDistance(b, 1920, 1080, {tilt}, {json.dumps(meta)}))))"
        out = subprocess.run(["node", "-e", call], capture_output=True, text=True, check=True).stdout
        assert json.loads(out) == pytest.approx(distances(boxes, View(1920, 1080, tilt)).tolist())
