"""The final tables in the repository must follow from the saved boxes: nobody types a number by hand."""
import math

import pytest

import evaluate as ev
import evaluate_ttfd as tm
from avd import control, distance
from avd.common import EVAL_CLIPS, FRAMES, RESULTS, ROOT, load_json, sha256

FINAL = RESULTS / "final"
MEASURED = (FINAL / "metrics.json").is_file() and all((FRAMES / c / "meta.json").is_file() for c in EVAL_CLIPS)
pytestmark = pytest.mark.skipif(not MEASURED, reason="needs the final measurement and the extracted control frames")


@pytest.fixture(autouse=True)
def real_frame_sizes():
    """Tests on a made-up project leave its frame sizes in the cache of distance.frame_size; here the sizes of the real clips are needed."""
    distance.frame_size.cache_clear()


def same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)
    return a == b


def saved(folder, kind: str) -> dict:
    key = sha256(folder / "decision.json")
    out = {c: load_json(folder / kind / f"{c}.json") for c in EVAL_CLIPS}
    assert all(p["decision_sha256"] == key for p in out.values())
    return {c: p["frames"] for c, p in out.items()}


@pytest.mark.parametrize("folder", [FINAL, *(p.parent for p in sorted((RESULTS / "comparisons").glob("*/decision.json")))], ids=lambda p: p.name)
def test_detection_metrics_follow_from_the_saved_boxes(folder):
    d = control.load_decision(folder / "decision.json")
    counted = ev.measure({c: ev.frames_of(c, frames) for c, frames in saved(folder, "predictions").items()}, d.conf)
    assert same(counted, load_json(folder / "metrics.json")["clips"])


def test_times_follow_from_the_dense_boxes_and_the_tracks():
    d = control.load_decision(FINAL / "decision.json")
    times = {c: tm.measure_clip(c, frames, d.conf) for c, frames in saved(FINAL, "predictions_dense").items()}
    times["all"] = tm.pooled(times)
    assert same(times, load_json(FINAL / "ttfd.json")["clips"])


def test_nothing_the_decision_froze_has_changed():
    d = control.load_decision(FINAL / "decision.json")
    missing_frames = [p for p in d.frozen if not (ROOT / p).is_file()]
    if missing_frames:
        pytest.skip(f"{len(missing_frames)} frozen files are not here, the first is {missing_frames[0]}")
    assert control.decision_problems(d, EVAL_CLIPS, tracks=True) == []
