from types import SimpleNamespace

import numpy as np

from avd.ensemble import clusters_of, decide
from avd.llm import Caller, decide_votes
from avd.review_boxes import give_ids, source, upright

RULE = dict(yes=3, src=3, conf=0.4, temp=0, need_temp=False, rel=0.35)


def cluster(votes, conf, haiku=True, rel=1.0):
    return {"votes": votes, "conf": conf, "haiku": haiku, "rel": rel, "temp": 0, "motion": 0.0, "moto": 0.0}


def test_votes():
    assert decide_votes(["car", "truck_or_bus", "car"]) == "label"
    assert decide_votes(["car", "unsure", "car"]) == "ignore"
    assert decide_votes(["not_vehicle"] * 3) == "drop"


def test_cluster_decision():
    assert decide(cluster(["car"] * 3, {"yolo26x": 0.5}), RULE) == "label"
    assert decide(cluster(["car"] * 3, {"yolo26x": 0.2}), RULE) == "ignore"  # two sources, low confidence
    assert decide(cluster(["car"] * 3, {"yolo26x": 0.2, "owlv2-base": 0.2}), RULE) == "label"  # all three sources
    assert decide(cluster(["car"] * 3, {"yolo26x": 0.9}, rel=0.1), RULE) == "ignore"  # far smaller than its neighbours
    assert decide(cluster(["not_vehicle"] * 3, {}), RULE) == "drop"


def test_same_vehicle_from_three_sources_is_one_cluster():
    key = "A/00001.jpg"
    teacher = {"yolo26x": {key: [[10, 10, 50, 30, 0.8, 0]]}, "owlv2-base": {key: [[11, 10, 51, 31, 0.6, 0], [200, 200, 240, 220, 0.05, 0]]}}
    out = clusters_of(key, teacher, {"candidates": [{"b": [10, 11, 50, 31], "votes": ["car"] * 3}]})
    assert len(out) == 1  # the 0.05 box is below the floor
    assert out[0]["conf"] == {"yolo26x": 0.8, "owlv2-base": 0.6} and out[0]["haiku"] and out[0]["b"] == [10, 10, 50, 30]


def test_unusable_model_answer_is_counted(capsys):
    reply = SimpleNamespace(stop_reason="refusal", content=[], usage=SimpleNamespace(input_tokens=5, output_tokens=0))
    call = Caller.__new__(Caller)  # no API client, no key
    call.client = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: reply))
    call.effort, call.usage = "medium", {"calls": 0, "input_tokens": 0, "output_tokens": 0, "unusable": 0}
    assert call.ask(np.zeros((28, 28, 3), np.uint8), "?", {}) is None
    assert call.usage["unusable"] == 1 and "refusal" in capsys.readouterr().err


def test_review_boxes():
    boxes = [{"b": [0, 0, 10, 10], "o": 3}, {"b": [0, 0, 5, 5], "s": "llm"}, {"b": [1, 1, 2, 2], "id": "T3"}]
    assert give_ids(boxes) and len({b["id"] for b in boxes}) == 3
    assert not give_ids(boxes)
    assert [source(b) for b in boxes] == ["teacher", "llm", "human"]
    assert np.allclose(upright({"b": [0, 10, 40, 30], "a": 90}), [10, 0, 30, 40])
