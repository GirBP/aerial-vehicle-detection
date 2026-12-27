"""Every box is counted once, and a box drawn again on the same vehicle is a correction."""
import pytest

from label_accounting import account, pair_up

SIZE = (1000, 1000)
A, B, C = [100, 100, 160, 130], [300, 300, 360, 330], [500, 500, 560, 530]


def box(b, o=None, s=None, a=0.0) -> dict:
    return {"b": b, "o": o, "a": a, **({"s": s} if s else {})}


def counts(start, boxes) -> dict:
    r = account(start, boxes, SIZE)
    n = {k: len(r[k]) for k in ("kept", "corrected", "removed", "added")}
    assert n["kept"] + n["corrected"] + n["removed"] == len(start) and n["kept"] + n["corrected"] + n["added"] == len(boxes)
    return n


def test_fates_of_boxes():
    moved = [v + 5 for v in B]
    assert counts([A, B, C], [box(A, 0), box(moved, 1), box([800, 800, 850, 820])]) == {"kept": 1, "corrected": 1, "removed": 1, "added": 1}


def test_deleted_and_drawn_again_is_one_correction():
    assert counts([A], [box([v + 8 for v in A])]) == {"kept": 0, "corrected": 1, "removed": 0, "added": 0}
    assert counts([A], [box([110, 105, 130, 120], s="llm")]) == {"kept": 0, "corrected": 1, "removed": 0, "added": 0}  # much smaller, but inside


def test_rounding_and_turning():
    assert counts([A], [box([v + 0.9 for v in A], 0)])["kept"] == 1
    assert counts([A], [box(A, 0, a=10.0)])["corrected"] == 1


def test_origin_of_added_boxes():
    r = account([], [box(A, 7), box(B, s="llm"), box(C)], SIZE)
    assert r["origins"] == ["weak teacher box", "ensemble proposal", "drawn by hand"]


def test_pairs_are_one_to_one_and_best_first():
    near = [102, 100, 162, 130]
    assert pair_up([A], [near, A]) == [(0, 1)]
    assert pair_up([A, B], []) == [] and pair_up([A], [B]) == []


@pytest.mark.parametrize("start, final", [([], []), ([A, B], []), ([], [box(A)])])
def test_empty_sides(start, final):
    counts(start, final)


def test_the_second_look_of_the_ai_is_not_the_work_of_the_person(tmp_path, monkeypatch):
    """Models -> AI -> person: each step starts from what the one before has left."""
    import json

    import label_accounting as acc

    def put(path, obj):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(json.dumps(obj))
    for name in ("REVIEW", "LABELS_AUTO", "FRAMES"):
        monkeypatch.setattr(acc, name, tmp_path / name.lower())
    put("frames/eval2/meta.json", {"width": 1000, "height": 1000})
    put("labels_auto/eval2.json", {n: {"labels": [A, C]} for n in ("00001.jpg", "00002.jpg")})
    put("review/recheck/eval2.json", {"frames": {n: [{"b": A, "acc": 0}, {"b": B, "acc": None}] for n in ("00001.jpg", "00002.jpg")}, "questions": []})
    mine = [box(A, s="llm"), box(B, s="llm"), box([800, 800, 850, 820])]
    put("review/eval2.json", {"00001.jpg": {"boxes": mine, "reviewed": True}, "00002.jpg": {"boxes": mine, "reviewed": False}})
    ai = acc.account_ai("eval2")
    assert ai == {"frames": 2, "kept": 2, "corrected": 0, "removed": 2, "added": 2, "start": 4, "final": 4}
    person, _ = acc.account_clip("eval2")
    assert {k: person[k] for k in ("reviewed", "start", "kept", "added", "final")} == {"reviewed": 1, "start": 2, "kept": 2, "added": 1, "final": 3}
    (tmp_path / "review/recheck/eval2.json").unlink()
    assert acc.account_ai("eval2") is None and acc.account_clip("eval2")[0]["start"] == 2
