"""Writing the second look of the models and of the AI into the review state: a proposal for the person, never a confirmation."""
import json

import pytest

import recheck
import review_app as editor
from avd import distance
from avd.archive import Refused

CAR, NEW, MAYBE = [900.0, 500.0, 958.0, 523.0], [300.0, 300.0, 358.0, 323.0], [100.0, 100.0, 150.0, 130.0]
CANOPY = [500.0, 100.0, 560.0, 130.0]


@pytest.fixture
def clip(tmp_path, monkeypatch):
    for name in ("REVIEW", "RESULTS"):
        monkeypatch.setattr(recheck, name, tmp_path / name.lower())
        monkeypatch.setattr(editor, name, tmp_path / name.lower())
    monkeypatch.setattr(recheck, "HISTORY", tmp_path / "review/history")

    def put(path, obj):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(json.dumps(obj))
    old = [{"b": CAR, "o": None, "a": 0.0, "s": "llm", "r": CAR, "id": "Lcar"}, {"b": CANOPY, "o": None, "a": 0.0, "s": "llm", "r": CANOPY, "id": "Lcan"}]
    put("review/eval2.json", {n: {"boxes": old, "reviewed": False, "rev": 0} for n in ("00001.jpg", "00002.jpg")})
    put("results/llm_eval2_00001.json", {"verify": {"boxes": [CAR, CANOPY, NEW]}})
    put("results/llm_eval2_00002.json", {"verify": {"boxes": [CAR, CANOPY]}})
    put("review/recheck/eval2.json", {
        "frames": {"00001.jpg": [{"b": CAR, "acc": 0, "how": "seen"}, {"b": NEW, "acc": None, "how": "seen"}], "00002.jpg": [{"b": CAR, "acc": 0, "how": "seen"}]},
        "questions": [{"n": 1, "note": "a car?", "advice": None, "boxes": [["00001.jpg", MAYBE]]},
                      {"n": 2, "note": "a canopy", "advice": "no", "boxes": [["00001.jpg", CANOPY], ["00002.jpg", CANOPY]]}]})
    return tmp_path


def test_the_second_look_is_a_proposal(clip):
    before = (clip / "review/eval2.json").read_bytes()
    assert recheck.apply("eval2") == {"frames": 2, "kept": 2, "added": 1, "taken out": 2, "questions": 2}
    st = json.loads((clip / "review/eval2.json").read_text())
    assert not any(f["reviewed"] for f in st.values())  # only a person confirms a frame
    one = st["00001.jpg"]["boxes"]
    assert one[0]["id"] == "Lcar" and [b["b"] for b in one] == [CAR, NEW] and one[1]["s"] == "llm" and one[1]["id"].startswith("L")
    assert st["00001.jpg"]["rev"] == 1  # a page that was open before cannot save its old boxes over the new ones
    # what waits for the person is exactly the questions
    assert editor.llm_boxes("eval2", "00001.jpg") == [CAR, NEW, MAYBE, CANOPY] and editor.llm_boxes("eval2", "00002.jpg") == [CAR, CANOPY]
    assert json.loads((clip / "review/decide_eval2/items.json").read_text())["items"][1]["note"] == "a canopy"
    saved = list((clip / "review/backup").glob("eval2.*.before_recheck*"))
    assert len(saved) == 2 and before in [p.read_bytes() for p in saved if p.is_file()]
    log = [json.loads(x) for x in (clip / "review/history/eval2.jsonl").read_text().splitlines()]
    assert [(e["ev"], e["by"], e["added"], e["taken out"]) for e in log] == [("recheck", "AI", 1, 1), ("recheck", "AI", 0, 1)]


def test_work_of_the_person_is_not_overwritten(clip):
    st = json.loads((clip / "review/eval2.json").read_text())
    (clip / "review/history").mkdir()
    (clip / "review/history/eval2.jsonl").write_text(json.dumps({"frame": "00002.jpg", "ev": "add"}) + "\n" + json.dumps({"frame": "00002.jpg", "ev": "remove"}) + "\n")
    for change in ({"reviewed": True}, {"rev": 2}):
        (clip / "review/eval2.json").write_text(json.dumps(st | {"00002.jpg": st["00002.jpg"] | change}))
        kept = (clip / "review/eval2.json").read_bytes()
        with pytest.raises(Refused, match="00002.jpg"):
            recheck.apply("eval2")
        assert (clip / "review/eval2.json").read_bytes() == kept and not (clip / "review/decide_eval2").exists()


def test_a_box_that_the_person_has_added_meanwhile_stays(clip):
    st, mine = json.loads((clip / "review/eval2.json").read_text()), {"b": [10.0, 10.0, 60.0, 40.0], "o": None, "a": 0.0, "id": "Hmine"}
    st["00002.jpg"] = {"boxes": [*st["00002.jpg"]["boxes"], mine], "reviewed": False, "rev": 1}
    (clip / "review/eval2.json").write_text(json.dumps(st))
    (clip / "review/history").mkdir()
    (clip / "review/history/eval2.jsonl").write_text(json.dumps({"frame": "00002.jpg", "ev": "add"}) + "\n")
    recheck.apply("eval2")
    f = json.loads((clip / "review/eval2.json").read_text())["00002.jpg"]
    assert [b["id"] for b in f["boxes"]] == ["Lcar", "Hmine"] and f["rev"] == 2


def test_a_result_for_other_boxes_is_refused(clip):
    p = clip / "review/recheck/eval2.json"
    r = json.loads(p.read_text())
    r["frames"]["00002.jpg"][0]["b"] = NEW  # says "box 0", but describes another one
    p.write_text(json.dumps(r))
    with pytest.raises(Refused, match="was made for other boxes"):
        recheck.apply("eval2")


def answered(clip) -> dict:
    """The first look is in the editor, and the person has said yes to card 1 and no to card 2."""
    recheck.apply("eval2")
    items = json.loads((clip / "review/decide_eval2/items.json").read_text())["items"]
    answers = {"1": "yes", "2": "no"}
    (clip / "review/decide_eval2/decisions.json").write_text(json.dumps(answers))
    editor.settle("eval2", answers, items)
    return json.loads((clip / "review/eval2.json").read_text())


def look_again(clip, **change):
    p = clip / "review/recheck/eval2.json"
    p.write_text(json.dumps(json.loads(p.read_text()) | change))
    return recheck.apply("eval2")


BETTER = [303.0, 301.0, 340.0, 322.0]


def test_answers_on_the_cards_survive_a_new_look(clip, monkeypatch):
    monkeypatch.setattr(editor, "HISTORY", clip / "review/history")
    st = answered(clip)
    assert [b["b"] for b in st["00001.jpg"]["boxes"]] == [CAR, NEW, MAYBE] and st["00001.jpg"]["no"] == [CANOPY]
    third = {"n": 3, "note": "one car or two?", "advice": None, "boxes": [["00002.jpg", BETTER]]}
    cards = json.loads((clip / "review/recheck/eval2.json").read_text())["questions"]
    frames = {"00001.jpg": [{"b": CAR, "acc": 0}, {"b": BETTER, "acc": None}], "00002.jpg": [{"b": CAR, "acc": 0}]}  # says nothing of MAYBE
    look_again(clip, frames=frames, questions=[*cards, third])
    new = json.loads((clip / "review/eval2.json").read_text())
    assert [b["b"] for b in new["00001.jpg"]["boxes"]] == [CAR, BETTER, MAYBE]  # NEW was a box of the AI, MAYBE is what the person has accepted
    assert new["00001.jpg"]["no"] == [CANOPY] and new["00002.jpg"]["no"] == [CANOPY] and not any(f["reviewed"] for f in new.values())
    assert MAYBE in editor.llm_boxes("eval2", "00001.jpg")
    assert [q["n"] for q in json.loads((clip / "review/decide_eval2/items.json").read_text())["items"]] == [1, 2, 3]


def test_the_outline_of_an_accepted_vehicle_may_be_corrected_but_not_the_answer(clip, monkeypatch):
    monkeypatch.setattr(editor, "HISTORY", clip / "review/history")
    answered(clip)
    whole, cards = [80.0, 95.0, 170.0, 135.0], json.loads((clip / "review/recheck/eval2.json").read_text())["questions"]
    fixed = [{**q, "boxes": [[f, whole if b == MAYBE else b] for f, b in q["boxes"]]} for q in cards]
    look_again(clip, questions=fixed, frames={"00001.jpg": [{"b": CAR, "acc": 0}], "00002.jpg": [{"b": CAR, "acc": 0}]})
    f = json.loads((clip / "review/eval2.json").read_text())["00001.jpg"]
    assert [b["b"] for b in f["boxes"]] == [CAR, whole] and f["no"] == [CANOPY] and not f["reviewed"]
    elsewhere = [{**q, "boxes": [["00002.jpg", b] for _, b in q["boxes"]]} for q in cards]  # the person has not been asked about that frame
    with pytest.raises(Refused, match="answer to card 1"):
        look_again(clip, questions=elsewhere, frames={"00001.jpg": [], "00002.jpg": []})


@pytest.mark.parametrize("change, why", [
    ({"frames": {"00001.jpg": [{"b": [502.0, 101.0, 561.0, 130.0], "acc": None}], "00002.jpg": []}}, "refused by the person"),
    ({"questions": []}, "answer to card 1"),
])
def test_a_new_look_cannot_undo_an_answer(clip, monkeypatch, change, why):
    monkeypatch.setattr(editor, "HISTORY", clip / "review/history")
    answered(clip)
    kept = (clip / "review/eval2.json").read_bytes()
    with pytest.raises(Refused, match=why):
        look_again(clip, **change)
    assert (clip / "review/eval2.json").read_bytes() == kept


def test_other_work_after_the_cards_is_not_overwritten(clip, monkeypatch):
    monkeypatch.setattr(editor, "HISTORY", clip / "review/history")
    st = answered(clip)
    old = st["00001.jpg"]["boxes"]
    editor.log_changes("eval2", "00001.jpg", old, [b for b in old if b["b"] != CAR], False, False)  # the person deletes a box in the editor
    with pytest.raises(Refused, match="00001.jpg"):
        look_again(clip)


def test_frames_the_person_has_confirmed_are_left_alone(clip):
    st = json.loads((clip / "review/eval2.json").read_text())
    st["00001.jpg"] |= {"boxes": st["00001.jpg"]["boxes"][:1], "reviewed": True, "rev": 4}  # the person took a box out and confirmed the frame
    (clip / "review/eval2.json").write_text(json.dumps(st))
    (clip / "review/history").mkdir()
    (clip / "review/history/eval2.jsonl").write_text(json.dumps({"frame": "00001.jpg", "ev": "remove", "b": CANOPY}) + "\n")
    assert look_again(clip, confirmed=["00001.jpg"]) == {"frames": 1, "kept": 1, "added": 0, "taken out": 1, "questions": 2}
    new = json.loads((clip / "review/eval2.json").read_text())
    assert new["00001.jpg"] == st["00001.jpg"] and [b["b"] for b in new["00002.jpg"]["boxes"]] == [CAR] and not new["00002.jpg"]["reviewed"]
    assert editor.llm_boxes("eval2", "00001.jpg") == [CAR, CANOPY, NEW]  # what this frame was offered stays too
    assert [json.loads(x)["frame"] for x in (clip / "review/history/eval2.jsonl").read_text().splitlines()] == ["00001.jpg", "00002.jpg"]


@pytest.mark.parametrize("listed", [[], ["00001.jpg", "00002.jpg"]])
def test_the_look_must_know_which_frames_are_confirmed(clip, listed):
    st = json.loads((clip / "review/eval2.json").read_text())
    (clip / "review/eval2.json").write_text(json.dumps(st | {"00001.jpg": st["00001.jpg"] | {"reviewed": True}}))
    kept = (clip / "review/eval2.json").read_bytes()
    with pytest.raises(Refused, match="0000[12].jpg"):
        look_again(clip, confirmed=listed)
    assert (clip / "review/eval2.json").read_bytes() == kept


@pytest.fixture
def confirmed(clip, monkeypatch):
    """The person has confirmed both frames in the editor, so both are in the reference."""
    for name in ("LABELS", "LABELS_OBB"):
        (clip / name.lower()).mkdir()
        monkeypatch.setattr(editor, name, clip / name.lower())
    monkeypatch.setattr(editor, "HISTORY", clip / "review/history")
    monkeypatch.setattr(editor, "FRAMES", clip / "frames")
    monkeypatch.setattr(distance, "FRAMES", clip / "frames")  # the editor asks avd.distance for the frame size; the real frames are not in the repository
    distance.frame_size.cache_clear()
    monkeypatch.setattr(recheck, "LABELS", clip / "labels")
    monkeypatch.setattr(editor, "raw", lambda c: {"00001.jpg": [], "00002.jpg": []})
    (clip / "frames/eval2").mkdir(parents=True)
    (clip / "frames/eval2/meta.json").write_text(json.dumps({"width": 3840, "height": 2160}))
    (clip / "review/decide_eval2").mkdir()
    editor.finish([("eval2", "00001.jpg"), ("eval2", "00002.jpg")], dry=False)
    return clip


AGAIN = {"confirmed": ["00001.jpg"], "reopened": ["00002.jpg"], "questions": [],
         "frames": {"00001.jpg": [], "00002.jpg": [{"b": CAR, "acc": 0}, {"b": NEW, "acc": None}]}}


def test_a_confirmed_frame_is_opened_again_when_the_person_has_allowed_it(confirmed):
    before = json.loads((confirmed / "review/eval2.json").read_text())
    assert look_again(confirmed, **AGAIN) == {"frames": 1, "kept": 1, "added": 1, "taken out": 1, "questions": 0}
    new = json.loads((confirmed / "review/eval2.json").read_text())
    assert new["00001.jpg"] == before["00001.jpg"] and new["00001.jpg"]["reviewed"]
    assert [b["b"] for b in new["00002.jpg"]["boxes"]] == [CAR, NEW] and not new["00002.jpg"]["reviewed"]
    for folder in ("labels", "labels_obb"):  # an open frame is not a reference, as when the person takes the mark off in the editor
        assert list(json.loads((confirmed / folder / "eval2.json").read_text())) == ["00001.jpg"]
    last = json.loads((confirmed / "review/history/eval2.jsonl").read_text().splitlines()[-1])
    assert (last["ev"], last["by"], last["frame"], last["reopened"]) == ("recheck", "AI", "00002.jpg", True)
    editor.finish([("eval2", "00002.jpg")], dry=False)
    assert [len(b) for b in json.loads((confirmed / "labels/eval2.json").read_text()).values()] == [2, 2]


def test_boxes_the_person_has_changed_are_not_lost_on_a_frame_opened_again(confirmed):
    editor.log_changes("eval2", "00002.jpg", [{"b": CAR, "id": "x", "s": "llm"}], [], True, True)  # they had deleted a box there
    kept = [(confirmed / p).read_bytes() for p in ("review/eval2.json", "labels/eval2.json")]
    with pytest.raises(Refused, match="00002.jpg"):
        look_again(confirmed, **AGAIN)
    assert [(confirmed / p).read_bytes() for p in ("review/eval2.json", "labels/eval2.json")] == kept
