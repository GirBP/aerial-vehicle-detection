"""The review editor: nothing becomes reviewed by itself, and the counter tells what is left."""
import json
import shutil
import subprocess

import pytest

import review_app as editor
from avd import distance

TREE, ROOF = [100.0, 100.0, 150.0, 130.0], [400.0, 100.0, 450.0, 130.0]
NEAR, FAR = [900.0, 500.0, 958.0, 523.0], [900.0, 300.0, 906.0, 303.0]  # about 100 m and far beyond 450 m, camera straight down


@pytest.fixture
def clips(tmp_path, monkeypatch):
    for name in ("FRAMES", "LABELS", "LABELS_RAW", "LABELS_OBB", "REVIEW", "HISTORY", "RESULTS", "GOLDEN"):
        monkeypatch.setattr(editor, name, tmp_path / name.lower())
    monkeypatch.setattr(distance, "FRAMES", tmp_path / "frames")
    monkeypatch.setitem(distance.TILT_DEG, "eval2", 90.0)
    distance.frame_size.cache_clear()

    def put(path, obj):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(json.dumps(obj))

    names = ["00001.jpg", "00002.jpg", "00003.jpg"]
    for c in editor.CLIPS:
        put(f"labels_raw/{c}.json", {n: [[*NEAR, 0.9, 0.0]] for n in names})
        put(f"frames/{c}/meta.json", {"width": 1920, "height": 1080, "fps": 1.0, "n": 3})
    put("review/eval.json", {n: {"boxes": [], "reviewed": True} for n in names})
    put("review/eval2.json", {"00001.jpg": {"boxes": [], "reviewed": True}, "00002.jpg": {"boxes": [{"b": NEAR, "o": 0, "a": 0.0, "id": "T0"}], "reviewed": False}})
    put("results/llm_eval2_00002.json", {"verify": {"boxes": [[300, 300, 358, 323], FAR]}})
    yield tmp_path
    distance.frame_size.cache_clear()


def test_status_points_at_the_first_open_frame_and_writes_nothing(clips):
    before = {p: p.read_bytes() for p in clips.rglob("*") if p.is_file()}
    first, second = editor.review_status()
    assert first == "eval: перевірено 3 з 3 кадрів"
    # frame 3 was never opened: its one teacher box waits too. Of the two proposals one lies beyond 450 m and is not offered
    assert second == "eval2: перевірено 1 з 3 кадрів; наступний кадр 2; лишилося переглянути 2 рамок і 1 невирішених пропозицій"
    assert {p: p.read_bytes() for p in clips.rglob("*") if p.is_file()} == before


def test_far_proposals_are_left_out_only_on_control_clips(clips):
    (clips / "results/llm_A_00002.json").write_text(json.dumps({"verify": {"boxes": [[300, 300, 358, 323], FAR]}}))
    assert editor.open_proposals("A", "00002.jpg", {"boxes": []}) == 2
    assert editor.open_proposals("eval2", "00002.jpg", {"boxes": []}) == 1


def test_only_confirmed_frames_reach_the_reference(clips):
    editor.export_labels("eval2", editor.state("eval2"))
    assert set(json.loads((clips / "labels/eval2.json").read_text())) == {"00001.jpg"}


def test_counting_never_confirms(clips):
    assert editor.finish([("eval2", "00002.jpg")], dry=True)["todo"] == 1
    assert editor.state("eval2")["00002.jpg"]["reviewed"] is False


# ---- the page with disputed vehicles: one decision per vehicle, not per box

@pytest.fixture
def server(clips, monkeypatch):
    """The real server on a free port."""
    import threading
    from http.server import ThreadingHTTPServer
    monkeypatch.setattr(editor, "AUDIT", clips / "review/audit")
    (clips / "review/audit").mkdir()
    (clips / "review/audit/decisions.json").write_text('{"7": {"do": "add", "note": "of an earlier check"}}')
    folder = clips / "review/decide_eval2"
    folder.mkdir()
    items = [{"n": 1, "note": "behind a tree", "advice": None, "boxes": [["00002.jpg", TREE], ["00003.jpg", TREE], ["00001.jpg", TREE]]},
             {"n": 2, "note": "a roof", "advice": "no", "boxes": [["00002.jpg", ROOF]]}]
    (folder / "items.json").write_text(json.dumps({"items": items}))
    (folder / "1.jpg").write_bytes(b"picture")
    s = ThreadingHTTPServer(("127.0.0.1", 0), editor.Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def ask(url, body=None, **headers):
    import urllib.error
    import urllib.request
    r = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(r, timeout=5) as a:
            return a.status, a.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_an_answer_holds_for_every_frame_that_is_not_confirmed(server, clips):
    editor.write_json({"00001.jpg": {"boxes": [], "reviewed": True, "rev": 4},
                       "00002.jpg": {"boxes": [{"b": NEAR, "o": 0, "a": 0.0, "id": "T0"}], "reviewed": False, "rev": 1},
                       "00003.jpg": {"boxes": [], "reviewed": False, "rev": 1}}, clips / "review/eval2.json")
    earlier = (clips / "review/audit/decisions.json").read_bytes()
    boxes = lambda: {n: [b["b"] for b in f["boxes"]] for n, f in editor.state("eval2").items()}
    refused = lambda: {n: f.get("no", []) for n, f in editor.state("eval2").items() if f.get("no")}
    assert b"/api/decide/" in ask(f"{server}/decide/eval2")[1] and ask(f"{server}/decide/eval2/1.jpg") == (200, b"picture")
    assert [i["n"] for i in json.loads(ask(f"{server}/api/decide/eval2")[1])["items"]] == [1, 2]

    assert ask(f"{server}/api/decide/eval2", {"1": "yes", "2": "no"})[0] == 200
    assert boxes() == {"00001.jpg": [], "00002.jpg": [NEAR, TREE], "00003.jpg": [TREE]} and refused() == {"00002.jpg": [ROOF]}
    assert ask(f"{server}/api/decide/eval2", {"1": "yes"})[0] == 200 and boxes()["00003.jpg"] == [TREE]  # said twice, added once
    assert ask(f"{server}/api/decide/eval2", {"1": "no"})[0] == 200
    assert boxes()["00002.jpg"] == [NEAR] and refused() == {"00002.jpg": [ROOF, TREE], "00003.jpg": [TREE]}
    assert ask(f"{server}/api/decide/eval2", {"1": None})[0] == 200  # taken back: open again
    assert refused() == {"00002.jpg": [ROOF]} and json.loads(ask(f"{server}/api/decide/eval2")[1])["decisions"] == {"2": "no"}

    st = editor.state("eval2")
    assert [f["reviewed"] for f in st.values()] == [True, False, False] and st["00001.jpg"]["rev"] == 4  # nothing becomes confirmed, a confirmed frame stays
    log = [json.loads(x) for x in (clips / "history/eval2.jsonl").read_text().splitlines()]
    assert {(e["ev"], e["frame"]) for e in log} >= {("add", "00002.jpg"), ("add", "00003.jpg"), ("reject", "00002.jpg")}
    assert (clips / "review/audit/decisions.json").read_bytes() == earlier  # the list of the earlier check is another one


def test_wrong_decisions_are_refused(server, clips):
    for body in ({"9": "yes"}, {"1": "maybe"}, ["yes"]):
        assert ask(f"{server}/api/decide/eval2", body)[0] == 400
    assert ask(f"{server}/api/decide/eval2", {"1": "yes"}, Origin="http://example.com")[0] == 403
    assert ask(f"{server}/api/decide/A")[0] == 404 and ask(f"{server}/decide/A")[0] == 404 and ask(f"{server}/decide/eval2/items.json")[0] == 404
    assert not (clips / "review/decide_eval2/decisions.json").exists()


def test_the_cards_scroll_only_when_their_pictures_have_a_size():
    """The keys answer the current card. Pictures that load after the scroll push it off the screen, and the person answers a card they do not see."""
    page = editor.DECIDE.read_text()
    assert "lazy" not in page
    assert 0 < page.index(".decode()") < page.index("items.findIndex(")
    assert 'scrollRestoration = "manual"' in page
    assert 0 < page.index("if (v && !seen())") < page.index("await answer(i, v)")  # a card out of sight is shown first, not answered


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_names_do_not_cover_a_crowded_frame():
    html = editor.HTML.read_text()
    js = html[html.index("const named = "):html.index("function drawTags(")]
    call = f"{js}; const n = k => named(Array.from({{length: k}}, (_, i) => ({{top: i === 3}}))).length; console.log(JSON.stringify([n(4), n(60), n(61), n(400)]))"
    assert json.loads(subprocess.run(["node", "-e", call], capture_output=True, text=True, check=True).stdout) == [4, 60, 1, 1]
