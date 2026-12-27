import pytest

import final_table
from avd.common import BAND_NAMES
from avd.distance import View
from avd.metrics import average_precision, evaluate
from final_table import END, START, into_readme, table

VIEW = View(1920, 1920, 90.0)
NEAR, FAR = [900, 900, 958, 923], [900, 600, 919, 608]


def measured(frames, fps=1.0) -> dict:
    return {**evaluate(frames, fps, 0.5), "ap50_both_bands": average_precision(frames)}


def result(near_only=False):
    a = [{"gt": [NEAR], "pred": [[*NEAR, 0.9]], "view": VIEW}] * 2
    b = [{"gt": [NEAR] if near_only else [NEAR, FAR], "pred": [[*NEAR, 0.9], [300, 300, 358, 323, 0.8]], "view": VIEW}] * 2
    return {"decision_sha256": "d", "clips": {"eval": measured(a), "eval2": measured(b), "all": measured(a + b)}}


def times(**bands) -> dict:
    band = lambda **k: {"ttfd_mean_s": None, "tracks": 0, "tracks_never_detected": 0, "with_track": 0, "reviewed_boxes": 0, **k}
    return {"decision_sha256": "d", "clips": {c: {"bands": {b: band(**bands.get(b, {})) for b in BAND_NAMES}} for c in ("eval", "eval2", "all")}}


def test_table_shows_counts_formula_and_reasons():
    near = dict(ttfd_mean_s=0.25, tracks=4, tracks_never_detected=1, with_track=5, reviewed_boxes=6)
    t = table(result(), times(**{"0-200m": near, "200-400m": dict(tracks=2, tracks_never_detected=2)}))
    rows = {r.split("|")[1].strip(): [c.strip() for c in r.split("|")[2:-1]] for r in t.splitlines() if r.startswith("|")}
    assert rows["Показник"] == ["Разом, 0–200 м", "Разом, 200–400 м", "`eval`, 0–200 м", "`eval`, 200–400 м", "`eval2`, 0–200 м", "`eval2`, 200–400 м"]
    assert rows["Машин в еталоні (GT)"] == ["4", "2", "2", "0", "2", "2"] and rows["TP / FP / FN"][:2] == ["4 / 2 / 0", "0 / 0 / 2"]
    assert rows["**False alarms / min**, FP × 60 / N_frames"][:2] == ["30,0", "0,0"]  # 2 * 60 / 4
    assert rows["**Precision**, TP / (TP + FP)"] == ["0,67", "N/A", "1,00", "N/A", "0,50", "N/A"]
    assert rows["**Detection rate**, TP / (TP + FN)"] == ["1,00", "0,00", "1,00", "N/A", "1,00", "0,00"]
    assert rows["**Time to first detection**, середній, с"][:2] == ["0,25", "N/A"] and rows["Треків виявлено з усіх"][:2] == ["3 з 4", "0 з 2"]
    assert rows["Рамок еталона з треком"][:2] == ["5 з 6", "0 з 0"]
    assert "detection rate: у смузі немає машин (`eval` 200–400 м)" in t
    assert "precision: модель не дала в смузі жодної рамки (Разом 200–400 м, `eval` 200–400 м, `eval2` 200–400 м)" in t
    assert "time to first detection: жодного треку не виявлено (Разом 200–400 м" in t and "Кадрів: Разом 4, `eval` 2, `eval2` 2" in t


def test_missing_times_are_not_zero():
    t = table(result(), None)
    assert "| **Time to first detection**, середній, с | N/A | N/A | N/A | N/A | N/A | N/A |" in t and "час ще не виміряно" in t


def test_a_band_without_tracks_names_the_reference_boxes_as_the_reason():
    """Most frames of eval2 were accepted without a look, so the note must not say that a human confirmed the boxes."""
    t = table(result(), times())
    assert "time to first detection: немає треків на рамках еталона (Разом 0–200 м" in t and "людиною" not in t


def test_mixed_decisions_are_refused():
    with pytest.raises(ValueError, match="different decisions"):
        table(result(), {**times(), "decision_sha256": "other"})


def test_table_replaces_only_the_part_between_the_markers(tmp_path):
    f = tmp_path / "README.md"
    f.write_text(f"before\n{START}\nold\n{END}\nafter\n")
    into_readme("new\n", f)
    assert f.read_text() == f"before\n{START}\nnew\n{END}\nafter\n"
    f.write_text("no markers")
    with pytest.raises(ValueError, match="markers"):
        into_readme("new\n", f)


def test_readme_never_takes_a_rehearsal(tmp_path, monkeypatch):
    from avd.common import save_json
    save_json({"decision_sha256": "d", "clips": {"A": result()["clips"]["eval"], "all": result()["clips"]["all"]}}, tmp_path / "metrics.json")
    monkeypatch.setattr(final_table, "into_readme", lambda *a: pytest.fail("written"))
    with pytest.raises(SystemExit, match="only the measurement of the control clips"):
        final_table.main(["--results", str(tmp_path), "--readme"])
