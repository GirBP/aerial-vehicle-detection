"""What the guide tells a reader to type must do what it promises."""
import re
import sys
from pathlib import Path

import pytest
from test_control import FakeDetector, project  # noqa: F401
from test_final_measurement import freeze, ready  # noqa: F401

from avd import control, kdrun
from avd.common import digest
from avd.kdrun import Plan, protocol

ROOT = Path(__file__).resolve().parent.parent
GUIDE = (ROOT / "docs/running.md").read_text()


def test_inference_example_uses_the_frozen_settings(ready, monkeypatch, capsys):  # noqa: F811
    freeze(ready)
    capsys.readouterr()
    code = re.search(r"python - frame\.jpg <<'EOF'\n(.*?)\nEOF\n", GUIDE, re.S).group(1)
    model = FakeDetector()
    monkeypatch.setattr(control, "load_detector", lambda d: model)
    monkeypatch.setattr(sys, "argv", ["-", str(ready / "data/frames/eval/00001.jpg")])
    monkeypatch.chdir(ready)
    exec(compile(code, "docs/running.md", "exec"), {"__name__": "__main__"})
    assert {k: model.settings[k] for k in ("imgsz", "conf", "iou", "max_det")} == {"imgsz": 1920, "conf": 0.01, "iou": 0.6, "max_det": 1000}
    rows = capsys.readouterr().out.split("\n")[:-1]
    assert rows == ["900.0 500.0 958.0 523.0 0.9", "900.0 300.0 919.0 308.0 0.9"]  # the box with score 0.3 is below the frozen threshold


def test_every_script_of_the_guide_exists_and_knows_its_options():
    commands = re.findall(r"\.venv/bin/python ((?:src|colab)/\w+\.py)(.*)", GUIDE)
    assert len(commands) > 15
    for script, rest in commands:
        text = (ROOT / script).read_text()
        for option in re.findall(r"(--[a-z-]+)", rest):
            assert f'"{option}"' in text, f"{script} has no {option}"


def test_the_guide_leads_from_the_package_to_the_accepted_weights():
    steps = ("build_kd_package.py", "kd_colab.ipynb", "«Виконати все»", "`avd_kd_results_full-<протокол>.zip`", "merge_kd.py avd_kd_results_full-*.zip",
             "results/kd/selection.json", "import_final.py avd_kd_results_full-*.zip", "freeze_decision.py")
    order = [GUIDE.index(x) for x in steps]
    assert order == sorted(order)
    loop = re.search(r"for step in (.*?); do", GUIDE).group(1).split()
    assert loop == re.findall(r'step\("(\w+)"\)', (ROOT / "colab/kd_colab.ipynb").read_text().replace('\\"', '"'))  # the notebook does the same steps


@pytest.mark.skipif(not (kdrun.TILES / "images").is_dir(), reason="the tiles are not in the repository")
def test_documents_name_the_folder_of_the_present_protocol():
    folder = f"full-{digest(protocol(Plan()))[:12]}"
    for f in ("docs/running.md", "docs/kd_protocol.md", "colab/kd_colab.ipynb"):
        named = set(re.findall(r"full-[0-9a-f]{12}", (ROOT / f).read_text()))
        assert named == {folder}, f
