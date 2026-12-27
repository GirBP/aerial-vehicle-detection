import json
import sys
import zipfile

import pytest

import build_colab_bundle as bundle
from avd.common import TRAIN_CLIPS


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A small project: one golden frame and one tile per training clip, the code, and labels of the eval clip."""
    def put(path, text=""):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)

    put("data/golden.json", json.dumps({c: ["00001.jpg"] for c in TRAIN_CLIPS}))
    put("data/labels/eval.json")
    for c in TRAIN_CLIPS:
        put(f"data/labels/{c}.json")
        put(f"data/frames/{c}/00001.jpg")
        put(f"data/frames/{c}/meta.json")
        for tiles in ("yolo_all", "yolo_all_nopaint"):
            put(f"data/{tiles}/images/train/{c}_00002_0_0.jpg")
            put(f"data/{tiles}/labels/train/{c}_00002_0_0.txt")
    put("results/colab/step2_results/predictions/noA_e40_s0.json")
    for code in ("colab/step2_crossval.py", "colab/step3_variants.py", "configs/wide.yaml", "src/avd/common.py"):
        put(code)
    for name, path in (("ROOT", "."), ("GOLDEN", "data/golden.json"), ("LABELS", "data/labels"), ("FRAMES", "data/frames")):
        monkeypatch.setattr(bundle, name, tmp_path / path)
    return put


def packed(tmp_path, monkeypatch, step: int) -> set[str]:
    monkeypatch.setattr(sys, "argv", ["build_colab_bundle.py", "--step", str(step)])
    bundle.main()
    with zipfile.ZipFile(tmp_path / "colab" / f"colab_step{step}.zip") as z:
        return {n.removeprefix(f"colab_step{step}/") for n in z.namelist()}


def test_step_3_takes_only_data(project, tmp_path, monkeypatch):
    names = packed(tmp_path, monkeypatch, 3)
    assert {n.split("/")[0] for n in names} == {"data", "results", "VERSION"}  # code would overwrite the cloned version
    assert {"data/golden.json", "data/labels/A.json", "data/frames/D/00001.jpg", "data/yolo_all_nopaint/images/train/B_00002_0_0.jpg",
            "results/colab/step2_results/predictions/noA_e40_s0.json"} <= names


def test_step_2_still_brings_its_code(project, tmp_path, monkeypatch):
    assert {"colab/step2_crossval.py", "configs/wide.yaml", "src/avd/common.py"} <= packed(tmp_path, monkeypatch, 2)


@pytest.mark.parametrize("step", [2, 3])
def test_eval_clip_never_gets_in(project, tmp_path, monkeypatch, step):
    assert not [n for n in packed(tmp_path, monkeypatch, step) if "eval" in n]
    project("data/yolo_all/images/train/eval_00001_0_0.jpg")
    with pytest.raises(ValueError, match="eval"):
        packed(tmp_path, monkeypatch, step)
