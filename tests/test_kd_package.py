"""What travels to Colab: only the listed files of A-D, no control clips, no keys, no local paths. The notebook runs from top to bottom."""
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

import nbformat
import pytest
from test_kdrun import fake_run

import build_kd_package as pack
from avd import kdrun
from avd.common import GOLDEN, ROOT, TRAIN_CLIPS, digest, load_json, save_json, sha256
from avd.kdrun import Plan, protocol

GOOD = {"src/avd/common.py": b"code", "data/golden.json": b"{}", "data/labels/A.json": b"{}", "data/frames/A/00001.jpg": b"a frame",
        "data/yolo_v2/images/train/B_00002_512_440.jpg": b"a tile", "data/yolo_v2/labels/train/B_00002_512_440.txt": b"0 0.5 0.5 0.1 0.1"}
CONTROL = {hashlib.sha256(b"a control frame").hexdigest()}


def archive(tmp_path, files, listed=None):
    path = tmp_path / "p.zip"
    with zipfile.ZipFile(path, "w") as z:
        for n, b in files.items():
            z.writestr(n, b)
        z.writestr("MANIFEST.json", json.dumps({"files": listed or {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}}))
    return path


def test_a_clean_package_passes(tmp_path):
    assert set(pack.inspect(archive(tmp_path, GOOD), CONTROL)["files"]) == set(GOOD)


@pytest.mark.parametrize("name, body, match", [
    ("data/labels/eval.json", b"{}", "data of a control clip"), ("data/frames/eval2/00001.jpg", b"x", "data of a control clip"),
    ("data/yolo_v2/images/train/eval_00001_0_0.jpg", b"x", "data of a control clip"),
    ("data/frames/A/00005.jpg", b"a control frame", "data of a control clip"),  # hidden under the name of a training clip
    (".env", b"ANTHROPIC_API_KEY=x", "does not belong here"), ("runs/scenes/work/g1/train_new.py", b"x", "does not belong here"),
    ("data/yolo_v2/images/train/oi_00001_0_0.jpg", b"x", "does not belong here"), ("weights/g1.pt", b"x", "does not belong here"),
    ("src/avd/common.py", b"KEY = 'sk-" + b"ant-abc'", "a key or a local path"), ("configs/wide.yaml", b"path: /Us" + b"ers/someone/data", "a key or a local path")])
def test_foreign_files_are_refused(tmp_path, name, body, match):
    with pytest.raises(ValueError, match=match):
        pack.inspect(archive(tmp_path, {**GOOD, name: body}), CONTROL)


def test_damaged_or_unlisted_files_are_refused(tmp_path):
    listed = {n: hashlib.sha256(b).hexdigest() for n, b in GOOD.items()}
    with pytest.raises(ValueError, match="another hash"):
        pack.inspect(archive(tmp_path, {**GOOD, "data/golden.json": b"changed"}, listed), CONTROL)
    with pytest.raises(ValueError, match="differs from the content"):
        pack.inspect(archive(tmp_path, {**GOOD, "data/labels/B.json": b"{}"}, listed), CONTROL)


STAND_IN = """
import os, sys, zipfile
from pathlib import Path
step, out = sys.argv[1], Path(sys.argv[sys.argv.index("--out") + 1])
with open(out / "steps.txt", "a") as f:
    f.write(" ".join(a for a in sys.argv[1:] if a not in ("--out", str(out))) + "\\n")
print("крок", step)
if step == os.environ.get("FAILS_AT"):
    sys.exit("причина відмови")
if step == "collect":
    series = out / os.environ["SERIES"]
    series.mkdir(exist_ok=True)
    with zipfile.ZipFile(series / f"avd_kd_results_{series.name}.zip", "w") as z:
        z.writestr("summary.md", "підсумок")
"""
FULL, TRIAL = "full-" + "a" * 12, "smoke-" + "b" * 12


def start(tmp_path, *changes, **env):
    """All code cells of the notebook as one program, with a stand-in for the driver. Returns the process and the calls of the driver."""
    out, package = tmp_path / "drive", tmp_path / "drive" / "avd_kd_package.zip"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(package, "w") as z:
        z.writestr("colab/kd_train.py", STAND_IN)
    nb = nbformat.from_dict(pack.notebook(sha256(package), "a" * 64, "b" * 64))
    source = "import sys\nsys.stdout.reconfigure(encoding='utf-8')\n" + "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    for old, new in changes:
        assert source.count(old) == 1
        source = source.replace(old, new)
    (tmp_path / "notebook.py").write_text(source, encoding="utf-8")
    p = subprocess.run([sys.executable, str(tmp_path / "notebook.py")], capture_output=True, encoding="utf-8", cwd=tmp_path,
                       env={**os.environ, "AVD_OUT": str(out), "AVD_WORK": str(tmp_path / "work"), "SERIES": FULL, **env})
    calls = (out / "steps.txt").read_text().splitlines() if (out / "steps.txt").exists() else []
    return p, calls


def test_run_all_does_every_step_in_order(tmp_path):
    p, calls = start(tmp_path)
    assert p.returncode == 0, p.stderr
    assert calls == [f"{s} --seeds 0" for s in ("check", "run", "pack", "choose", "final", "collect")]
    assert f"{FULL}/avd_kd_results_{FULL}.zip" in p.stdout.splitlines()[-1]


@pytest.mark.parametrize("change, env, steps, options", [
    (("FINAL = True ", "FINAL = False "), {}, ("check", "run", "pack", "choose", "collect"), " --seeds 0"),
    (("WITH_KD = True ", "WITH_KD = False "), {}, ("check", "run", "pack", "choose", "final", "collect"), " --seeds 0 --without-kd"),
    (("SEEDS = [0] ", "SEEDS = [0, 1, 2] "), {}, ("check", "run", "pack", "choose", "final", "collect"), " --seeds 0 1 2"),
    (("SMOKE = False ", "SMOKE = True "), {"SERIES": TRIAL}, ("check", "run", "pack", "choose", "final", "collect"), " --seeds 0 --smoke")])
def test_settings_reach_the_driver(tmp_path, change, env, steps, options):
    p, calls = start(tmp_path, change, **env)
    assert p.returncode == 0 and calls == [s + options for s in steps], p.stderr


@pytest.mark.parametrize("fails_at, done", [("check", 1), ("run", 2), ("choose", 4), ("final", 5)])
def test_a_failed_step_stops_everything_after_it(tmp_path, fails_at, done):
    p, calls = start(tmp_path, FAILS_AT=fails_at)
    assert p.returncode != 0 and len(calls) == done and "причина відмови" in p.stdout and "RuntimeError" in p.stderr


def test_ukrainian_text_survives_a_foreign_locale(tmp_path):
    """Colab sometimes reports a locale that is not UTF-8. The table of the choice is Ukrainian, and it comes after hours of training."""
    p, _ = start(tmp_path, LC_ALL="en_US.ISO8859-1", LANG="en_US.ISO8859-1")
    assert p.returncode == 0 and "крок choose" in p.stdout, p.stderr


def test_a_wrong_or_missing_package_is_named(tmp_path):
    p, calls = start(tmp_path, ('PACKAGE_SHA256 = "', 'PACKAGE_SHA256 = "0'))
    assert "не від цього ноутбука" in p.stderr and calls == []
    p, calls = start(tmp_path, ('OUT.glob("avd_kd_package*.zip")', 'OUT.glob("absent*.zip")'))
    assert "покладіть avd_kd_package.zip у теку avd_kd" in p.stderr and calls == []


def test_the_right_package_is_found_next_to_an_older_one(tmp_path):
    """Google Drive may keep both files and call the new one 'avd_kd_package (1).zip'."""
    move = "import os\nos.replace(os.environ['AVD_OUT'] + '/avd_kd_package.zip', os.environ['AVD_OUT'] + '/avd_kd_package (1).zip')\n"
    move += "open(os.environ['AVD_OUT'] + '/avd_kd_package.zip', 'w').write('an older package')\n"
    p, calls = start(tmp_path, ("import sys\nsys.stdout.reconfigure", move + "import sys\nsys.stdout.reconfigure"))
    assert p.returncode == 0 and len(calls) == 6, p.stderr


def test_last_cell_looks_only_at_its_own_series(tmp_path):
    """A damaged archive of another series must not stop this one; a missing or damaged result of this series must."""
    (tmp_path / "drive" / TRIAL).mkdir(parents=True)
    (tmp_path / "drive" / TRIAL / f"avd_kd_results_{TRIAL}.zip").write_text("not an archive")
    assert start(tmp_path)[0].returncode == 0
    p, _ = start(tmp_path, SERIES="full-of-another-protocol")
    assert p.returncode == 0  # the result of the start before is still there
    (tmp_path / "drive" / FULL / f"avd_kd_results_{FULL}.zip").write_text("cut off")
    p, _ = start(tmp_path, SERIES="full-of-another-protocol")
    assert p.returncode != 0 and "BadZipFile" in p.stderr


def test_the_list_names_no_local_only_folders():
    assert not [f for f in pack.CODE_FILES if f.startswith(("runs/", "/", ".")) or "boot" in f] and all((ROOT / f).is_file() for f in pack.CODE_FILES)


def test_the_package_brings_every_module_that_the_driver_imports():
    """Followed from the driver through the package: a forgotten file would stop the notebook only after it was uploaded."""
    todo, seen = ["colab/kd_train.py"], set()
    while todo:
        f = todo.pop()
        seen.add(f)
        for node in ast.walk(ast.parse((ROOT / f).read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [f"avd.{a.name}" for a in node.names] if node.module == "avd" else [node.module]
            todo += [m for n in names if n.startswith("avd.") and (m := f"src/{n.replace('.', '/')}.py") not in seen]
    assert {f for f in seen if (ROOT / f).is_file()} <= set(pack.CODE_FILES)


@pytest.mark.skipif(not (kdrun.TILES / "images").is_dir(), reason="the tiles are not in the repository")
def test_the_steps_after_the_trainings_need_only_the_files_of_the_package(tmp_path):
    """The choice is made in Colab, where nothing but the listed files exists. Complete runs are laid out by hand, the driver does the rest."""
    work, out = tmp_path / "work", tmp_path / "drive"
    for f in pack.package_files():
        (work / f).parent.mkdir(parents=True, exist_ok=True)
        if f.startswith("data/yolo_v2/"):
            (work / f).symlink_to(ROOT / f)
        else:  # a link would lead the code back to the project
            shutil.copy(ROOT / f, work / f)
    series, golden = out / f"full-{digest(protocol(Plan()))[:12]}", load_json(GOLDEN)
    for c in TRAIN_CLIPS:
        for v in ("control", "kd"):
            run = fake_run(series, v, c)
            save_json({c: {n: {"pred": [], "scale": 1.0} for n in golden[c]}}, run / "predictions.json")
            r = load_json(run / "record.json")
            r["files"]["predictions.json"] = sha256(run / "predictions.json")
            save_json(r, run / "record.json")
    for step in ("pack", "choose", "collect"):
        p = subprocess.run([sys.executable, str(work / "colab/kd_train.py"), step, "--out", str(out)], capture_output=True, text=True, cwd=work)
        assert p.returncode == 0, p.stderr[-1500:]
    assert load_json(series / "selection.json")["winner"] == "control" and (series / f"avd_kd_results_{series.name}.zip").is_file()


def test_notebook_is_valid_plain_python_that_runs_everything_by_default():
    nb = nbformat.from_dict(pack.notebook("0" * 64, "a" * 64, "b" * 64))
    nbformat.validate(nb)
    source = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    ast.parse(source)  # no shell magics: they would hide a failed command from "Run all"
    values = {t.id: ast.literal_eval(n.value) for n in ast.parse(nb.cells[1].source).body for t in n.targets if hasattr(t, "id")}
    assert values["WITH_KD"] is True and values["FINAL"] is True and values["SEEDS"] == [0] and values["SMOKE"] is False
    assert not re.search(r"/Us(?=ers/)|github\.com|GITHUB_TOKEN|userdata", source)  # neither local paths nor access to a repository
    assert all(c.outputs == [] for c in nb.cells if c.cell_type == "code") and nb.metadata.colab.gpuType == "L4"


def test_saved_notebook_matches_the_builder_and_the_package():
    assert [p.name for p in (ROOT / "colab").glob("kd_colab*.ipynb")] == [pack.NOTEBOOK.name]
    saved = json.loads(pack.NOTEBOOK.read_text())
    h = re.search(r'PACKAGE_SHA256 = "([0-9a-f]{64})"', saved["cells"][1]["source"]).group(1)
    folder, trial = re.search(r'FULL, TRIAL = "full-([0-9a-f]{12})", "smoke-([0-9a-f]{12})"', saved["cells"][1]["source"]).groups()
    assert saved == json.loads(json.dumps(pack.notebook(h, folder, trial)))
    if pack.PACKAGE.is_file():  # the archive itself is not in git
        assert sha256(pack.PACKAGE) == h
        assert json.loads(zipfile.ZipFile(pack.PACKAGE).read("MANIFEST.json"))["protocol_id"].startswith(folder)
