"""The whole path of the paired series on this computer in a few minutes, as a test of the machinery (SMOKE): its numbers mean nothing.

Runs the real notebook cell by cell in a kernel, from the real package unpacked into an empty folder: check, 8 trainings, choice, final training,
one file with the results. Then the steps at home with this file: merge_kd.py --trial and import_final.py. Then the notebook once more: everything
complete must be recognised, nothing may be trained or rewritten. Then the final training and the import for the other outcome of the choice. The
folder of a full series stands next to the trial all the time and must stay as it was.
Needs models/yolo26x.pt. What it cannot show: Google Drive, the GPU of Colab, its versions, real run times.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent


def execute(out: Path, work: Path, name: str, **env) -> str:
    """Runs the notebook to the end or raises; returns the text it printed and keeps it in <name>.txt."""
    nb = nbformat.read(ROOT / "colab" / "kd_colab.ipynb", as_version=4)
    nbformat.validate(nb)
    os.environ.update({"AVD_OUT": str(out), "AVD_WORK": str(work), "AVD_SMOKE": "1", "AVD_TEACHER": str(ROOT / "models" / "yolo26x.pt"), **env})
    t = time.time()
    try:
        NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(out)}}).execute()
    finally:
        text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs)
        (out.parent / f"{name}.txt").write_text(text)
    print(f"{name}: every cell ran, {time.time() - t:.0f} s", flush=True)
    return text


def script(name: str, *args):
    r = subprocess.run([sys.executable, str(ROOT / "src" / name), *map(str, args)], capture_output=True, text=True)
    print(r.stdout[-900:], r.stderr[-900:] if r.returncode else "", flush=True)
    if r.returncode:
        raise SystemExit(f"{name} failed")


def state(files) -> dict:
    return {f: (f.read_bytes(), f.stat().st_mtime_ns) for f in files}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=Path, required=True, help="an empty folder for everything that is made")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    d = a.folder.resolve()
    d.mkdir(parents=True, exist_ok=True)
    if any(d.iterdir()):
        raise SystemExit(f"{d} is not empty")
    drive, work = d / "drive", d / "work"
    drive.mkdir()
    shutil.copy(ROOT / "colab" / "avd_kd_package.zip", drive)
    # A stand-in for a full series that was begun in the same folder of Google Drive before the trial
    full = f"full-{json.loads(zipfile.ZipFile(drive / 'avd_kd_package.zip').read('MANIFEST.json'))['protocol_id'][:12]}"
    guarded = [drive / full / f for f in ("runs/control_noA_s0/record.json", "check_partall/check.json", f"kd_partall_{full}.zip", "selection.json",
                                          f"avd_kd_results_{full}.zip")]
    for f in guarded:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"a file of the full series: {f.name}")
    untouched = state(guarded)

    first = execute(drive, work, "first_start", AVD_DEVICE=a.device)
    if first.count("complete and checked") != 8 or "the final detector" not in first:
        raise SystemExit("the first start did not make 8 runs and the final detector")
    series = next(p for p in drive.glob("smoke-*") if p.is_dir())
    result = series / f"avd_kd_results_{series.name}.zip"
    script("merge_kd.py", result, "--trial", "--out", d / "merged")
    script("import_final.py", result, "--selection", d / "merged" / "selection.json", "--weights", d / "weights" / "trial.pt", "--out", d / "final",
           "--device", a.device)

    before = state(f for f in series.rglob("*") if f.is_file())
    again = execute(drive, work, "second_start", AVD_DEVICE=a.device)
    if again.count("complete, skipped") != 8 or "nothing to check" not in again or before != state(f for f in series.rglob("*") if f.is_file()):
        raise SystemExit("the second start trained or rewrote something")
    if untouched != state(guarded):
        raise SystemExit("the trial has changed the folder of the full series")
    choice = json.loads((d / "merged/selection.json").read_text())

    # Models of a trial find nothing, so the simpler variant always wins. The other outcome gets its choice by hand, in a folder of its own.
    other = d / "drive_other" / series.name
    other.mkdir(parents=True)
    winner = {"control": "kd", "kd": "control"}[choice["winner"]]
    (other / "selection.json").write_text(json.dumps(choice | {"winner": winner, "conf": 0.01}))
    subprocess.run([sys.executable, str(work / "colab" / "kd_train.py"), "final", "--smoke", "--out", str(other.parent), "--device", a.device, "--workers", "0",
                    "--teacher", str(ROOT / "models" / "yolo26x.pt")], check=True)
    script("import_final.py", other / f"kd_final_{winner}_{series.name}.zip", "--selection", other / "selection.json", "--weights", d / "weights" / f"{winner}.pt",
           "--out", d / f"final_{winner}", "--device", a.device)
    report = {"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "device": a.device, "trial_protocol_id": choice["protocol_id"], "winner": choice["winner"],
              "steps": ["kd_colab: check, 8 trainings, choice, final training, one file", "merge_kd --trial: the same choice at home", "import_final",
                        "kd_colab again: nothing trained, nothing rewritten", "the full series in the same folder is unchanged",
                        f"final training and import_final for the other outcome: {winner}"]}
    (d / "report.json").write_text(json.dumps(report, indent=1))
    print("THE WHOLE PATH WORKS ON THIS COMPUTER; this is not a run in Colab")


if __name__ == "__main__":
    main()
