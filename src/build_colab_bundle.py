"""Pack what a Colab step needs into colab/colab_step<N>.zip, with the same folder layout as the project.

  --step 2  data and code for colab/step2.ipynb; needs data/yolo_all (build_dataset_auto.py without --holdout)
  --step 3  data for colab/step3.ipynb, which takes the code from GitHub; needs data/yolo_all and data/yolo_all_nopaint
            (build_dataset_auto.py --no-paint) and the trainings of step 2 from results/colab/step2_results/predictions
The eval clip is not included.
"""
import argparse
import subprocess
import zipfile

from avd.common import EVAL_CLIPS, FRAMES, GOLDEN, LABELS, ROOT, TRAIN_CLIPS, load_json

TILE_SETS = {2: ["yolo_all"], 3: ["yolo_all", "yolo_all_nopaint"]}


def bundle_files(step: int = 2) -> list:
    golden = load_json(GOLDEN)
    files = [GOLDEN]
    if step == 2:  # step2.ipynb takes the code from the archive; since step 3 the notebooks clone it from GitHub
        files += [ROOT / "colab" / "step2_crossval.py", *(ROOT / "configs").glob("*.yaml"), *(ROOT / "src" / "avd").glob("*.py")]
    files += [LABELS / f"{c}.json" for c in TRAIN_CLIPS] + [FRAMES / c / n for c in TRAIN_CLIPS for n in golden[c]]
    files += [FRAMES / c / "meta.json" for c in TRAIN_CLIPS]
    for tiles in TILE_SETS[step]:
        if not (ROOT / "data" / tiles).exists():
            raise SystemExit(f"data/{tiles} is missing: build it with build_dataset_auto.py")
        for kind, ext in (("images", "jpg"), ("labels", "txt")):
            files += (ROOT / "data" / tiles / kind / "train").glob(f"*.{ext}")
    if step == 3:
        files += (ROOT / "results" / "colab" / "step2_results" / "predictions").glob("no?_e40_s?.json")
    return sorted(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, choices=sorted(TILE_SETS), default=2)
    step = ap.parse_args().step
    OUT, TOP = ROOT / "colab" / f"colab_step{step}.zip", f"colab_step{step}"
    files = bundle_files(step)
    leaked = [f for f in files if f.parent.name in EVAL_CLIPS or f.name.split("_")[0] in EVAL_CLIPS or f.stem in EVAL_CLIPS]
    if leaked:
        raise ValueError(f"files of the eval clip in the bundle: {leaked[:3]}")
    with zipfile.ZipFile(OUT, "w") as z:
        for f in files:
            z.write(f, f"{TOP}/{f.relative_to(ROOT)}", zipfile.ZIP_STORED if f.suffix == ".jpg" else zipfile.ZIP_DEFLATED)
        commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        z.writestr(f"{TOP}/VERSION", commit + "\n")
    print(f"{OUT.relative_to(ROOT)}: {len(files)} files, {OUT.stat().st_size / 1e6:.0f} MB, built from version {commit}")


if __name__ == "__main__":
    main()
