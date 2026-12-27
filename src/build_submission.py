"""Copy the material of the submission into dist/submission by an explicit list, and refuse keys, local paths and private notes in it.

  build_submission.py            a local copy to look at and to test; nothing is sent anywhere
  build_submission.py --final    also demands what the task asks to send: weights, table, frames with predictions, video

The copy is what a reviewer would clone. Videos, frames and tiles are not in it: docs/running.md tells how to make them again.
"""
import argparse
import re
import shutil
from pathlib import Path

from avd.common import RESULTS, ROOT, load_json

OUT = ROOT / "dist" / "submission"
LIST = ["README.md", "CONTRIBUTING.md", "requirements.txt", "pyproject.toml", ".gitignore", ".github/workflows/ci.yml", "configs/*.yaml", "configs/control.json",
        "index.html", ".nojekyll", "site/*", "site/frames/*.jpg", "data/frames/*/meta.json",
        "src/*.py", "src/*.html", "src/start_editor.sh", "src/avd/*.py", "tests/*.py",
        "colab/kd_colab.ipynb", "colab/kd_train.py", "colab/try_locally.py", "colab/requirements-colab.txt",
        "colab/accelerator_bench.ipynb", "results/accelerator_bench.json", "results/colab/result_bench.json",
        "colab/step1_select.py", "colab/step2_crossval.py", "colab/step3_variants.py", "colab/step1.ipynb", "colab/step2.ipynb", "colab/step3.ipynb",
        "results/colab/step*_results/summary.*", "results/colab/step*_results/predictions/*.json", "results/step2_miss_by_size.txt",
        "data/golden.json", "data/labels/*.json", "data/labels_obb/*.json", "data/labels_raw/*.json", "data/labels_auto/*.json", "data/review/*.json",
        "data/review/history/*.jsonl", "data/review/recheck/*.json", "data/review/decide_eval2/items.json",
        "data/tracks/eval.json", "data/tracks/eval2.json",
        "docs/labels.md", "docs/kd_protocol.md", "docs/distance.md", "docs/running.md", "docs/experiments.md", "docs/llm_labeling.md", "docs/img/*.jpg",
        "results/sources.json", "results/quoted_ap.json", "results/size_limits.json", "results/label_accounting.json",
        "results/label_accounting.md", "results/labels_auto.json", "results/labels_auto_eval.json",
        "results/rescored_history.txt", "results/rescored_history.json", "results/kd_check/*.json", "results/kd/selection.json", "results/kd/summary.md",
        "results/kd/runs/*/record.json", "results/kd/runs/*/epochs.json", "results/kd/runs/*/predictions.json",
        "results/final/*.json", "results/final/table.md", "results/final/analysis.md",
        "results/protocol.json", "results/reference_audit.json", "results/validation.json",
        "docs/evidence.md", "experiment.py", "report.py", "colab/final/*",
        "experiments/README.md", "experiments/*/*", "experiments/*/*/*", "colab/final/overlay/*.py", "results/track_study/*.json",
        "results/comparisons/*.*", "results/comparisons/*/*.json", "results/comparisons/*/predictions/*.json", "results/comparisons/lovo/*/*.json",
        "results/training/*/*.json", "results/training/*/results.csv", "weights/control.pt", "weights/m_then_x.pt", "weights/g1.pt",
        "results/final/predictions/*.json", "results/final/predictions_dense/*.json", "results/final/demo/*",
        "weights/vehicle_wide.pt"]
FINAL = ["weights/vehicle_wide.pt", "data/tracks/eval.json", "data/tracks/eval2.json", "results/final/model.json",
         "results/final/decision.json", "results/final/metrics.json", "results/final/ttfd.json", "results/final/table.md",
         "results/final/demo/eval.mp4", "results/final/demo/eval_stills.json"]
FORBIDDEN = {"a key": re.compile(rb"sk-ant-[A-Za-z0-9]|ghp_[A-Za-z0-9]{8}|github_pat_[A-Za-z0-9]|AKIA[0-9A-Z]{16}"),
             "a local path": re.compile(rb"/Users/[a-z]|/private/(tmp|var)/"), "an e-mail address": re.compile(rb"[\w.]+@[\w-]+\.(edu|org|com|ua)\b")}
TEXT = {".py", ".md", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".txt", ".html", ".sh", ".ipynb"}
MAX_MB = 50


def files() -> list[Path]:
    return sorted({p for pattern in LIST for p in ROOT.glob(pattern) if p.is_file() and p.name != ".DS_Store"})


def problems(paths: list[Path], root: Path) -> list[str]:
    out = []
    for p in paths:
        name = p.relative_to(root).as_posix()
        if p.stat().st_size > MAX_MB * 2**20:
            out.append(f"{name}: larger than {MAX_MB} MB")
        if p.suffix in TEXT:
            body = p.read_bytes()
            out += [f"{name}: {what} inside: {m.group(0)[:60]!r}" for what, r in FORBIDDEN.items() if (m := r.search(body)) and name != "src/build_submission.py"]
    return out


def unlink_missing(root: Path) -> list[str]:
    """In the copy, a link to a file that stays on the author's computer becomes plain text; returns what was changed."""
    out = []
    for f in [root / "README.md", *(root / "docs").glob("*.md")]:
        def fix(m, f=f):
            if (f.parent / m.group(2)).exists():
                return m.group(0)
            out.append(f"{f.relative_to(root)} -> {m.group(2)}")
            return f"{m.group(1)} (поза репозиторієм)"
        f.write_text(re.sub(r"(?<!!)\[([^\]]+)\]\((?!https?:|#|mailto:)([^)#]+)\)", fix, f.read_text()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    paths = files()
    wrong = problems(paths, ROOT)
    if a.final:
        wrong += [f"{f}: missing" for f in FINAL if not (ROOT / f).is_file()]
        if not wrong and load_json(RESULTS / "final" / "metrics.json")["clips"].keys() != {"eval", "eval2", "all"}:
            wrong.append("results/final/metrics.json is not the measurement of both control clips")
    if wrong:
        raise SystemExit("the submission is not built:\n  " + "\n  ".join(wrong))
    shutil.rmtree(OUT, ignore_errors=True)
    for p in paths:
        to = OUT / p.relative_to(ROOT)
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, to)
    links = unlink_missing(OUT)
    print(f"{OUT}: {len(paths)} files, {sum(p.stat().st_size for p in paths) / 1e6:.1f} MB")
    print(f"links to files that are not in the copy became plain text: {len(links)}")
    for x in links:
        print("  " + x)


if __name__ == "__main__":
    main()
