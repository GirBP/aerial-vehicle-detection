"""Step 2: how long to train `wide` and which confidence threshold to use, measured on clips the model has not seen (see avd/crossval.py).

From the root of the unpacked bundle:
  PYTHONPATH=src python colab/step2_crossval.py --out "/content/drive/MyDrive/Colab Notebooks/step2_results"

Trainings go seed by seed and a summary is printed after each complete seed. Every finished training is saved to --out at once
and skipped on the next start, so an interrupted session continues where it stopped.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from avd.common import CONFIGS, ROOT, TRAIN_CLIPS, load_json, save_json
from avd.crossval import as_text, complete_seeds, make_fold, run_name, summarize, with_views
from avd.detector import TRAIN_ARGS, check_budget, golden_frames

JOBS = ROOT / "jobs"
TILES = ROOT / "data" / "yolo_all"


def train_one(a):
    """Child process: one held-out clip, one training length, one seed."""
    from ultralytics import YOLO
    name, t = run_name(a.held_out, a.epochs[0], a.seeds[0]), time.time()
    job, out = JOBS / name, Path(a.out)
    print(f"{name}: {make_fold(TILES, job / 'ds', a.held_out)} tiles", flush=True)
    model = YOLO(str(CONFIGS / f"{a.arch}.yaml"))
    check_budget(model.model)
    model.train(data=str(job / "ds" / "data.yaml"), epochs=a.epochs[0], batch=a.batch, device=a.device, project=str(job), name="run", exist_ok=True,
                seed=a.seeds[0], workers=a.workers, cache="ram", val=False, verbose=False, fraction=a.fraction,
                **{**TRAIN_ARGS, "close_mosaic": min(TRAIN_ARGS["close_mosaic"], a.epochs[0] - 1)})
    if model.trainer.batch_size != a.batch:  # Ultralytics halves the batch when memory runs out: not comparable with the others
        raise RuntimeError(f"out of memory: batch became {model.trainer.batch_size}")
    last = job / "run" / "weights" / "last.pt"
    frames = golden_frames(YOLO(str(last)), a.held_out, a.device)
    shutil.copy(job / "run" / "results.csv", out / "train" / f"{name}.csv")
    shutil.copy(last, out / "weights" / f"{name}.pt")
    tmp = out / "predictions" / f"{name}.part"
    save_json(frames, tmp)
    tmp.rename(tmp.with_suffix(".json"))  # appears last and only when complete: this file marks the training as done
    shutil.rmtree(job / "ds")
    print(f"DONE {name} {time.time() - t:.0f} s")


def epochs_done(name: str) -> int:
    f = JOBS / name / "run" / "results.csv"
    return max(len(f.read_text().splitlines()) - 1, 0) if f.exists() else 0


def run_all(todo: list, a) -> list:
    """Run the trainings, at most a.jobs at a time; returns those that failed."""
    todo, live, failed, shown = list(todo), {}, [], time.time()
    workers = max(1, min(4, (os.cpu_count() or 2) // a.jobs))
    try:
        while todo or live:
            while todo and len(live) < a.jobs:
                clip, e, s = key = todo.pop(0)
                name = run_name(*key)
                shutil.rmtree(JOBS / name, ignore_errors=True)
                cmd = [sys.executable, __file__, "--held-out", clip, "--epochs", str(e), "--seeds", str(s), "--out", a.out, "--arch", a.arch,
                       "--batch", str(a.batch), "--device", a.device, "--workers", str(workers), "--fraction", str(a.fraction)]
                log = open(Path(a.out) / "logs" / f"{name}.log", "w")
                live[key] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, time.time())
                print(f"start  {name}", flush=True)
            time.sleep(2)
            for key, (p, log, t) in list(live.items()):
                if p.poll() is None:
                    continue
                log.close()
                del live[key]
                ok = p.returncode == 0
                print(f"{'ready ' if ok else 'FAILED'} {run_name(*key)}  {(time.time() - t) / 60:.1f} min", flush=True)
                if not ok:
                    failed.append(key)
            if live and time.time() - shown > 60:
                shown = time.time()
                print("   epochs: " + ", ".join(f"{run_name(*k)} {epochs_done(run_name(*k))}/{k[1]}" for k in live) + f" | waiting: {len(todo)}", flush=True)
    finally:  # the cell was stopped: do not leave trainings on the GPU
        for p, log, _ in live.values():
            p.terminate()
            log.close()
    return failed


def report(a):
    out = Path(a.out)
    files = {(c, e, s): out / "predictions" / f"{run_name(c, e, s)}.json" for c in TRAIN_CLIPS for e in a.epochs for s in a.seeds}
    frames = {k: with_views(load_json(f), k[0]) for k, f in files.items() if f.exists()}
    seeds = complete_seeds(frames, a.epochs, a.seeds)
    if not seeds:
        return
    s = summarize(frames, a.epochs, seeds)
    save_json(s, out / "summary.json")
    (out / "summary.txt").write_text(as_text(s) + "\n")
    print("\n" + as_text(s) + "\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="wide")
    ap.add_argument("--epochs", nargs="+", type=int, default=[40, 100])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=3, help="trainings at a time; one needs about 6 GB of GPU memory")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default="0")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training images, for a quick check")
    ap.add_argument("--out", default=str(ROOT / "step2_results"))
    ap.add_argument("--report", action="store_true", help="only summarize the finished trainings in --out")
    ap.add_argument("--held-out", choices=TRAIN_CLIPS, help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int, default=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.held_out:
        return train_one(a)
    if a.report:
        a.epochs = sorted(a.epochs)
        return report(a)
    import torch
    import ultralytics  # noqa: F401  (creates the settings file once, before the parallel processes start)
    if a.device.isdigit() and not torch.cuda.is_available():
        raise SystemExit("No GPU: Runtime -> Change runtime type -> L4")
    a.epochs, a.out = sorted(a.epochs), str(Path(a.out).resolve())
    for d in ("weights", "train", "logs", "predictions"):
        (Path(a.out) / d).mkdir(parents=True, exist_ok=True)
    cfg, f = dict(arch=a.arch, batch=a.batch, fraction=a.fraction), Path(a.out) / "config.json"
    if f.exists() and load_json(f) != cfg:
        raise SystemExit(f"{a.out} holds results with other settings {f.read_text()}: choose another --out")
    save_json(cfg, f)
    t, failed = time.time(), []
    for s in a.seeds:
        # long trainings first: the short ones fill the gaps at the end
        todo = [(c, e, s) for e in reversed(a.epochs) for c in TRAIN_CLIPS if not (Path(a.out) / "predictions" / f"{run_name(c, e, s)}.json").exists()]
        print(f"seed {s}: {len(todo)} trainings to do", flush=True)
        failed += run_all(run_all(todo, a), a)  # a failed training gets one more try
        report(a)
    print(f"took {(time.time() - t) / 60:.1f} min", flush=True)
    for k in failed:
        print(f"\nFAILED {run_name(*k)}, end of the log:\n" + (Path(a.out) / "logs" / f"{run_name(*k)}.log").read_text()[-1500:])


if __name__ == "__main__":
    main()
