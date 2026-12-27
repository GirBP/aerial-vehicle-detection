"""Step 3: which training setting carries over to clips the model has not seen (variants in avd/crossval.py).

From the root of the unpacked bundle:
  PYTHONPATH=src python colab/step3_variants.py --out "/content/drive/MyDrive/Colab Notebooks/step3_results"

Stage 1 trains every variant once (seed 0) with each training clip held out in turn; `base` is taken from the trainings of
step 2 that come with the bundle. Stage 2 trains the best variant other than `base` with seeds 1 and 2, so that its gain over
`base` can be checked against the spread between seeds. Every finished training is saved to --out at once and skipped on the
next start, so an interrupted session continues where it stopped. The eval clip is not used.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from avd.common import CONFIGS, ROOT, TRAIN_CLIPS, load_json, save_json
from avd.crossval import VARIANTS, make_fold, run_name, summarize_variants, variants_text, with_views
from avd.detector import TRAIN_ARGS, check_budget, golden_frames

JOBS = ROOT / "jobs"
REUSE = ROOT / "results" / "colab" / "step2_results" / "predictions"


def train_one(a):
    """Child process: one variant, one held-out clip, one seed."""
    from ultralytics import YOLO
    v, s = VARIANTS[a.variant], a.seeds[0]
    name, t = run_name(a.held_out, a.epochs, s, a.variant), time.time()
    job, out = JOBS / name, Path(a.out)
    print(f"{name}: {make_fold(ROOT / 'data' / v['tiles'], job / 'ds', a.held_out, v['rotate'])} tiles", flush=True)
    model = YOLO(str(CONFIGS / f"{a.arch}.yaml"))
    check_budget(model.model)
    model.train(data=str(job / "ds" / "data.yaml"), epochs=a.epochs, batch=a.batch, device=a.device, project=str(job), name="run", exist_ok=True,
                seed=s, workers=a.workers, cache="ram", val=False, verbose=False,
                **{**TRAIN_ARGS, **v["args"], "close_mosaic": min(TRAIN_ARGS["close_mosaic"], a.epochs - 1)})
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


def done(a, key) -> bool:
    return (Path(a.out) / "predictions" / f"{run_name(key[1], a.epochs, key[2], key[0])}.json").exists()


def epochs_done(name: str) -> int:
    f = JOBS / name / "run" / "results.csv"
    return max(len(f.read_text().splitlines()) - 1, 0) if f.exists() else 0


def run_all(todo: list, a) -> list:
    """todo: (variant, held-out clip, seed). Runs at most a.jobs at a time; returns those that failed."""
    todo, live, failed, shown = list(todo), {}, [], time.time()
    workers = max(1, min(4, (os.cpu_count() or 2) // a.jobs))
    name = lambda k: run_name(k[1], a.epochs, k[2], k[0])  # noqa: E731
    try:
        while todo or live:
            while todo and len(live) < a.jobs:
                key = todo.pop(0)
                shutil.rmtree(JOBS / name(key), ignore_errors=True)
                cmd = [sys.executable, __file__, "--variant", key[0], "--held-out", key[1], "--seeds", str(key[2]), "--epochs", str(a.epochs),
                       "--out", a.out, "--arch", a.arch, "--batch", str(a.batch), "--device", a.device, "--workers", str(workers)]
                log = open(Path(a.out) / "logs" / f"{name(key)}.log", "w")
                live[key] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, time.time())
                print(f"start  {name(key)}", flush=True)
            time.sleep(2)
            for key, (p, log, t) in list(live.items()):
                if p.poll() is None:
                    continue
                log.close()
                del live[key]
                print(f"{'ready ' if p.returncode == 0 else 'FAILED'} {name(key)}  {(time.time() - t) / 60:.1f} min", flush=True)
                if p.returncode != 0:
                    failed.append(key)
            if live and time.time() - shown > 120:
                shown = time.time()
                print("   epochs: " + ", ".join(f"{name(k)} {epochs_done(name(k))}/{a.epochs}" for k in live) + f" | waiting: {len(todo)}", flush=True)
    finally:  # the cell was stopped: do not leave trainings on the GPU
        for p, log, _ in live.values():
            p.terminate()
            log.close()
    return failed


def report(a) -> dict:
    out = Path(a.out)
    frames = {}
    for v in VARIANTS:
        for c in TRAIN_CLIPS:
            for s in (0, 1, 2):
                f = out / "predictions" / f"{run_name(c, a.epochs, s, v)}.json"
                if f.exists():
                    frames[v, c, s] = with_views(load_json(f), c)
    s = summarize_variants(frames, [0, 1, 2])
    if s["rows"]:
        save_json(s, out / "summary.json")
        (out / "summary.txt").write_text(variants_text(s) + "\n")
        print("\n" + variants_text(s) + "\n", flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="wide")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    ap.add_argument("--jobs", type=int, default=3, help="trainings at a time; one needs about 6 GB of GPU memory")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=str(ROOT / "step3_results"))
    ap.add_argument("--report", action="store_true", help="only summarize the finished trainings in --out")
    ap.add_argument("--variant", choices=list(VARIANTS), help=argparse.SUPPRESS)
    ap.add_argument("--held-out", choices=TRAIN_CLIPS, help=argparse.SUPPRESS)
    ap.add_argument("--seeds", type=int, nargs=1, default=[0], help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int, default=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.held_out:
        return train_one(a)
    a.out = str(Path(a.out).resolve())
    if a.report:
        return report(a)
    import torch
    import ultralytics  # noqa: F401  (creates the settings file once, before the parallel processes start)
    if a.device.isdigit() and not torch.cuda.is_available():
        raise SystemExit("No GPU: Runtime -> Change runtime type -> L4")
    for d in ("weights", "train", "logs", "predictions"):
        (Path(a.out) / d).mkdir(parents=True, exist_ok=True)
    cfg, f = dict(arch=a.arch, batch=a.batch, epochs=a.epochs), Path(a.out) / "config.json"
    if f.exists() and load_json(f) != cfg:
        raise SystemExit(f"{a.out} holds results with other settings {f.read_text()}: choose another --out")
    save_json(cfg, f)
    if a.arch == "wide" and a.batch == 12 and REUSE.exists():  # the setting of step 2: its trainings are the base variant
        for p in REUSE.glob(f"no?_e{a.epochs}_s?.json"):
            if not (Path(a.out) / "predictions" / p.name).exists():
                shutil.copy(p, Path(a.out) / "predictions" / p.name)
    t, failed = time.time(), []
    todo = [(v, c, 0) for v in a.variants for c in TRAIN_CLIPS]
    todo = [k for k in todo if not done(a, k)]
    print(f"stage 1: every variant once, {len(todo)} trainings to do", flush=True)
    failed += run_all(run_all(todo, a), a)  # a failed training gets one more try
    s = report(a)
    best = next((v for v in s["order"] if v != "base"), None)
    if best:
        todo = [k for k in ((best, c, seed) for seed in (1, 2) for c in TRAIN_CLIPS) if not done(a, k)]
        print(f"stage 2: {best} with seeds 1 and 2, {len(todo)} trainings to do", flush=True)
        failed += run_all(run_all(todo, a), a)
        report(a)
    print(f"took {(time.time() - t) / 60:.1f} min", flush=True)
    for k in failed:
        print(f"\nFAILED {run_name(k[1], a.epochs, k[2], k[0])}, end of the log:\n"
              + (Path(a.out) / "logs" / f"{run_name(k[1], a.epochs, k[2], k[0])}.log").read_text()[-1500:])


if __name__ == "__main__":
    main()
