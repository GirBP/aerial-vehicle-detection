"""Step 1: choose the architecture. Trains every candidate with several seeds, several trainings at a time on one GPU,
then scores all weights on the hand-checked golden frames (training clips only; the eval clip is not in the bundle).

python step1_select.py --out "/content/drive/MyDrive/Colab Notebooks/step1_results"

Settings are those of src/train.py (batch 12, 40 epochs, no AMP). Finished trainings are copied to --out at once and
skipped when the script is started again, so an interrupted session continues where it stopped.
"""
import argparse
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALL = ["tiny", "ctx", "ctx_p5", "wide", "p2p3"]
LIMIT = 500_000


def train_one(a):
    """Child process: one architecture, one seed."""
    from ultralytics import YOLO
    name = f"{a.arch}_s{a.seed}"
    job = HERE / "jobs" / name
    shutil.rmtree(job, ignore_errors=True)
    # own copy of the dataset (hard links): parallel trainings would otherwise write the same label cache file
    shutil.copytree(HERE / "data" / "yolo_holdout", job / "ds", copy_function=os.link)
    (job / "data.yaml").write_text(f"path: {job / 'ds'}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n")
    model = YOLO(str(HERE / "configs" / f"{a.arch}.yaml"))
    n = sum(p.numel() for p in model.model.parameters())
    assert n < LIMIT, f"{a.arch}: {n:,} parameters, over the 500k budget"
    t = time.time()
    model.train(data=str(job / "data.yaml"), imgsz=640, epochs=a.epochs, batch=a.batch, device=a.device, project=str(job),
                name="run", exist_ok=True, pretrained=False, seed=a.seed, workers=a.workers, cache="ram", amp=False, scale=0.5,
                mosaic=1.0, close_mosaic=min(5, a.epochs - 1), fliplr=0.5, flipud=0.5, degrees=0.0, patience=0, plots=False,
                val=False, verbose=False, fraction=a.fraction)
    # Ultralytics silently halves the batch when memory runs out: such a run is not comparable with the others
    assert model.trainer.batch_size == a.batch, f"out of memory: batch became {model.trainer.batch_size}"
    out = Path(a.out)
    shutil.copy(job / "run" / "results.csv", out / "train" / f"{name}.csv")
    tmp = out / "weights" / f"{name}.part"
    shutil.copy(job / "run" / "weights" / "last.pt", tmp)
    tmp.rename(out / "weights" / f"{name}.pt")  # the .pt appears only when it is complete
    print(f"DONE {name} {time.time() - t:.0f} s")


def epochs_done(name):
    f = HERE / "jobs" / name / "run" / "results.csv"
    return max(len(f.read_text().splitlines()) - 1, 0) if f.exists() else 0


def pool(todo, jobs, a):
    """Run the trainings, at most `jobs` at a time; return the names that failed."""
    todo, live, failed, t_print = list(todo), {}, [], time.time()
    workers = max(1, min(4, (os.cpu_count() or 2) // jobs))
    try:
        while todo or live:
            while todo and len(live) < jobs:
                arch, seed = todo.pop(0)
                name = f"{arch}_s{seed}"
                log = open(Path(a.out) / "logs" / f"{name}.log", "w")
                shutil.rmtree(HERE / "jobs" / name, ignore_errors=True)
                cmd = [sys.executable, str(HERE / "step1_select.py"), "--child", "--arch", arch, "--seed", str(seed), "--out", a.out,
                       "--epochs", str(a.epochs), "--batch", str(a.batch), "--workers", str(workers), "--device", a.device,
                       "--fraction", str(a.fraction)]
                live[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, time.time(), (arch, seed))
                print(f"start  {name}", flush=True)
            time.sleep(2)
            for name, (p, log, t, key) in list(live.items()):
                if p.poll() is None:
                    continue
                log.close()
                del live[name]
                ok = p.returncode == 0 and (Path(a.out) / "weights" / f"{name}.pt").exists()
                print(f"{'ready ' if ok else 'FAILED'} {name}  {(time.time() - t) / 60:.1f} min", flush=True)
                if not ok:
                    failed.append(key)
            if live and time.time() - t_print > 30:
                t_print = time.time()
                print("   epochs: " + ", ".join(f"{n} {epochs_done(n)}/{a.epochs}" for n in live) + f" | waiting: {len(todo)}", flush=True)
    finally:  # the cell was stopped: do not leave trainings on the GPU
        for p, log, _, _ in live.values():
            p.terminate()
            log.close()
    return failed


def report(a, names):
    out = Path(a.out)
    weights = [str(out / "weights" / f"{n}.pt") for n in names]
    subprocess.run([sys.executable, str(HERE / "src" / "eval_golden.py"), "--device", a.device, "--out", str(out / "golden_all.json"),
                    "--weights", *weights], check=True, cwd=HERE / "src")
    res = {Path(k).stem: v for k, v in json.loads((out / "golden_all.json").read_text()).items()}
    rows = []
    for arch in a.archs:
        r = [res[n] for n in names if n.rsplit("_s", 1)[0] == arch]
        if not r:
            continue
        col = {"AP": [x["ap"] for x in r], "F1": [x["f1"] for x in r], "conf": [x["conf"] for x in r]}
        for b, s in (("0-200m", "near"), ("200-400m", "far")):
            col[f"rate_{s}"] = [x["bands"][b]["detection_rate"] for x in r]
            col[f"prec_{s}"] = [x["bands"][b]["precision"] or 0.0 for x in r]
        rows.append(dict(arch=arch, params=r[0]["params"], runs=len(r), mean={k: round(st.mean(v), 4) for k, v in col.items()},
                         sd={k: round(st.stdev(v), 4) if len(v) > 1 else None for k, v in col.items()}, values=col))
    rows.sort(key=lambda x: -x["mean"]["AP"])
    lines = ["arch    params  runs  AP mean +- sd     F1 mean +- sd     0-200 m rate/prec  200-400 m rate/prec"]
    for x in rows:
        m, s = x["mean"], x["sd"]
        lines.append(f"{x['arch']:7s} {x['params']:6d} {x['runs']:4d}   {m['AP']:.3f} +- {s['AP'] or 0:.3f}   {m['F1']:.3f} +- {s['F1'] or 0:.3f}"
                     f"      {m['rate_near']:.2f} / {m['prec_near']:.2f}        {m['rate_far']:.2f} / {m['prec_far']:.2f}")
    if len(rows) > 1 and min(rows[0]["runs"], rows[1]["runs"]) > 1:
        p, q = rows[0], rows[1]
        gap, se = p["mean"]["AP"] - q["mean"]["AP"], (p["sd"]["AP"] ** 2 / p["runs"] + q["sd"]["AP"] ** 2 / q["runs"]) ** 0.5
        lines.append(f"\nbest by mean AP: {p['arch']}, ahead of {q['arch']} by {gap:.3f} (standard error of the difference {se:.3f}): "
                     + ("a clear difference" if gap > 2 * se else "NOT a clear difference, within the spread between seeds"))
    text = "\n".join(lines)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n")
    (out / "summary.json").write_text(json.dumps(dict(epochs=a.epochs, batch=a.batch, seeds=a.seeds, rows=rows), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="+", default=["ctx", "wide", "ctx_p5"], choices=ALL)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=3, help="trainings at a time; one needs about 6 GB of GPU memory")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default="0")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training images, for a quick check")
    ap.add_argument("--out", default=str(HERE / "step1_results"))
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--arch", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int, default=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return train_one(a)
    import torch
    import ultralytics  # noqa: F401  (creates the settings file once, before the parallel processes start)
    if a.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("No GPU: Runtime -> Change runtime type -> L4")
    a.out = str(Path(a.out).resolve())
    for d in ("weights", "train", "logs"):
        (Path(a.out) / d).mkdir(parents=True, exist_ok=True)
    cfg = dict(epochs=a.epochs, batch=a.batch, fraction=a.fraction)
    f = Path(a.out) / "config.json"
    if f.exists() and json.loads(f.read_text()) != cfg:
        raise SystemExit(f"{a.out} holds results with other settings {f.read_text()}: choose another --out")
    f.write_text(json.dumps(cfg))
    plan = [(arch, s) for s in a.seeds for arch in a.archs]
    todo = [(arch, s) for arch, s in plan if not (Path(a.out) / "weights" / f"{arch}_s{s}.pt").exists()]
    print(f"trainings: {len(plan)}, already done: {len(plan) - len(todo)}, at a time: {a.jobs}", flush=True)
    t = time.time()
    failed = pool(todo, a.jobs, a)
    if failed:
        print("retrying the failed trainings one at a time", flush=True)
        failed = pool(failed, 1, a)
    print(f"training took {(time.time() - t) / 60:.1f} min", flush=True)
    for arch, s in failed:
        log = (Path(a.out) / "logs" / f"{arch}_s{s}.log").read_text()
        print(f"\nFAILED {arch}_s{s}, end of the log:\n{log[-1500:]}")
    names = [f"{arch}_s{s}" for arch, s in plan if (Path(a.out) / "weights" / f"{arch}_s{s}.pt").exists()]
    if names:
        report(a, names)


if __name__ == "__main__":
    main()
