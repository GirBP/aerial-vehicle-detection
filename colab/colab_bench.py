"""Training speed and full training of the detector on a Google Colab GPU.

python colab_bench.py            # short speed test: batch / AMP / data cache, then every architecture
python colab_bench.py --train    # full training of every architecture with the same settings as src/train.py
"""
import argparse
import gc
import json
import os
import shutil
import statistics as st
import time
from pathlib import Path

import torch
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
ARCHS = ["tiny", "ctx", "ctx_p5", "wide", "p2p3"]
LIMIT = 500_000
MAC_EPOCH_S = {"tiny": 21.7, "ctx": 28.4, "ctx_p5": 29.5, "wide": 29.1, "p2p3": 27.3}  # MacBook Air M2, batch 12, before throttling


def data_yaml():
    """data.yaml with the path on this machine."""
    p = HERE / "data_local.yaml"
    p.write_text(f"path: {HERE / 'yolo_holdout'}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n")
    return str(p)


def sync(device):
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def run(arch, name, a, epochs, batch, amp, cache, close_mosaic):
    """Train once; return epoch times, peak memory, the batch really used and the error, if any."""
    model = YOLO(str(HERE / "configs" / f"{arch}.yaml"))
    n = sum(p.numel() for p in model.model.parameters())
    assert n < LIMIT, f"{arch}: {n:,} parameters, over the 500k budget"
    times, t = [], {}

    def start(tr):
        sync(a.device)
        t["s"] = time.time()

    def end(tr):
        sync(a.device)
        times.append(time.time() - t["s"])

    model.add_callback("on_train_epoch_start", start)
    model.add_callback("on_train_epoch_end", end)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    err, used, amp_on = None, None, None
    try:
        model.train(data=data_yaml(), imgsz=640, epochs=epochs, batch=batch, device=a.device, project=str(HERE / "runs"),
                    name=name, exist_ok=True, pretrained=False, seed=0, workers=a.workers, cache=cache, amp=amp,
                    scale=0.5, mosaic=1.0, close_mosaic=close_mosaic, fliplr=0.5, flipud=0.5, degrees=0.0, patience=0,
                    plots=False, val=False, verbose=False, fraction=a.fraction)
        used, amp_on = model.trainer.batch_size, bool(model.trainer.amp)
    except RuntimeError as e:
        err = str(e)[:200]
    peak = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0.0
    del model
    gc.collect()
    return dict(arch=arch, batch=batch, batch_used=used, amp=amp, amp_used=amp_on, cache=cache, params=n,
                epoch_s=[round(x, 2) for x in times], steady_s=round(st.median(times[1:]), 2) if len(times) > 1 else None,
                peak_gb=round(peak, 2), error=err)


def show(r):
    print(f">>> {r['arch']:7s} batch {r['batch']:3d} (used {r['batch_used']}) amp {r['amp_used']} cache {r['cache']} | "
          f"epoch {r['steady_s']} s | GPU {r['peak_gb']} GB | {r['error'] or 'ok'}", flush=True)


def bench(a):
    rows = []
    for batch, amp, cache in [(12, False, False), (12, False, "ram"), (12, True, "ram"), (32, False, "ram"),
                              (32, True, "ram"), (64, True, "ram")]:
        rows.append(run("ctx", f"bench_ctx_{batch}_{amp}_{cache}", a, 4, batch, amp, cache, 0))
        show(rows[-1])
    for arch in ARCHS:
        if arch != "ctx":
            rows.append(run(arch, f"bench_{arch}", a, 4, 12, False, "ram", 0))
            show(rows[-1])
    print("\narch     batch  amp    cache  epoch s  40 epochs, min  GPU GB  vs Mac")
    for r in rows:
        if r["steady_s"] is None:
            print(f"{r['arch']:7s} {r['batch']:6d}  failed: {r['error']}")
            continue
        print(f"{r['arch']:7s} {r['batch_used']:6d}  {r['amp_used']!s:5s}  {r['cache']!s:5s} {r['steady_s']:8.1f} "
              f"{r['steady_s'] * 40 / 60:15.1f} {r['peak_gb']:7.1f} {MAC_EPOCH_S[r['arch']] / r['steady_s']:6.1f}x")
    return rows


def train(a):
    out = HERE / "weights_colab"
    out.mkdir(exist_ok=True)
    rows = []
    for arch in a.archs:
        name = f"colab_b{a.batch}_{arch}"
        r = run(arch, name, a, a.epochs, a.batch, a.amp, "ram", 5)
        show(r)
        if r["error"] is None:
            shutil.copy(HERE / "runs" / name / "weights" / "last.pt", out / f"{name}.pt")
            shutil.copy(HERE / "runs" / name / "results.csv", out / f"{name}.csv")
        rows.append(r)
    (out / "train.json").write_text(json.dumps(rows, indent=1))
    print("weights:", shutil.make_archive(str(HERE / "weights_colab"), "zip", out))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--archs", nargs="+", default=ARCHS, choices=ARCHS)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 2, 8))
    ap.add_argument("--device", default="0")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training images, for a quick check")
    a = ap.parse_args()
    if a.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("No GPU: Runtime -> Change runtime type -> choose a GPU")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"GPU: {gpu} | CPU cores: {os.cpu_count()} | torch {torch.__version__}", flush=True)
    rows = train(a) if a.train else bench(a)
    (HERE / ("result_train.json" if a.train else "result_bench.json")).write_text(
        json.dumps(dict(gpu=gpu, cpus=os.cpu_count(), torch=torch.__version__, rows=rows), indent=1))


if __name__ == "__main__":
    main()
