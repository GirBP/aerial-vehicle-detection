"""Repeat the synthetic ResNet test on a Mac. See docs/experiments.md.

Run python src/bench_resnet_mac.py MODE with cpu, mps32, mps or mps-cl.
The original CPU run used the CPU branch of colab/accelerator_bench.ipynb.
"""
import argparse
import json
import statistics
import time

import torch
import torchvision
from torchvision.models import resnet18, resnet50

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=("cpu", "mps32", "mps", "mps-cl"))
mode = parser.parse_args().mode
gpu = mode != "cpu"
if gpu and not torch.backends.mps.is_available():
    raise SystemExit("PyTorch не бачить Metal. Запусти скрипт у терміналі macOS з доступом до GPU.")
device = "mps" if gpu else "cpu"
dtype = torch.float16 if mode in ("mps", "mps-cl") else torch.float32
torch.manual_seed(0)

student = resnet18(weights=None).to(device).train()
teacher = resnet50(weights=None).to(device, dtype=dtype).eval()
x = torch.randn(12, 3, 224, 224, device=device)
y = torch.randn(4, 3, 448, 448, device=device, dtype=dtype)

if mode == "mps-cl":
    student.to(memory_format=torch.channels_last)
    teacher.to(memory_format=torch.channels_last)
    x = x.contiguous(memory_format=torch.channels_last)
    y = y.contiguous(memory_format=torch.channels_last)


def step():
    with torch.no_grad():
        for _ in range(3):
            teacher(y)
    student.zero_grad(set_to_none=True)
    student(x).square().mean().backward()
    if gpu:
        torch.mps.synchronize()


for _ in range(5 if gpu else 1):
    step()

times = []
for _ in range(30 if gpu else 3):
    t = time.perf_counter()
    step()
    times.append(time.perf_counter() - t)

s = statistics.median(times)
print(f"{mode} | {12/s:.1f} зображень/с | {1000*s:.1f} мс/крок")
print(json.dumps(dict(mode=mode, torch=torch.__version__, torchvision=torchvision.__version__,
                      threads=torch.get_num_threads(), teacher=str(dtype), student=str(x.dtype),
                      median_ms=1000 * s, images_per_s=12 / s, steps_ms=[round(v * 1000, 2) for v in times])))
