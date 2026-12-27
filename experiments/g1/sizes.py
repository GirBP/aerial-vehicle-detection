"""Передбачення на золотих кадрах за різних розмірів кадру. sizes.py <ваги> <записи, напр. ABCD> <розміри через кому> [пристрій] [найменша-найбільша машина]

Друкує AP окремо для кожного розміру і для об'єднання всіх розмірів (рамки зливає NMS). Якщо задано межі, в об'єднанні кожен розмір кадру
дає лише машини, корінь із площі яких у пікселях цього розміру лежить у межах; найменший кадр дає ще й більші, найбільший — ще й менші.
"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(os.environ.get("AVD", Path(__file__).resolve().parents[2])); sys.path.insert(0, str(ROOT / "src"))
import cv2, numpy as np, torch
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.utils import LOGGER
from avd.common import FRAMES, GOLDEN, LABELS, WORK_LONG, load_json
from avd.distance import view_of
from avd.images import read_image
from avd.metrics import f1, sweep
LOGGER.setLevel("ERROR"); W, CL, SZ = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(",")]; DEV = sys.argv[4] if len(sys.argv) > 4 else ("cuda" if torch.cuda.is_available() else "mps")
RNG = [float(v) for v in sys.argv[5].split("-")] if len(sys.argv) > 5 else None
def own(p, size, sizes):  # машини «свого» розміру для цього розміру кадру
    if RNG is None or not len(p): return p
    a = ((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])).sqrt() * (size / WORK_LONG); return p[((a >= RNG[0]) | (size == max(sizes))) & ((a <= RNG[1]) | (size == min(sizes)))]
def predict(m, img, size):  # рамки в пікселях робочого розміру 1920
    s = size / max(img.shape[:2]); im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC); r = m.predict(im, imgsz=-(-size // 32) * 32, conf=0.01, iou=0.6, device=DEV, verbose=False, max_det=1500)[0].boxes
    return torch.cat([r.xyxy.cpu() * (WORK_LONG / size), r.conf.cpu()[:, None]], 1).float()
def run(weights, clips, sizes):
    m = YOLO(weights); out = {s: {c: [] for c in clips} for s in [*sizes, "разом"]}
    for c in clips:
        L = load_json(LABELS / f"{c}.json")
        for n in sorted(load_json(GOLDEN)[c]):
            img = read_image(FRAMES / c / n); k = WORK_LONG / max(img.shape[:2]); gt = [[v * k for v in b[:4]] for b in L[n]]; view = view_of(c, n, k); P = [predict(m, img, s) for s in sizes]
            for s, p in zip(sizes, P): out[s][c].append({"gt": gt, "pred": p.tolist(), "view": view})
            q = torch.cat([own(p, s, sizes) for s, p in zip(sizes, P)]); out["разом"][c].append({"gt": gt, "pred": q[nms(q[:, :4], q[:, 4], 0.5)].tolist(), "view": view})
    return out
if __name__ == "__main__":
    t = time.time(); out = run(W, CL, SZ)
    for s, d in out.items():
        res, ap = sweep([f for c in CL for f in d[c]]); thr = max(res, key=lambda t: f1(res[t])); print(f"{Path(W).parent.parent.name if 'weights/last' in W else Path(W).stem} кадр {s}: AP {ap:.3f}, F1 {f1(res[thr]):.3f} за порога {thr:.2f} | " + " ".join(f"{c} {sweep(d[c])[1]:.3f}" for c in CL), flush=True)
    print(f"{time.time() - t:.0f} с")
