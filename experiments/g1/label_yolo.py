"""Розмітка знімків учителем YOLO26x на збільшених удвічі знімках. label_yolo.py <тека> <вихід.json> <скільки> [перелік]

Знімок із довшою стороною понад 2100 пікс. ріже на частини 1600x1600 з перекриттям 160 і збільшує кожну до 2048.
Зберігає всі рамки з упевненістю від 0,05: [x1, y1, x2, y2, упевненість, клас COCO] у пікселях знімка. Пороги обираю пізніше.
"""
import json, sys, time, warnings
from pathlib import Path
import cv2, torch
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.utils import LOGGER
LOGGER.setLevel("ERROR"); warnings.filterwarnings("ignore")
SRC, OUT, N = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]); DEV = "cuda" if torch.cuda.is_available() else "mps"
m = YOLO("models/yolo26x.pt" if DEV == "mps" else "yolo26x.pt")
order = [l.split()[0].split("/")[-1] for l in Path(sys.argv[4]).read_text().splitlines()] if len(sys.argv) > 4 else sorted(f.stem for f in SRC.glob("*.jpg"))
def whole(im, up):
    big = cv2.resize(im, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC); sz = -(-max(big.shape[:2]) // 32) * 32
    b = m.predict(big, imgsz=sz, conf=0.05, iou=0.6, classes=[2, 3, 5, 7], device=0 if DEV == "cuda" else DEV, half=True, verbose=False, max_det=1500)[0].boxes
    return [[round(v / up, 1) for v in xy] + [round(c, 3), int(k)] for xy, c, k in zip(b.xyxy.cpu().tolist(), b.conf.cpu().tolist(), b.cls.cpu().tolist())]
def starts(n, t=1600, lap=160): k = max(1, -(-(n - lap) // (t - lap))); return [0] if n <= t else [round(j * (n - t) / (k - 1)) for j in range(k)]
def parts(im, t=1600):
    h, w = im.shape[:2]; out = []
    for y in starts(h):
        for x in starts(w):
            for a, b, p, q, c, k in whole(im[y:y + t, x:x + t], 1.28):
                if (a < 3 and x > 0) or (b < 3 and y > 0) or (p > t - 3 and x + t < w) or (q > t - 3 and y + t < h): continue  # рамку обрізав внутрішній край: її побачить сусідня частина
                out.append([round(a + x, 1), round(b + y, 1), round(p + x, 1), round(q + y, 1), c, k])
    if not out: return []
    t_ = torch.tensor(out); return [out[j] for j in nms(t_[:, :4], t_[:, 4], 0.6).tolist()]
res = json.loads(OUT.read_text()) if OUT.exists() else {}; todo = [i for i in order[:N] if i not in res and (SRC / f"{i}.jpg").exists()]; t0 = time.time()
for n, i in enumerate(todo, 1):
    im = cv2.imread(str(SRC / f"{i}.jpg"))
    if im is None: continue
    h, w = im.shape[:2]; res[i] = dict(size=[w, h], boxes=whole(im, min(2.0, 2560 / max(h, w))) if max(h, w) <= 2100 else parts(im))
    if n % 100 == 0 or n == len(todo): OUT.write_text(json.dumps(res)); print(f"{n}/{len(todo)}, рамок від 0,30: {sum(x[4] >= .3 and x[5] != 3 for v in res.values() for x in v['boxes'])}, {time.time() - t0:.0f} с", flush=True)
print("ГОТОВО")
