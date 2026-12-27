"""How many vehicles each teacher sees in the distant jam of frame 1 at different magnifications."""
from common2 import *
import time
from ultralytics import YOLO, RTDETR
n, (x0, y0, w, h) = "00001.jpg", (2850, 180, 760, 420)
crop = img(n)[y0:y0 + h, x0:x0 + w]
models = {"yolo26x": YOLO(ROOT / "models/yolo26x.pt"), "yolo11x": YOLO(ROOT / "models/yolo11x.pt"), "rtdetr-x": RTDETR(ROOT / "models/rtdetr-x.pt")}
COCO = [2, 3, 5, 7]
res = {}
for name, m in models.items():
    for k in (1, 2, 3, 4):
        big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        size = [int(np.ceil(big.shape[0] / 32) * 32), int(np.ceil(big.shape[1] / 32) * 32)] if name != "rtdetr-x" else 640
        if name == "rtdetr-x":  # fixed square input: cut the magnified crop into squares
            out = []
            for yy in range(0, max(1, big.shape[0] - 320), 480):
                for xx in range(0, max(1, big.shape[1] - 320), 480):
                    t = big[yy:yy + 640, xx:xx + 640]
                    r = m.predict(t, imgsz=640, conf=0.15, classes=COCO, device="mps", verbose=False)[0]
                    out += [[(b[0] + xx) / k, (b[1] + yy) / k, (b[2] + xx) / k, (b[3] + yy) / k, c] for b, c in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist())]
        else:
            r = m.predict(big, imgsz=size, conf=0.15, iou=0.6, max_det=1000, classes=COCO, device="mps", verbose=False)[0]
            out = [[*(v / k for v in b), c] for b, c in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist())]
        # merge repeats
        keep = []
        for b in sorted(out, key=lambda b: -b[4]):
            if not keep or iou_matrix(np.array([b[:4]]), np.array([q[:4] for q in keep])).max() < 0.55: keep.append(b)
        res[f"{name} x{k}"] = keep
        print(f"{name:9} x{k}: boxes >=0.15 {len(keep):3}, >=0.25 {sum(b[4] >= .25 for b in keep):3}, >=0.4 {sum(b[4] >= .4 for b in keep):3}", flush=True)
json.dump(res, open(S / "zoom_probe.json", "w"))
