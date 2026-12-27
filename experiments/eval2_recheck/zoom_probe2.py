from common2 import *
import time
from avd import teachers as T
n, (x0, y0, w, h) = "00001.jpg", (2850, 180, 760, 420)
crop = img(n)[y0:y0 + h, x0:x0 + w]
res = json.load(open(S / "zoom_probe.json"))
def merge(out, t=0.55):
    keep = []
    for b in sorted(out, key=lambda b: -b[4]):
        if not keep or iou_matrix(np.array([b[:4]]), np.array([q[:4] for q in keep])).max() < t: keep.append(b)
    return keep
def tiled(m, k, size, step, conf):
    big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); out = []
    for yy in range(0, max(1, big.shape[0] - (size - step)), step):
        for xx in range(0, max(1, big.shape[1] - (size - step)), step):
            t = big[yy:yy + size, xx:xx + size]
            r = m.predict(t, imgsz=size, conf=conf, device="mps", verbose=False)[0]
            for b, c, q in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.cls.cpu().tolist()):
                if int(q) == 4: continue
                if (b[0] < 3 and xx) or (b[1] < 3 and yy) or (b[2] > t.shape[1] - 3 and xx + size < big.shape[1]) or (b[3] > t.shape[0] - 3 and yy + size < big.shape[0]): continue
                out.append([(b[0] + xx) / k, (b[1] + yy) / k, (b[2] + xx) / k, (b[3] + yy) / k, c])
    return merge(out)
for name, ks, size, step in (("owlv2-base", (2, 3), 960, 720), ("yoloe-26x-seg.pt", (2, 3), 1280, 960), ("yolov8x-worldv2.pt", (2, 3), 1280, 960)):
    try: m = T.build(name)
    except Exception as e: print(name, "does not load:", str(e)[:150]); continue
    for k in ks:
        t = time.time(); b = tiled(m, k, size, step, 0.08); res[f"{name} x{k}"] = b
        print(f"{name:20} x{k}: >=0.1 {sum(q[4] >= .1 for q in b):3}, >=0.2 {sum(q[4] >= .2 for q in b):3}, >=0.4 {sum(q[4] >= .4 for q in b):3}  {time.time() - t:.1f} s", flush=True)
json.dump(res, open(S / "zoom_probe.json", "w"))
def draw(keys, conf, out, k=2):
    ims = []
    for key, c in zip(keys, conf):
        im = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        for b in res[key]:
            if b[4] >= c: cv2.rectangle(im, (int(b[0] * k), int(b[1] * k)), (int(b[2] * k), int(b[3] * k)), (0, 255, 0) if b[4] >= .3 else (0, 220, 255), 1)
        cv2.putText(im, f"{key} >= {c}", (8, 24), 0, .7, (255, 255, 255), 2); ims.append(im)
    cv2.imwrite(str(S / out), np.vstack(ims), [cv2.IMWRITE_JPEG_QUALITY, 92])
draw(["rtdetr-x x1", "yolo26x x3"], (.15, .15), "probe_a.jpg")
