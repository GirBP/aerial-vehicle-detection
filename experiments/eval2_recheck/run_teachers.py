"""Teachers on magnified tiles. run_teachers.py <out.json> <model>:<scale>:<tile> clip/frame ...   Boxes in native pixels, everything is a vehicle."""
from common2 import *
import time
import torch
from torchvision.ops import nms
from avd import teachers as T
from avd.tiles import tile_origins

def run(m, name, im, k, size, conf, limit=None, near=None):
    H, W = im.shape[:2]; step = int(round(size / k)); out = []       # size of a tile in native pixels
    ov = max(0.25, min(0.5, 130 / step))
    tiles = [(x, y) for y in tile_origins(H, step, ov) for x in tile_origins(W, step, ov) if (limit is None or y + step > limit) and (near is None or y < near - 40)]
    for i in range(0, len(tiles), 4):
        part = tiles[i:i + 4]
        crops = [im[y:y + step, x:x + step] for x, y in part]
        big = [cv2.resize(c, (int(round(c.shape[1] * k)), int(round(c.shape[0] * k))), interpolation=cv2.INTER_CUBIC) if k != 1 else c for c in crops]
        res = m.predict(big, imgsz=size, conf=conf, device="mps", verbose=False)
        for r, (ox, oy), c in zip(res, part, crops):
            h, w = c.shape[:2]
            for b, s, q in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.cls.cpu().tolist()):
                if int(q) == 4: continue  # motorcycle
                b = [v / k for v in b]
                if (b[0] < 2 and ox) or (b[1] < 2 and oy) or (b[2] > w - 2 and ox + w < W) or (b[3] > h - 2 and oy + h < H): continue
                if b[2] - b[0] > 1 and b[3] - b[1] > 1: out.append([b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy, s])
    if not out: return [], len(tiles)
    a = torch.tensor(out, dtype=torch.float32)
    return [[round(float(v), 2) for v in out[i]] for i in nms(a[:, :4], a[:, 4], 0.6).tolist()], len(tiles)

if __name__ == "__main__":
    out, (name, k, size), keys = Path(sys.argv[1]), sys.argv[2].split(":"), sys.argv[3:]
    d = json.loads(out.read_text()) if out.exists() else {}
    m = T.build(name); conf = 0.06 if "owl" in name else 0.10
    lim = json.loads((S / "limits.json").read_text()) if (S / "limits.json").exists() else {}
    nea = json.loads((S / "near.json").read_text()) if (S / "near.json").exists() else {}
    for key in keys:
        if key in d: continue
        t = time.time(); c, n = key.split("/")
        d[key], nt = run(m, name, cv2.imread(str(FRAMES / c / n)), float(k), int(size), conf, lim.get(key), nea.get(key))
        out.write_text(json.dumps(d)); print(f"{sys.argv[2]} {key}: {len(d[key])} boxes, {nt} tiles, {time.time() - t:.1f} s", flush=True)
