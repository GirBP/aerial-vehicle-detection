"""Where does every box of a labelled frame go one second later and earlier? Points inside the box are followed through all video frames in between."""
from common2 import *
from multiprocessing import Pool
FIRST, STEP = 14, 30          # labelled frame k is video frame FIRST + STEP * (k - 1)
LK = dict(winSize=(15, 15), maxLevel=4, criteria=(3, 20, 0.02))

def seeds(b):
    w, h = b[2] - b[0], b[3] - b[1]
    gx, gy = np.meshgrid(np.linspace(b[0] + .2 * w, b[2] - .2 * w, 5), np.linspace(b[1] + .2 * h, b[3] - .2 * h, 5))
    return np.stack([gx.ravel(), gy.ravel()], 1)

def follow(gray, boxes):
    """Boxes of gray[0] moved to gray[-1]: [box, share of points that moved together] or None."""
    if not boxes: return []
    p0 = np.concatenate([seeds(b) for b in boxes]).astype(np.float32).reshape(-1, 1, 2)
    p, ok = p0.copy(), np.ones(len(p0), bool)
    for a, b in zip(gray, gray[1:]):
        a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
        p, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **LK); ok &= st.ravel() == 1
    out = []
    for i, b in enumerate(boxes):
        s = slice(25 * i, 25 * i + 25); w, h = b[2] - b[0], b[3] - b[1]; good = ok[s]
        if good.sum() < 8: out.append(None); continue
        a, c = p0[s].reshape(-1, 2)[good], p[s].reshape(-1, 2)[good]
        d = np.median(c - a, 0); near = np.linalg.norm(c - a - d, axis=1) < 0.35 * max(w, h) + 1
        if near.sum() < 8: out.append(None); continue
        a, c = a[near], c[near]; d = np.median(c - a, 0)
        sp = lambda z: np.linalg.norm(z - np.median(z, 0), axis=1); m = sp(a) > 1
        k = float(np.clip(np.median(sp(c)[m] / sp(a)[m]), .8, 1.25)) if m.sum() >= 5 else 1.0
        cx, cy = (b[0] + b[2]) / 2 + d[0], (b[1] + b[3]) / 2 + d[1]
        out.append([round(float(v), 1) for v in (cx - w * k / 2, cy - h * k / 2, cx + w * k / 2, cy + h * k / 2)] + [round(float(near.sum() / 25), 2)])
    return out

def interval(job):
    k, here, there = job
    cv2.setNumThreads(2)
    grey = np.load(S / "grey.npy", mmap_mode="r")[15 * (k - 1):15 * k + 1]      # one second, every second video frame
    return k, follow(grey, here), follow(grey[::-1], there)

def links(boxes: dict, procs=4) -> dict:
    """{frame: list of boxes} -> {k: (boxes of k moved to k+1, boxes of k+1 moved to k)}"""
    with Pool(procs) as p:
        return {k: (f, b) for k, f, b in p.imap_unordered(interval, [(k, boxes[FR[k - 1]], boxes[FR[k]]) for k in range(1, 28)])}

if __name__ == "__main__":
    import time
    B = {n: [b["b"] for b in review()[n]["boxes"]] for n in FR[:5]} | {n: [] for n in FR[5:]}
    t = time.time()
    with Pool(4) as p: L = {k: (f, b) for k, f, b in p.imap_unordered(interval, [(k, B[FR[k - 1]], B[FR[k]]) for k in range(1, 5)])}
    print("4 intervals", round(time.time() - t, 1), "s")
    for k in range(1, 5):
        f = L[k][0]; g = [(i, x) for i, x in enumerate(f) if x]
        m = iou_matrix(np.array([x[:4] for _, x in g]), np.array(B[FR[k]], float)).max(1)
        mv = [np.hypot(x[0] - B[FR[k - 1]][i][0], x[1] - B[FR[k - 1]][i][1]) for i, x in g]
        print(f"frame {k}: {len(f)} boxes, followed {len(g)}, of them met an accepted box in the next frame {np.mean(m > .4):.0%}; moved, median {np.median(mv):.0f} px, max {max(mv):.0f} px")
