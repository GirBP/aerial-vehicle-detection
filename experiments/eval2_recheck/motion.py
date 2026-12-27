"""How far does a box travel in a second against the ground around it, in its own lengths?"""
from common2 import *
from multiprocessing import Pool
from flow import LK

def field(k):
    cv2.setNumThreads(2)
    grey = np.load(S / "grey.npy", mmap_mode="r")[15 * (k - 1):15 * k + 1]
    gx, gy = np.meshgrid(np.arange(20, 3840, 40), np.arange(20, 2160, 40)); p0 = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32).reshape(-1, 1, 2)
    p, ok = p0.copy(), np.ones(len(p0), bool)
    for a, b in zip(grey, grey[1:]):
        p, st, _ = cv2.calcOpticalFlowPyrLK(np.ascontiguousarray(a), np.ascontiguousarray(b), p, None, **LK); ok &= st.ravel() == 1
    return k, p0.reshape(-1, 2)[ok], (p - p0).reshape(-1, 2)[ok]

def fields():
    f = S / "field.npz"
    if not f.exists():
        with Pool(4) as pool: r = {k: (p, d) for k, p, d in pool.imap_unordered(field, range(1, 28))}
        np.savez(f, **{f"p{k}": v[0] for k, v in r.items()}, **{f"d{k}": v[1] for k, v in r.items()})
    z = np.load(f); return {k: (z[f"p{k}"], z[f"d{k}"]) for k in range(1, 28)}

def relative(C, F):
    """Adds o["mv"]: travel against the ground during the next (or, for the last frame, the previous) second, in lengths of the box."""
    for k in range(1, 29):
        B = C[FR[k - 1]]; kk, key, sgn = (k, "to", 1) if k < 28 else (27, "from", -1); P, D = F[kk]
        boxes = np.array([o["b"] for o in B], float); m = np.zeros(len(P), bool)
        if k < 28:
            for b in boxes: m |= (P[:, 0] > b[0] - 4) & (P[:, 0] < b[2] + 4) & (P[:, 1] > b[1] - 4) & (P[:, 1] < b[3] + 4)
        P, D = P[~m], D[~m]
        for o in B:
            x = o.get(key); o["mv"] = None
            if not x: continue
            b = o["b"]; c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]); q = np.array([(x[0] + x[2]) / 2, (x[1] + x[3]) / 2])
            near = np.argsort(np.linalg.norm(P - (c if k < 28 else q), axis=1))[:16]
            o["mv"] = round(float(np.linalg.norm((q - c) - sgn * np.median(D[near], 0)) / max(b[2] - b[0], b[3] - b[1])), 2)

if __name__ == "__main__":
    import time
    t = time.time(); F = fields(); print("background followed in", round(time.time() - t), "s; points per second", int(np.mean([len(p) for p, _ in F.values()])))
