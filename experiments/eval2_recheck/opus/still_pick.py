"""Of the proposed places only those that surely show the same standing vehicle: seen on both sides in time (or right beside the end of its track), free of
other boxes, and looking like the nearest frame where it has a box."""
import collections, json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "neon")]
from still import *
def patch(n, b, m=0.0):
    w, h = b[2] - b[0], b[3] - b[1]; x, y = b[0] - m * w, b[1] - m * h; k = 44 / w, 30 / h
    return cv2.warpAffine(G[n], np.array([[k[0], 0, -k[0] * x], [0, k[1], -k[1] * y]], np.float32), (int(44 * (1 + 2 * m)), int(30 * (1 + 2 * m))), flags=cv2.INTER_LINEAR)
def like(n1, b1, n2, b2): r = cv2.matchTemplate(patch(n2, b2, .22), patch(n1, b1), cv2.TM_CCOEFF_NORMED); _, v, _, (dx, dy) = cv2.minMaxLoc(r); return v, (dx / 44 - .22) * (b2[2] - b2[0]), (dy / 30 - .22) * (b2[3] - b2[1])
