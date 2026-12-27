"""Every second video frame from the first labelled one, grey, as one raw file: 406 frames, 3.4 GB in the scratch folder."""
from common2 import *
import time
t = time.time(); v = cv2.VideoCapture(str(ROOT / "data/videos/eval2.mp4")); N = 406
m = np.lib.format.open_memmap(S / "grey.npy", "w+", np.uint8, (N, 2160, 3840))
i = 0
while True:
    ok, f = v.read()
    if not ok or i > 14 + 2 * (N - 1): break
    if i >= 14 and (i - 14) % 2 == 0: m[(i - 14) // 2] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    i += 1
m.flush(); print("video frames read", i, "in", round(time.time() - t), "s")
