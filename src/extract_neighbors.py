"""For every golden frame find its position in the video and save the frames STEP video frames before and after it.

Writes data/frames_nb/<clip>/<name>_m.jpg, <name>_p.jpg and data/frames_nb/index.json.
"""
import argparse

import cv2
import numpy as np

from avd.common import FRAMES, ROOT, VIDEOS, load_json, save_json
from avd.images import read_image

OUT = ROOT / "data" / "frames_nb"


def small(img):
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=3, help="distance to the neighbours in video frames (3 = 0.1 s at 30 fps)")
    ap.add_argument("--frames", default=str(ROOT / "data" / "golden.json"), help="json {clip: [frame names]}")
    a = ap.parse_args()
    index = {}
    for clip, names in load_json(a.frames).items():
        meta = load_json(FRAMES / clip / "meta.json")
        cap = cv2.VideoCapture(str(VIDEOS / f"{clip}.mp4"))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        (OUT / clip).mkdir(parents=True, exist_ok=True)
        for name in sorted(names):
            ref = small(read_image(FRAMES / clip / name))
            guess = round((int(name[:5]) - 1) * meta["native_fps"] / meta["fps"])
            lo = max(0, guess - 20)
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
            buf = []
            for i in range(lo, min(total, guess + 21 + a.step)):
                ok, fr = cap.read()
                if not ok:
                    break
                buf.append((i, fr))
            errs = [float(np.abs(small(fr) - ref).mean()) for _, fr in buf]
            k = int(np.argmin(errs))
            got = {}
            for tag, j in (("m", k - a.step), ("p", k + a.step)):
                if 0 <= j < len(buf):
                    cv2.imwrite(str(OUT / clip / f"{name[:5]}_{tag}.jpg"), buf[j][1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    got[tag] = buf[j][0]
            index[f"{clip}/{name}"] = {"video_frame": buf[k][0], "match_err": round(errs[k], 2), **got}
            print(clip, name, "video frame", buf[k][0], "err", round(errs[k], 2), got, flush=True)
    save_json(index, OUT / "index.json")


if __name__ == "__main__":
    main()
