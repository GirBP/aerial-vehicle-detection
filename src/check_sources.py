"""Are the videos the ones named in the task, and is their time even? -> results/sources.json

  check_sources.py            size, hash, frame rate and the step between the time stamps of all frames
  check_sources.py --online   also asks Pexels for the size of every file (only the headers, nothing is downloaded)

Time to first detection is computed as frame number / frame rate; that is right only if all steps are equal.
"""
import argparse
import json
import subprocess
import urllib.request

import numpy as np

from avd.common import RESULTS, VIDEOS, save_json, sha256

PEXELS = {"A": 8968356, "B": 5382494, "C": 8457857, "D": 3405804, "eval": 32179597, "eval2": 31108973}
ADDED = {"eval2": "not in the task: added because eval has no vehicles at 200-400 m (rule 4)"}


def probe(path) -> dict:
    def ask(*args) -> dict:
        return json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", *args, "-of", "json", str(path)], text=True))
    s = ask("-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate")["streams"][0]
    num, den = map(int, s["r_frame_rate"].split("/"))
    t = np.array([float(p["pts_time"]) for p in ask("-show_entries", "packet=pts_time")["packets"]])
    t.sort()  # packets come in decoding order
    steps = np.diff(t)
    return {"width": s["width"], "height": s["height"], "fps": num / den, "frames": len(t), "seconds": round(float(t[-1] - t[0] + den / num), 3),
            "step_ms_min_max": [round(float(v) * 1000, 3) for v in (steps.min(), steps.max())], "even_steps": bool(np.ptp(steps) < 0.002)}


def size_at_pexels(number: int) -> int:
    r = urllib.request.Request(f"https://www.pexels.com/download/video/{number}/", method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(r, timeout=20) as answer:
        return int(answer.headers["Content-Length"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--online", action="store_true")
    a = ap.parse_args()
    out = {}
    for clip, number in PEXELS.items():
        f = VIDEOS / f"{clip}.mp4"
        r = {"pexels": number, "bytes": f.stat().st_size, "sha256": sha256(f), **probe(f), "note": ADDED.get(clip, "from the task")}
        if a.online:
            r["same_size_at_pexels"] = size_at_pexels(number) == r["bytes"]
        out[clip] = r
        print(clip, {k: r[k] for k in ("pexels", "bytes", "fps", "frames", "seconds", "even_steps") if k in r}, r.get("same_size_at_pexels", ""))
    save_json(out, RESULTS / "sources.json")


if __name__ == "__main__":
    main()
