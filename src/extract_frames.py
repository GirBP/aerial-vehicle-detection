"""Video -> JPEG frames at a fixed sampling rate. Writes data/frames/<clip>/meta.json."""
import argparse
import subprocess

from avd.common import FRAMES, VIDEOS, save_json


def probe(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(path)], text=True).strip().split(",")
    num, den = out[2].split("/")
    return int(out[0]), int(out[1]), float(num) / float(den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--fps", type=float, required=True, help="sampling rate; 0 = every frame")
    a = ap.parse_args()
    for clip in a.clips:
        src = VIDEOS / f"{clip}.mp4"
        w, h, native = probe(src)
        fps = native if a.fps <= 0 else a.fps
        out = FRAMES / clip
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("*.jpg"):
            f.unlink()
        vf = [] if a.fps <= 0 else ["-vf", f"fps={a.fps}"]
        subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", str(src), *vf, "-q:v", "2",
                               str(out / "%05d.jpg")])
        n = len(list(out.glob("*.jpg")))
        save_json({"width": w, "height": h, "native_fps": native, "fps": fps, "n": n}, out / "meta.json")
        print(f"{clip}: {w}x{h} native {native:.2f} fps -> {n} frames @ {fps:.2f} fps")


if __name__ == "__main__":
    main()
