"""Time to first detection per distance band, on the dense frames of build_tracks.py, with the frozen decision.

The delay of a track runs from its first appearance inside a band to the first detection there. A track is identified by clip, number and band,
so clips are pooled track by track. Tracks that are never detected are counted next to the mean and never enter it as zero.

The tracks come from a large model (YOLO26x with BoT-SORT). Only tracks that lie on a box confirmed by a human count, but their course between
the reviewed seconds is automatic: vehicles without a track are missing here, `coverage` tells how many. The delay is counted in dense
frames, about ten per second; the rate of the labelled frames, one per second, only marks which stretch of the video is measured.

As in evaluate.py, an interrupted run goes on with the clips that are missing, and a finished one is never replaced.
"""
import argparse
from pathlib import Path

from avd.common import BAND_NAMES, FRAMES, LABELS, VIDEOS, load_json, sha256
from avd.control import TRACKS, NotReady, finished_clip, load_decision, load_detector, measured_names, preflight, save_atomic
from avd.detector import predict_frame
from avd.distance import view_of
from avd.metrics import evaluate, ttfd
from avd.tracks import confirmed, coverage, dense_frames, give_ids, video_frames

FIELDS = ["ttfd_mean_s", "ttfd_median_s", "tracks", "tracks_never_detected", "track_delays"]  # the rest is meaningless here, see dense_frames


def stretch(clip: str) -> tuple[dict, list[int]]:
    """The reviewed frames {name: number in the video}, and the dense frames of the measured stretch: half a labelling interval around them."""
    dense, names, meta = load_json(TRACKS / f"{clip}.json"), measured_names(clip), load_json(FRAMES / clip / "meta.json")
    reviewed = {n: dense["reviewed"][n] for n in names}
    half = meta["native_fps"] / meta["fps"] / 2
    return reviewed, [i for i in dense["index"] if min(reviewed.values()) - half <= i <= max(reviewed.values()) + half]


def predict_dense(model, clip: str, d, device: str) -> dict:
    out = {}
    for i, img in video_frames(VIDEOS / f"{clip}.mp4", stretch(clip)[1]):
        boxes, s = predict_frame(model, img, device, d.inference)
        out[str(i)] = {"pred": boxes, "scale": s}
    return out


def measure_clip(clip: str, predicted: dict, conf: float) -> dict:
    """Result per band from the detector's boxes on the dense frames."""
    dense, labels, (reviewed, index) = load_json(TRACKS / f"{clip}.json"), load_json(LABELS / f"{clip}.json"), stretch(clip)
    tracks = {i: dense["tracks"][str(i)] for i in index}
    ids = give_ids({n: labels[n] for n in reviewed}, reviewed, tracks)
    preds = {i: (predicted[str(i)]["pred"], predicted[str(i)]["scale"]) for i in index}
    # The camera tilt is known by the number of the reviewed frame (view_of reads it from the file name), and a dense frame has
    # no such number. It takes the view of the nearest reviewed frame: at most about half a second away, the tilt barely changes.
    views = {i: view_of(clip, min(reviewed, key=lambda n: abs(reviewed[n] - i)), preds[i][1]) for i in index}
    r = evaluate(dense_frames(tracks, confirmed(ids), preds, views), dense["fps"], conf)
    cover = coverage(ids, {n: view_of(clip, n) for n in ids})
    return {"fps": dense["fps"], "n_frames": len(index), "seconds": len(index) / dense["fps"],
            "bands": {b: {k: r[b][k] for k in FIELDS} | cover[b] for b in BAND_NAMES}}


def pooled(clips: dict) -> dict:
    out = {}
    for b in BAND_NAMES:
        delays = [[f"{c}:{t}", start, delay] for c, r in clips.items() for t, start, delay in r["bands"][b]["track_delays"]]
        boxes, with_track = (sum(r["bands"][b][k] for r in clips.values()) for k in ("reviewed_boxes", "with_track"))
        out[b] = {**ttfd(delays), "track_delays": delays, "reviewed_boxes": boxes, "with_track": with_track, "coverage": with_track / boxes if boxes else None}
    return {"seconds": sum(r["seconds"] for r in clips.values()), "bands": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decision", required=True, type=Path)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    d = load_decision(a.decision)
    preflight(d, a.clips, video=True, tracks=True)
    if (a.out / "ttfd.json").exists():
        raise NotReady([f"{a.out / 'ttfd.json'} exists: the clips are measured once, a result is never replaced"])
    h, file = sha256(a.decision), lambda c: a.out / "predictions_dense" / f"{c}.json"
    predicted = {c: finished_clip(file(c), c, h, d.inference, a.device, stretch(c)[1]) for c in a.clips}
    missing = [c for c in a.clips if predicted[c] is None]
    model = load_detector(d) if missing else None
    for clip in missing:
        predicted[clip] = predict_dense(model, clip, d, a.device)
        save_atomic({"clip": clip, "decision_sha256": h, "device": a.device, "inference": d.inference.as_dict(), "frames": predicted[clip]}, file(clip))
    clips = {c: measure_clip(c, predicted[c], d.conf) for c in a.clips}
    res = {"decision_sha256": h, "conf": d.conf, "clips": {**clips, "all": pooled(clips)}}
    save_atomic(res, a.out / "ttfd.json")
    fmt = lambda v: "  N/A" if v is None else f"{v:5.2f}"
    for key, r in res["clips"].items():
        for b, x in r["bands"].items():
            print(f"{key:5s} {b:9s} ttfd mean={fmt(x['ttfd_mean_s'])} s median={fmt(x['ttfd_median_s'])} s tracks={x['tracks']:3d} "
                  f"never detected={x['tracks_never_detected']:3d} coverage={fmt(x['coverage'])} ({x['with_track']}/{x['reviewed_boxes']} boxes)")


if __name__ == "__main__":
    try:
        main()
    except NotReady as e:
        raise SystemExit(str(e)) from None
