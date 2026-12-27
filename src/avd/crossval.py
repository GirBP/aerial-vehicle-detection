"""Leave-one-clip-out check: the detector is trained on all training clips but one and scored on the golden frames of that one.

Step 2 chooses how many epochs to train and the confidence threshold; step 3 compares training variants (VARIANTS). The eval clip is not involved.
"""
from __future__ import annotations

import os
import shutil
import statistics as st
import zlib
from pathlib import Path

import cv2

from avd.common import BAND_NAMES, GOLDEN, TRAIN_CLIPS, WORK_LONG, load_json
from avd.distance import frame_size, view_of
from avd.metrics import evaluate, f1, sweep
from avd.tiles import write_data_yaml

# Training variants compared in step 3 (colab/step3_variants.py). `base` is the setting of steps 1 and 2.
#   tiles   which tile set: ignore zones painted (yolo_all) or left as they are (yolo_all_nopaint)
#   rotate  every other tile is turned by 90 degrees; with the flips of TRAIN_ARGS the vehicles get all 8 orientations
#   args    overrides of TRAIN_ARGS: a wider scale range and stronger colour changes
STRONG = dict(scale=0.9, hsv_h=0.03, hsv_s=0.9, hsv_v=0.6)
VARIANTS = {
    "base": dict(tiles="yolo_all", rotate=False, args={}),
    "nopaint": dict(tiles="yolo_all_nopaint", rotate=False, args={}),
    "rot": dict(tiles="yolo_all", rotate=True, args={}),
    "aug": dict(tiles="yolo_all", rotate=False, args=STRONG),
    "nopaint_rot": dict(tiles="yolo_all_nopaint", rotate=True, args={}),
    "nopaint_aug": dict(tiles="yolo_all_nopaint", rotate=False, args=STRONG),
    "rot_aug": dict(tiles="yolo_all", rotate=True, args=STRONG),
    "all": dict(tiles="yolo_all_nopaint", rotate=True, args=STRONG),
}


def run_name(held_out: str, epochs: int, seed: int, variant: str = "base") -> str:
    """`base` keeps the names of step 2, so that its trainings are reused."""
    return f"no{held_out}_e{epochs}_s{seed}" if variant == "base" else f"{variant}_no{held_out}_e{epochs}_s{seed}"


def rotated(name: str) -> bool:
    """The same half of the tiles in every run and on every machine."""
    return zlib.crc32(name.encode()) % 2 == 1


def rot90_labels(text: str) -> str:
    """YOLO label lines of a tile turned 90 degrees clockwise (cv2.ROTATE_90_CLOCKWISE)."""
    lines = []
    for line in text.splitlines():
        if line.strip():
            c, x, y, w, h = line.split()
            lines.append(f"{c} {1 - float(y):.6f} {float(x):.6f} {float(h):.6f} {float(w):.6f}")
    return "\n".join(lines)


def make_fold(tiles: Path, out: Path, held_out: str, rotate: bool = False) -> int:
    """Dataset without the tiles of one clip (hard links, so that parallel trainings do not share a label cache). Returns the number of tiles.

    With `rotate`, every other tile is written turned by 90 degrees instead of linked.
    """
    shutil.rmtree(out, ignore_errors=True)
    n = 0
    for kind in ("images", "labels"):
        (out / kind / "train").mkdir(parents=True)
        for f in (tiles / kind / "train").iterdir():
            if f.suffix not in (".jpg", ".txt") or f.name.split("_")[0] == held_out:
                continue
            dst = out / kind / "train" / f.name
            if rotate and rotated(f.stem):
                if kind == "images":
                    cv2.imwrite(str(dst), cv2.rotate(cv2.imread(str(f)), cv2.ROTATE_90_CLOCKWISE), [cv2.IMWRITE_JPEG_QUALITY, 95])
                else:
                    dst.write_text(rot90_labels(f.read_text()))
            else:
                os.link(f, dst)
            n += kind == "images"
    write_data_yaml(out, "images/train")  # Ultralytics wants a val path even when validation is off
    return n


def with_views(frames: list, clip: str) -> list:
    """Adds the camera view to golden frames of a clip that were saved without it; their order is the order of the names."""
    names = sorted(load_json(GOLDEN)[clip])
    if len(names) != len(frames):
        raise ValueError(f"{clip}: {len(frames)} saved frames, {len(names)} golden ones")
    return [{**f, "view": view_of(clip, n, WORK_LONG / max(frame_size(clip)))} for n, f in zip(names, frames)]


def complete_seeds(frames: dict, epochs: list[int], seeds: list[int]) -> list[int]:
    """Seeds for which every clip has been held out at every training length."""
    return [s for s in seeds if all((c, e, s) in frames for c in TRAIN_CLIPS for e in epochs)]


def summarize(frames: dict, epochs: list[int], seeds: list[int]) -> dict:
    """frames: {(held-out clip, epochs, seed): golden frames with predictions}; `epochs` goes from short to long.

    One measurement is a seed: the frames of its four held-out clips are pooled. Longer training is chosen only when its gain
    in AP over the choice so far exceeds two standard errors of the paired difference between seeds.
    """
    rows = {}
    for e in epochs:
        runs = [sweep([f for c in TRAIN_CLIPS for f in frames[c, e, s]]) for s in seeds]
        thr = max(runs[0][0], key=lambda t: st.mean(f1(r[t]) for r, _ in runs))
        at = [r[thr] for r, _ in runs]
        rows[e] = {"ap": [round(a, 4) for _, a in runs], "conf": thr, "f1": [round(f1(r), 4) for r in at],
                   "bands": {b: {k: round(st.mean(r[b][k] or 0.0 for r in at), 4) for k in ("detection_rate", "precision", "fp")} for b in BAND_NAMES},
                   "clip_ap": {c: round(st.mean(sweep(frames[c, e, s])[1] for s in seeds), 4) for c in TRAIN_CLIPS},
                   "clip_f1": {c: round(st.mean(f1(evaluate(frames[c, e, s], 1.0, thr)) for s in seeds), 4) for c in TRAIN_CLIPS}}
    best, comparisons = epochs[0], []
    for e in epochs[1:]:
        d = [x - y for x, y in zip(rows[e]["ap"], rows[best]["ap"])]
        se = st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else None
        better = se is not None and st.mean(d) > 2 * se and st.mean(d) > 0
        comparisons.append({"longer": e, "against": best, "gain": round(st.mean(d), 4), "se": None if se is None else round(se, 4), "better": better})
        best = e if better else best
    return {"seeds": seeds, "rows": rows, "comparisons": comparisons, "epochs": best, "conf": rows[best]["conf"], "final": len(seeds) >= 3}


def as_text(s: dict) -> str:
    lines = [f"Held-out clips, seeds {s['seeds']}", "epochs  AP     F1     conf  " + "".join(f"{b} rate/prec   " for b in BAND_NAMES) + "AP by held-out clip"]
    for e, r in s["rows"].items():
        bands = "".join(f"{r['bands'][b]['detection_rate']:.2f} / {r['bands'][b]['precision']:.2f}        " for b in BAND_NAMES)
        clips = "  ".join(f"{c} {v:.3f}" for c, v in r["clip_ap"].items())
        lines.append(f"{e:6d}  {st.mean(r['ap']):.3f}  {st.mean(r['f1']):.3f}  {r['conf']:.2f}  {bands}" + clips)
    for c in s["comparisons"]:
        se = "unknown, one seed" if c["se"] is None else f"{c['se']:.3f}"
        verdict = "longer is better" if c["better"] else "no proven gain"
        lines.append(f"{c['longer']} against {c['against']} epochs: AP {c['gain']:+.3f} (standard error {se}) -> {verdict}")
    lines.append(("CHOICE" if s["final"] else "PRELIMINARY (fewer than 3 seeds)") + f": epochs {s['epochs']}, confidence threshold {s['conf']:.2f}")
    return "\n".join(lines)


def variant_row(frames: dict, seeds: list[int]) -> dict:
    """frames: {(held-out clip, seed): golden frames with predictions} of one variant and one training length."""
    runs = [sweep([f for c in TRAIN_CLIPS for f in frames[c, s]]) for s in seeds]
    thr = max(runs[0][0], key=lambda t: st.mean(f1(r[t]) for r, _ in runs))
    at = [r[thr] for r, _ in runs]
    return {"seeds": seeds, "ap": [round(a, 4) for _, a in runs], "conf": thr, "f1": [round(f1(r), 4) for r in at],
            "bands": {b: {k: round(st.mean(r[b][k] or 0.0 for r in at), 4) for k in ("detection_rate", "precision", "fp")} for b in BAND_NAMES},
            "clip_ap": {c: round(st.mean(sweep(frames[c, s])[1] for s in seeds), 4) for c in TRAIN_CLIPS}}


def summarize_variants(frames: dict, seeds: list[int]) -> dict:
    """frames: {(variant, held-out clip, seed): frames}. A variant is scored on its seeds that have all four clips held out.

    The best variant by mean AP is recommended over `base` only when its gain over the seeds they share exceeds two standard
    errors of the paired difference.
    """
    rows = {}
    for v in VARIANTS:
        done = [s for s in seeds if all((v, c, s) in frames for c in TRAIN_CLIPS)]
        if done:
            rows[v] = variant_row({(c, s): frames[v, c, s] for c in TRAIN_CLIPS for s in done}, done)
    order = sorted(rows, key=lambda v: -st.mean(rows[v]["ap"]))
    best, cmp = order[0] if order else None, None
    if best and best != "base" and "base" in rows:
        shared = [s for s in rows[best]["seeds"] if s in rows["base"]["seeds"]]
        d = [rows[best]["ap"][rows[best]["seeds"].index(s)] - rows["base"]["ap"][rows["base"]["seeds"].index(s)] for s in shared]
        se = st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else None
        cmp = {"variant": best, "seeds": shared, "gain": round(st.mean(d), 4) if d else None, "se": None if se is None else round(se, 4),
               "proven": se is not None and st.mean(d) > 2 * se and st.mean(d) > 0}
    return {"rows": rows, "order": order, "best": best, "against_base": cmp}


def variants_text(s: dict) -> str:
    lines = ["variant       seeds  AP mean  F1     conf  " + "".join(f"{b} rate/prec   " for b in BAND_NAMES) + "AP by held-out clip"]
    for v in s["order"]:
        r = s["rows"][v]
        bands = "".join(f"{r['bands'][b]['detection_rate']:.2f} / {r['bands'][b]['precision']:.2f}        " for b in BAND_NAMES)
        clips = "  ".join(f"{c} {x:.3f}" for c, x in r["clip_ap"].items())
        lines.append(f"{v:12s}  {len(r['seeds']):5d}  {st.mean(r['ap']):.3f}    {st.mean(r['f1']):.3f}  {r['conf']:.2f}  {bands}" + clips)
    c = s["against_base"]
    if s["best"] == "base":
        lines.append("BEST: base. None of the changes beat the setting of step 2.")
    elif c:
        se = "unknown, one shared seed" if c["se"] is None else f"{c['se']:.3f}"
        verdict = "PROVEN gain" if c["proven"] else "gain NOT proven"
        lines.append(f"BEST: {c['variant']}, AP {c['gain']:+.3f} against base over seeds {c['seeds']} (standard error {se}) -> {verdict}")
        if c["proven"]:
            lines.append(f"CHOICE for the final training: variant {c['variant']}, confidence threshold {s['rows'][c['variant']]['conf']:.2f}")
    return "\n".join(lines)
