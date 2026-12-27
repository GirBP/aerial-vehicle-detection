"""The labels the detector is trained on, assembled from their two sources, and the check that a tile set matches them.

  golden frames (data/golden.json)   boxes confirmed by a human, always read from data/labels
  the other frames of A-D            boxes that the frozen labelling rule accepted (data/labels_auto, made by label_train.py)

data/labels_auto also holds a copy of the golden frames. It is not used: such a copy goes stale when the human corrects a frame later.
"""
from __future__ import annotations

from pathlib import Path

from avd.common import EVAL_CLIPS, FRAMES, GOLDEN, LABELS, LABELS_AUTO, REVIEW, TRAIN_CLIPS, digest, load_json, sha256
from avd.review_boxes import upright


def human_boxes(clip: str) -> dict[str, list]:
    """Confirmed boxes of the golden frames, compared with the editor's own state: the same frames, unique ids, the same coordinates."""
    labels, state, meta = load_json(LABELS / f"{clip}.json"), load_json(REVIEW / f"{clip}.json"), load_json(FRAMES / clip / "meta.json")
    out = {}
    for name in load_json(GOLDEN)[clip]:
        if not state.get(name, {}).get("reviewed") or name not in labels:
            raise ValueError(f"{clip}/{name}: a golden frame that no human has confirmed")
        boxes = state[name]["boxes"]
        ids = [b["id"] for b in boxes]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{clip}/{name}: two boxes share one id")
        if [[round(v, 2) for v in upright(b, meta["width"], meta["height"])] for b in boxes] != [r[:4] for r in labels[name]]:
            raise ValueError(f"{clip}/{name}: data/labels differs from data/review, save the frame in the editor again")
        out[name] = [r[:4] for r in labels[name]]
    return out


def training_labels(clip: str) -> dict[str, dict]:
    """{frame: {"source": "human" or "workflow", "labels": boxes, "ignore": doubtful objects}} in native pixels, for every frame of the clip."""
    if clip not in TRAIN_CLIPS or clip in EVAL_CLIPS:
        raise ValueError(f"{clip} is not a training clip")
    human, auto = human_boxes(clip), load_json(LABELS_AUTO / f"{clip}.json")
    out = {n: {"source": "human", "labels": b, "ignore": []} for n, b in human.items()}
    out |= {n: {"source": "workflow", "labels": f["labels"], "ignore": f["ignore"]} for n, f in auto.items() if n not in human}
    if len(out) != load_json(FRAMES / clip / "meta.json")["n"]:
        raise ValueError(f"{clip}: {len(out)} labelled frames of {load_json(FRAMES / clip / 'meta.json')['n']}")
    return dict(sorted(out.items()))


def clip_of(tile: str | Path) -> str:
    """Tiles are named <clip>_<frame>_<x>_<y>."""
    return Path(tile).name.split("_")[0]


def tile_files(folder: Path) -> list[Path]:
    return sorted(p for kind, ext in (("images", ".jpg"), ("labels", ".txt")) for p in (folder / kind / "train").glob(f"*{ext}"))


def tiles_digest(folder: Path) -> str:
    """One hash for all images and label files of a tile set, whatever folder it lies in."""
    return digest({p.relative_to(folder).as_posix(): sha256(p) for p in tile_files(folder)})


def check_fold(fold: Path, all_tiles: Path, held_out: str) -> dict:
    """Raises unless the fold holds every tile of the other clips and nothing of the held-out one, by name and by content.

    A tile, its neighbours in the video and its turned copies all carry the name of their clip, and mosaic mixes only tiles of the fold, so a
    clip that is absent here cannot reach the training in any form. `held_out` is empty for the final training on all four clips.
    """
    names = {p.relative_to(fold).as_posix() for p in tile_files(fold)}
    clips = {clip_of(n) for n in names}
    expected = set(TRAIN_CLIPS) - {held_out}
    if clips != expected:
        raise ValueError(f"the fold without {held_out or 'nothing'} holds tiles of {sorted(clips)}, expected {sorted(expected)}")
    source = {p.relative_to(all_tiles).as_posix(): p for p in tile_files(all_tiles)}
    wanted = {n for n in source if clip_of(n) != held_out}
    if names != wanted:
        raise ValueError(f"the fold differs from the tile set: {len(wanted - names)} files are missing, {len(names - wanted)} are extra")
    hidden = {sha256(p) for n, p in source.items() if clip_of(n) == held_out and p.suffix == ".jpg"}
    copies = [n for n in names if n.endswith(".jpg") and sha256(fold / n) in hidden]
    if copies:
        raise ValueError(f"the fold holds pictures of the held-out clip {held_out} under other names: {copies[:3]}")
    return {"tiles": sum(n.endswith(".jpg") for n in names), "clips": sorted(clips), "digest": tiles_digest(fold)}
