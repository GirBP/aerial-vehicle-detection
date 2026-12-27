"""Shared constants and helpers for the whole pipeline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CONFIGS = ROOT / "configs"
VIDEOS = ROOT / "data" / "videos"
FRAMES = ROOT / "data" / "frames"
LABELS_RAW = ROOT / "data" / "labels_raw"  # teacher output, untouched
LABELS = ROOT / "data" / "labels"  # after review
LABELS_AUTO = ROOT / "data" / "labels_auto"  # ensemble output
GOLDEN = ROOT / "data" / "golden.json"
REVIEW = ROOT / "data" / "review"
YOLO_DS = ROOT / "data" / "yolo"
MODELS = ROOT / "models"  # downloaded weights of the teachers, not in git
RESULTS = ROOT / "results"

TRAIN_CLIPS = ["A", "B", "C", "D"]
EVAL_CLIPS = ["eval", "eval2"]  # eval2 (pexels.com/video/31108973) was added for the 200-400 m band, which eval lacks

# Distance bands in metres; the distance model is in avd/distance.py
BANDS = [(0.0, 200.0), (200.0, 400.0)]
BAND_NAMES = ["0-200m", "200-400m"]

# Resolution the shipped detector works at (long side, px). Frames are resized to it.
WORK_LONG = 1920
TILE = 640
MIN_SCORE = 0.01  # the detector returns no box below this score, and AP does not look below it

COCO_VEHICLE = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def load_json(p: Path):
    return json.loads(Path(p).read_text())


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(obj) -> str:
    """Hash of a JSON-like value that does not depend on the order of keys."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def save_json(obj, p: Path):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))
