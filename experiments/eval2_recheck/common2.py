import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import cv2, numpy as np
from avd.common import load_json, save_json, FRAMES
from avd.distance import view_of, distances
from avd.boxes import iou_matrix
S = Path(__file__).parent
FR = [f"{i:05d}.jpg" for i in range(1, 29)]
YES = ("car", "truck_or_bus")
_img = {}
def img(n):
    if n not in _img:
        if len(_img) > 3: _img.pop(next(iter(_img)))
        _img[n] = cv2.imread(str(FRAMES / n if "/" in n else FRAMES / "eval2" / n))
    return _img[n]
def review(): return load_json(ROOT / "data/review/eval2.json")
def clusters(n): return load_json(ROOT / f"results/workflow/eval_clusters/eval2_{n[:5]}.json")["clusters"]
