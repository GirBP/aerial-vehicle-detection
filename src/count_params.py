"""Print parameter count / GFLOPs of the detector and fail if it breaks the parameter budget."""
import sys

from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

from avd.common import CONFIGS
from avd.detector import check_budget, count_params

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else str(CONFIGS / "tiny.yaml")
    m = YOLO(path).model
    print(f"{path}: {count_params(m):,} parameters, {get_flops(m, 640):.2f} GFLOPs @640")
    for i, layer in enumerate(m.model):
        print(f"  {i:2d} {layer.__class__.__name__:10s} {count_params(layer):>8,}")
    check_budget(m)
