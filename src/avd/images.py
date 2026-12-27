"""Reading frames."""
from pathlib import Path

import cv2


def read_image(path: str | Path):
    """cv2.imread returns None for a missing or broken file; here it is an error with the path in it."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return img
