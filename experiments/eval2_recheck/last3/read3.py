"""Which boxes lay in a window that an Opus reader had read."""
import json, sys
from pathlib import Path
import make3 as _m
_w = _m.read_windows()
def was(n, b):
    x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; return any(w[0] <= x < w[2] and w[1] <= y < w[3] for w in _w[n])
