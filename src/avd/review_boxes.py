"""Boxes of the review state (data/review): ids, origin, rotation. Standard library only: the editor works without OpenCV."""
from __future__ import annotations

import math
import re
import secrets

ID_RE = re.compile(r"^[A-Za-z0-9]{1,16}$")


def source(box: dict) -> str:
    return "teacher" if box.get("o") is not None else "llm" if box.get("s") == "llm" else "human"


def give_ids(boxes: list) -> bool:
    """Make sure every box has a unique id; returns True if any id was assigned."""
    seen, changed = set(), False
    for b in boxes:
        i = b.get("id")
        if not (isinstance(i, str) and ID_RE.match(i)) or i in seen:
            i = f"T{b['o']}" if b.get("o") is not None and f"T{b['o']}" not in seen else None
            while i is None or i in seen:
                i = ("L" if b.get("s") == "llm" else "H") + secrets.token_hex(3)
            b["id"], changed = i, True
        seen.add(i)
    return changed


def corners(b: list, a: float) -> list:
    cx, cy, w, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]


def upright(box: dict, width: float = math.inf, height: float = math.inf) -> list:
    """Upright box that encloses a (possibly rotated) reviewed box."""
    a = box.get("a", 0.0)
    if not a:
        return list(box["b"])
    p = corners(box["b"], a)
    return [max(0.0, min(x for x, _ in p)), max(0.0, min(y for _, y in p)),
            min(width, max(x for x, _ in p)), min(height, max(y for _, y in p))]
