"""Merging the boxes of the teachers and of the language model into clusters, and deciding what each cluster becomes."""
import numpy as np

from avd.boxes import iou_matrix
from avd.common import RESULTS
from avd.teachers import PROMPTS

W = RESULTS / "workflow"
TEACHERS = ["yolo26x", "owlv2-base"]  # order = whose box geometry is trusted first
MOTO = PROMPTS.index("motorcycle")
FLOOR, MERGE_IOU = 0.10, 0.45
YES = ("car", "truck_or_bus")
VOTES_N = 3


def key_file(key: str) -> str:
    return key.replace("/", "_").replace(".jpg", "") + ".json"


def clusters_of(key: str, teacher: dict, haiku: dict) -> list:
    """Greedy merge: a box joins the first cluster whose reference box it overlaps, else starts a new one."""
    out = []
    rows = [(t, b[:4], b[4], None) for t in TEACHERS for b in sorted(teacher[t][key], key=lambda b: -b[4])
            if b[4] >= FLOOR and int(b[5]) != MOTO]
    rows += [("haiku", c["b"], None, c["votes"]) for c in haiku["candidates"]]
    for src, b, conf, votes in rows:
        ious = iou_matrix(np.array([b], np.float32), np.array([c["b"] for c in out], np.float32))[0] if out else []
        j = int(np.argmax(ious)) if len(ious) else -1
        if j >= 0 and ious[j] < MERGE_IOU:  # small boxes: a centre inside the other box with some overlap is the same object
            r = out[j]["b"]
            inside = (r[0] <= (b[0] + b[2]) / 2 <= r[2] and r[1] <= (b[1] + b[3]) / 2 <= r[3]) or \
                     (b[0] <= (r[0] + r[2]) / 2 <= b[2] and b[1] <= (r[1] + r[3]) / 2 <= b[3])
            if not (inside and ious[j] >= 0.2):
                j = -1
        if j < 0:
            out.append({"b": [round(float(v), 1) for v in b], "conf": {}, "haiku": False, "votes": None})
            j = len(out) - 1
        c = out[j]
        if src == "haiku":
            if not c["haiku"]:
                c["haiku"], c["votes"] = True, votes
        else:
            c["conf"].setdefault(src, round(float(conf), 3))
    return out


def relative_size(allc: dict):
    """Adds c["rel"]: box area divided by the median area of the 5 nearest confidently detected vehicles (1.0 if there are
    fewer than 3). A motorcycle seen from above is several times smaller than the cars around it."""
    for v in allc.values():
        cl = v["clusters"]
        ref = [c for c in cl if max(c["conf"].values(), default=0) >= 0.5 and sum(x in YES for x in c["votes"]) == VOTES_N]
        ctr = np.array([[(c["b"][0] + c["b"][2]) / 2, (c["b"][1] + c["b"][3]) / 2] for c in ref], np.float32).reshape(-1, 2)
        area = np.array([(c["b"][2] - c["b"][0]) * (c["b"][3] - c["b"][1]) for c in ref], np.float32)
        for c in cl:
            b = c["b"]
            keep = np.array([r is not c for r in ref], bool)
            if keep.sum() < 3:
                c["rel"] = 1.0
                continue
            d = np.hypot(ctr[keep, 0] - (b[0] + b[2]) / 2, ctr[keep, 1] - (b[1] + b[3]) / 2)
            c["rel"] = round(float((b[2] - b[0]) * (b[3] - b[1]) / np.median(area[keep][np.argsort(d)[:5]])), 3)


def decide(c: dict, r: dict) -> str:
    yes = sum(v in YES for v in c["votes"])
    conf = max(c["conf"].values(), default=0.0)
    n_src = len(c["conf"]) + c["haiku"]
    strong = n_src >= r["src"] or conf >= r["conf"] or (r["temp"] and c["temp"] >= r["temp"] and len(c["conf"]) >= 1)
    moving = r.get("motion", 0) and c["motion"] >= r["motion"]  # evidence that depends on neither detector nor language model
    vetoed = (r.get("moto", 0) and c["moto"] >= r["moto"]) or c["rel"] < r.get("rel", 0)
    if yes >= r["yes"] and (strong or moving) and not vetoed and (not r["need_temp"] or c["temp"] >= 1 or not c["conf"]):
        return "label"
    if yes >= 1 or (n_src >= 2 and conf >= 0.2):
        return "ignore"
    return "drop"
