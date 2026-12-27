"""Two-stage labelling with a cheap language model, checked on the golden set.

Stage 1 (search): the model marks vehicles on enlarged tiles and on the whole frame.
Stage 2 (check): every candidate is shown alone in its own crop, VOTES times, and classified; only a unanimous
"car" / "truck_or_bus" becomes a label, a split vote becomes an ignore zone, the rest is dropped.

Writes results/llm_golden/<clip>_<frame>.json (cached: a finished frame is not paid for twice) and
results/llm_golden.json with the scores against data/labels/<clip>.json.
"""
import argparse
from collections import Counter

import numpy as np

from avd.boxes import iou_matrix
from avd.common import BAND_NAMES, FRAMES, LABELS, ROOT, load_json, save_json
from avd.distance import bands_of, view_of
from avd.images import read_image
from avd.llm import MODEL, VOTES, Caller, check, decide_votes, load_env, search

OUT = ROOT / "results" / "llm_golden"
def evaluate(frames: dict, gold: dict) -> dict:
    out = {}
    variants = {"search_only": lambda c: True, "majority": lambda c: sum(v in ("car", "truck_or_bus") for v in c["votes"]) * 2 > VOTES,
                "unanimous": lambda c: c["decision"] == "label"}
    for name, keep in variants.items():
        for thr in (0.5, 0.3):
            tp = fp = n = 0
            ious, bands, hits, per_clip = [], [], [], {}
            for key, g in gold.items():
                g = np.array([b[:4] for b in g], np.float32).reshape(-1, 4)
                p = np.array([c["b"] for c in frames[key]["candidates"] if keep(c)], np.float32).reshape(-1, 4)
                m = iou_matrix(p, g) if len(p) and len(g) else np.zeros((len(p), len(g)))
                taken = np.zeros(len(g), bool)
                for i in np.argsort(-m.max(1)) if m.size else []:  # best-fitting predictions choose first
                    j = int(np.argmax(np.where(taken, -1, m[i])))
                    if not taken[j] and m[i, j] >= thr:
                        taken[j] = True
                        ious.append(float(m[i, j]))
                t = int(taken.sum())
                tp, fp, n = tp + t, fp + len(p) - t, n + len(g)
                c = per_clip.setdefault(key[0], [0, 0, 0])
                c[0], c[1], c[2] = c[0] + t, c[1] + len(g), c[2] + len(p) - t
                for k, hit in zip(bands_of(g, view_of(*key.split("/"))), taken):
                    bands.append(2 if k is None else k)
                    hits.append(hit)
            bands, hits = np.array(bands), np.array(hits)
            pr, rc = tp / max(tp + fp, 1), tp / max(n, 1)
            out[f"{name}_iou{int(thr * 100)}"] = {
                "precision": round(pr, 3), "recall": round(rc, 3), "f1": round(2 * pr * rc / max(pr + rc, 1e-9), 3),
                "tp": tp, "fp": fp, "fn": n - tp, "mean_iou": round(float(np.mean(ious)), 3) if ious else 0.0,
                "recall_by_band": {nm: [int(hits[bands == b].sum()), int((bands == b).sum())] for b, nm in enumerate([*BAND_NAMES, ">400m"])},
                "tp_gold_fp_by_clip": per_clip}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="frames like A/00001.jpg; default: the whole golden set")
    ap.add_argument("--effort", default="medium")
    a = ap.parse_args()
    load_env()
    gold = {f"{clip}/{name}": boxes for clip in "ABCD" for name, boxes in load_json(LABELS / f"{clip}.json").items()}
    keys = a.only or list(gold)
    frames = {}
    for key in keys:
        f = OUT / (key.replace("/", "_").replace(".jpg", "") + ".json")
        if f.exists():
            frames[key] = load_json(f)
            continue
        img = read_image(FRAMES / key)
        s_call, c_call = Caller(a.effort), Caller(a.effort)
        boxes = search(s_call, img)
        votes = check(c_call, img, boxes)
        frames[key] = {"model": MODEL, "effort": a.effort, "votes_per_box": VOTES, "long_side": max(img.shape[:2]),
                       "candidates": [{"b": [round(v, 1) for v in b], "votes": v, "decision": decide_votes(v)} for b, v in zip(boxes, votes)],
                       "search": {"usage": s_call.usage, "cost_usd": round(s_call.cost(), 5)},
                       "check": {"usage": c_call.usage, "cost_usd": round(c_call.cost(), 5)}}
        save_json(frames[key], f)
        d = Counter(c["decision"] for c in frames[key]["candidates"])
        print(f"{key}: {len(boxes)} candidates -> {dict(d)}  ${frames[key]['search']['cost_usd'] + frames[key]['check']['cost_usd']:.4f}", flush=True)
    sub = {k: gold[k] for k in keys}
    res = evaluate(frames, sub)
    cost = {s: round(sum(frames[k][s]["cost_usd"] for k in keys), 4) for s in ("search", "check")}
    kinds = Counter(v for k in keys for c in frames[k]["candidates"] for v in c["votes"])
    agree = sum(len(set(c["votes"])) == 1 for k in keys for c in frames[k]["candidates"]) / max(sum(len(frames[k]["candidates"]) for k in keys), 1)
    summary = {"frames": len(keys), "model": MODEL, "cost_usd": cost, "votes": dict(kinds), "all_votes_identical": round(agree, 3),
               "decisions": dict(Counter(c["decision"] for k in keys for c in frames[k]["candidates"])), "scores": res}
    if not a.only:
        save_json(summary, ROOT / "results" / "llm_golden.json")
    print(cost, summary["decisions"], "identical votes", summary["all_votes_identical"])
    for k, v in res.items():
        print(k, v["precision"], v["recall"], v["f1"], "tp/fp/fn", v["tp"], v["fp"], v["fn"], "iou", v["mean_iou"], v["recall_by_band"])


if __name__ == "__main__":
    main()
