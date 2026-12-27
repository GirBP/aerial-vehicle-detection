"""Compare candidate teachers on the golden set (hand-checked frames of the training clips).

Every teacher runs through the same tiling as autolabel.py, on the same frames, and is scored against
data/labels/<clip>.json. Writes results/teachers/<name>.json (raw predictions) and results/teachers.json (scores).

Caveat kept in the output: the golden boxes started from YOLO-World x proposals, so that teacher has a home advantage.
"""
import argparse
import time

import numpy as np

from avd.boxes import iou_matrix
from avd.common import BAND_NAMES, FRAMES, LABELS, ROOT, load_json, save_json
from avd.distance import bands_of, view_of
from avd.images import read_image
from avd.teachers import PROMPTS, build, label_frame

OUT = ROOT / "results" / "teachers"
MOTO = PROMPTS.index("motorcycle")


def score(pred: dict, gold: dict, thr_iou: float, moto: bool) -> dict:
    """Greedy matching in order of confidence, pooled over all frames; one golden box takes one prediction."""
    rows, n_gold, gband, clips = [], 0, [], []  # rows: (conf, is_tp, iou, gold index or -1)
    for key, g in gold.items():
        g = np.array([b[:4] for b in g], np.float32).reshape(-1, 4)
        p = np.array([b for b in pred[key] if moto or int(b[5]) != MOTO], np.float32).reshape(-1, 6)
        p = p[np.argsort(-p[:, 4])]
        gband += [2 if k is None else k for k in bands_of(g, view_of(*key.split("/")))]
        clips += [key[0]] * len(g)
        taken = np.zeros(len(g), bool)
        m = iou_matrix(p, g) if len(p) and len(g) else np.zeros((len(p), len(g)))
        for i in range(len(p)):
            j = int(np.argmax(np.where(taken, -1, m[i]))) if len(g) else -1
            if j >= 0 and not taken[j] and m[i, j] >= thr_iou:
                taken[j] = True
                rows.append((p[i, 4], 1, m[i, j], n_gold + j, key[0]))
            else:
                rows.append((p[i, 4], 0, 0.0, -1, key[0]))
        n_gold += len(g)
    rows.sort(key=lambda r: -r[0])
    conf = np.array([r[0] for r in rows])
    tp = np.cumsum([r[1] for r in rows])
    prec, rec = tp / (np.arange(len(rows)) + 1), tp / max(n_gold, 1)
    ap = float(np.trapezoid(np.maximum.accumulate(prec[::-1])[::-1], rec)) if len(rows) else 0.0
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    k = int(np.argmax(f1))
    gband, clips = np.array(gband), np.array(clips)

    def at(i: int) -> dict:
        hit = np.zeros(n_gold, bool)
        hit[[r[3] for r in rows[:i + 1] if r[1]]] = True
        ious = [r[2] for r in rows[:i + 1] if r[1]]
        fp_clip = {c: sum(1 for r in rows[:i + 1] if not r[1] and r[4] == c) for c in sorted(set(clips))}
        return {"conf": round(float(conf[i]), 3), "precision": round(float(prec[i]), 3), "recall": round(float(rec[i]), 3),
                "f1": round(float(f1[i]), 3), "tp": int(tp[i]), "fp": int(i + 1 - tp[i]), "fn": int(n_gold - tp[i]),
                "mean_iou": round(float(np.mean(ious)), 3) if ious else 0.0,
                "recall_by_band": {n: [int(hit[gband == b].sum()), int((gband == b).sum())] for b, n in enumerate([*BAND_NAMES, ">400m"])},
                "recall_by_clip": {c: [int(hit[clips == c].sum()), int((clips == c).sum())] for c in sorted(set(clips))},
                "fp_by_clip": fp_clip}

    i30 = int(np.searchsorted(-conf, -0.3, side="right")) - 1  # the threshold the pipeline uses now
    return {"ap": round(ap, 3), "golden_boxes": n_gold, "best_f1": at(k), "at_conf_0.30": at(i30) if i30 >= 0 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolov8x-worldv2.pt", "yoloe-11l-seg.pt", "yolo11x.pt", "yolo11m.pt"])
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    gold = {}
    for clip in "ABCD":
        for name, boxes in load_json(LABELS / f"{clip}.json").items():
            gold[f"{clip}/{name}"] = boxes
    summary = load_json(ROOT / "results" / "teachers.json") if (ROOT / "results" / "teachers.json").exists() else {}
    for name in a.models:
        tag = name.replace(".pt", "")
        f = OUT / f"{tag}.json"
        if f.exists():
            saved = load_json(f)
            pred, sec = saved["pred"], saved["sec_per_frame"]
        else:
            model, pred, t0 = build(name), {}, time.time()
            for key in gold:
                pred[key] = label_frame(model, read_image(FRAMES / key), a.conf, a.device)
            sec = round((time.time() - t0) / len(gold), 2)
            save_json({"model": name, "prompts": PROMPTS, "conf_floor": a.conf, "sec_per_frame": sec, "pred": pred}, f)
            del model
        summary[tag] = {"sec_per_frame": sec,
                        **{f"iou{int(t * 100)}{'_with_moto' if m else ''}": score(pred, gold, t, m)
                           for t in (0.5, 0.3) for m in (False, True)}}
        b = summary[tag]["iou50"]["best_f1"]
        print(f"{tag}: AP {summary[tag]['iou50']['ap']}  best F1 {b['f1']} (P {b['precision']} R {b['recall']} conf {b['conf']})  {sec}s/frame", flush=True)
        summary["_note"] = ("Golden set: 24 hand-checked frames (6 per clip A-D), motorcycles not labelled. "
                            "Its boxes started from yolov8x-worldv2 proposals, which favours that teacher.")
        save_json(summary, ROOT / "results" / "teachers.json")


if __name__ == "__main__":
    main()
