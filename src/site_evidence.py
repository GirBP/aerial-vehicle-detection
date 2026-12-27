"""Build the viewer from the same frozen frames, measured windows and scores as the report."""
import json
import math

import numpy as np

from avd.common import BAND_NAMES, EVAL_CLIPS, LABELS, RESULTS, ROOT, load_json, sha256
from avd.distance import bands_of, view_of
from avd.metrics import evaluate, match

SITE = ROOT / "site"
FINAL = RESULTS / "final"


def overlay(name, frame, conf):
    gt = np.array(frame["gt"], dtype=float).reshape(-1, 4)
    pred = np.array(frame["pred"], dtype=float).reshape(-1, 5)
    pred = pred[pred[:, 4] >= conf]
    ids = match(gt, pred)
    gb = bands_of(gt, frame["view"])
    pb = bands_of(pred, frame["view"])
    hits = [box[:4] for box, i in zip(pred, ids, strict=True) if i >= 0 and gb[i] is not None]
    false = [box[:4] for box, i, b in zip(pred, ids, pb, strict=True) if i < 0 and b is not None]
    missed = [box for i, box in enumerate(gt) if i not in ids and gb[i] is not None]
    ref = [box for i, box in enumerate(gt) if gb[i] is not None]
    counts = evaluate([frame], 1.0, conf)
    for k, group in (("tp", hits), ("fp", false), ("fn", missed)):
        if len(group) != sum(counts[b][k] for b in BAND_NAMES):
            raise ValueError((name, k))
    return {k: np.round(v, 2).tolist() for k, v in dict(hit=hits, fp=false, miss=missed, gt=ref).items()}


def build():
    protocol = load_json(RESULTS / "protocol.json")
    models = protocol["candidates"]
    frames = {}
    for c in EVAL_CLIPS:
        labels = load_json(LABELS / f"{c}.json")
        predictions = {}
        for key, spec in models.items():
            folder = FINAL if key == protocol["primary"] else RESULTS / "comparisons" / key
            decision = folder / "decision.json"
            d = load_json(decision)
            saved = load_json(folder / "predictions" / f"{c}.json")
            if (saved["decision_sha256"] != sha256(decision) or d["conf"] != spec["conf"]
                    or d["weights_sha256"] != spec["sha256"] or d["model_key"] != key or saved["clip"] != c):
                raise ValueError((key, c))
            predictions[key] = saved["frames"], d["frozen"]
        frames[c] = []
        for name in load_json(FINAL / "demo" / f"{c}_stills.json")["frames"]:
            path = f"{c}_{name}"
            digest = sha256(SITE / "frames" / path)
            still = dict(path=path, number=int(name[:-4]), models={})
            for key, (saved, frozen) in predictions.items():
                if digest != frozen[f"data/frames/{c}/{name}"]:
                    raise ValueError((path, key))
                scale = saved[name]["scale"]
                gt = [[x * scale for x in box[:4]] for box in labels[name]]
                frame = dict(gt=gt, pred=saved[name]["pred"], view=view_of(c, name, scale))
                layer = overlay(name, frame, models[key]["conf"])
                ref = layer.pop("gt")
                if still.setdefault("gt", ref) != ref:
                    raise ValueError((path, key, "reference mismatch"))
                still["models"][key] = dict(hit=layer["hit"], fp=layer["fp"], missed=len(layer["miss"]))
            frames[c].append(still)
    rows = load_json(RESULTS / "comparisons/comparison.json")
    for row in rows:
        if row["conf"] != models[row["model"]]["conf"]:
            raise ValueError((row["model"], "threshold mismatch"))
        folder = FINAL if row["model"] == "kd" else RESULTS / "comparisons" / row["model"]
        m = load_json(folder / "metrics.json")["clips"][row["clip"]]
        t = load_json(folder / "ttfd.json")["clips"][row["clip"]]["bands"][row["band"]]
        checks = {"ap50_both_bands": m["ap50_both_bands"], "ttfd_mean_s": t["ttfd_mean_s"], "detected": t["tracks"] - t["tracks_never_detected"]}
        band = m[row["band"]]
        checks.update(recall=band["detection_rate"], precision=band["precision"], fp_per_min=band["false_alarms_per_min"], gt=band["n_gt"])
        checks.update({k: band[k] for k in ("tp", "fp", "fn")})
        for k, v in checks.items():
            if row[k] != v and (row[k] is None or v is None or not math.isclose(row[k], v)):
                raise ValueError((row["model"], row["clip"], row["band"], k, row[k], v))
    return "const evidence = " + json.dumps(dict(frames=frames, rows=rows, models=models), allow_nan=False, separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    (SITE / "evidence.js").write_text(build(), encoding="utf-8")
