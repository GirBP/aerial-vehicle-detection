"""Take the final detector out of the archive of the final training, clean it and prove that it stands on its own.

  import_final.py avd_kd_results_full-<protocol>.zip   -> weights/vehicle_wide.pt, results/final/model.json

It also takes the archive kd_final_<variant>_full-<protocol>.zip alone.

1. The archive, the run and the choice behind it are checked against results/kd/selection.json.
2. The checkpoint is saved again without the training arguments, folder names and git data that Ultralytics writes into it.
3. A new process that knows neither this project nor the teacher opens the file, counts all parameters, frozen ones too, and predicts the
   golden frames of the training clips. The boxes must agree with those from the machine that trained the detector.

The weights get their name only after all of this. model.json ties them to the exact selection.json: its hash, the winner, the threshold, the
protocol and the inference settings; freeze_decision.py compares them again. A trial never goes into the final folders.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

from avd.archive import Refused, inner, unpack
from avd.boxes import iou_matrix
from avd.common import FRAMES, RESULTS, ROOT, load_json, sha256
from avd.control import ACCEPTANCE, choice_of, save_atomic
from avd.detector import PARAM_LIMIT, Inference
from avd.kdrun import problems_of

# Runs in a process of its own, without the folder of this project on its path
ALONE = """
import json, sys
import cv2
from ultralytics import YOLO
weights, frames, cfg, device = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]), sys.argv[4]
m = YOLO(weights)
p = list(m.model.parameters())
out = {"parameters": sum(x.numel() for x in p), "names": m.model.names, "type": type(m.model).__name__, "boxes": {}}
for key, f in frames.items():
    img = cv2.imread(f)
    s = cfg["long_side"] / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    r = m.predict(img, imgsz=cfg["long_side"], conf=cfg["min_score"], iou=cfg["nms_iou"], max_det=cfg["max_det"], device=device, verbose=False)[0]
    out["boxes"][key] = [[*map(float, b), float(c)] for b, c in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist())]
out["project_modules"] = sorted(k for k in sys.modules if k.split(".")[0] == "avd")
print("RESULT" + json.dumps(out))
"""


def clean_checkpoint(source: Path, target: Path):
    import torch
    from ultralytics import __version__
    from ultralytics.nn.tasks import load_checkpoint
    model, keep = load_checkpoint(source)[0], {"task": "detect", "imgsz": 640}
    model.args, model.criterion = dict(keep), None
    if hasattr(model, "pt_path"):
        del model.pt_path
    model.yaml = {k: v for k, v in model.yaml.items() if k != "yaml_file"}
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.half(), "train_args": keep, "date": date.today().isoformat(), "version": __version__,
                "license": "AGPL-3.0 (https://ultralytics.com/license)"}, target)


def alone(weights: Path, frames: dict[str, str], cfg: dict, device: str) -> dict:
    with tempfile.TemporaryDirectory() as empty:
        r = subprocess.run([sys.executable, "-c", ALONE, str(weights), json.dumps(frames), json.dumps(cfg), device], capture_output=True, text=True, cwd=empty)
    if r.returncode:
        raise Refused(f"the detector does not open on its own:\n{r.stderr[-1500:]}")
    return json.loads(r.stdout[r.stdout.rindex("RESULT") + 6:])


def agreement(ours: list, theirs: list, least: float) -> float:
    """Share of the boxes with a score of at least `least` that have a partner (IoU over 0.9, score within 0.02) on the other side."""
    a, b = (np.array([r for r in x if r[4] >= least], float).reshape(-1, 5) for x in (ours, theirs))
    if len(a) == 0 or len(b) == 0:
        return float(len(a) == len(b))
    near = (iou_matrix(a[:, :4], b[:, :4]) > 0.9) & (np.abs(a[:, None, 4] - b[None, :, 4]) < 0.02)
    return float((near.any(1).sum() + near.any(0).sum()) / (len(a) + len(b)))


def same_choice(a: dict, b: dict) -> bool:
    """The remark that the scoring code has changed since the package was built does not make it another choice; other numbers do."""
    plain = lambda s: {k: v for k, v in s.items() if k != "rule_changed_since_packing"}
    return plain(a) == plain(b)


def inspect(weights: Path, there: dict, choice: dict, device: str) -> dict:
    """The part of model.json that the clean process establishes; raises unless every point of ACCEPTANCE holds."""
    frames = {f"{c}/{n}": str(FRAMES / c / n) for c, d in there.items() for n in d}
    got = alone(weights, frames, choice["inference"], device)
    same = [agreement(got["boxes"][k], there[k.split("/")[0]][k.split("/")[1]]["pred"], choice["conf"]) for k in frames]
    checks = dict(zip(ACCEPTANCE, (got["parameters"] < PARAM_LIMIT, got["names"] == {"0": "vehicle"}, got["type"] == "DetectionModel",
                                   not got["project_modules"], min(same) > 0.95), strict=True))
    for k, v in checks.items():
        print(f"{'ok ' if v else 'NO '} {k}")
    if not all(checks.values()):
        raise Refused(f"the detector is not accepted: {[k for k, v in checks.items() if not v]}, {got['parameters']} parameters, agreement {min(same):.3f}")
    return {"parameters": got["parameters"], "checks": checks, "agreement_per_frame": [round(v, 4) for v in same], "device": device}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--selection", type=Path, default=RESULTS / "kd" / "selection.json")
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "vehicle_wide.pt")
    ap.add_argument("--out", type=Path, default=RESULTS / "final")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    choice, bound, final = load_json(a.selection), choice_of(a.selection), [(ROOT / "weights").resolve(), (RESULTS / "final").resolve()]
    if choice.get("trial") is not False and any(p.resolve().is_relative_to(f) for p in (a.weights, a.out) for f in final):
        raise Refused("a trial never goes into weights/ or results/final: give it another --weights and --out")
    draft, model, written = a.weights.with_name(f".{a.weights.stem}.unchecked.pt"), a.out / "model.json", False
    if a.weights.exists() or (model.exists() and load_json(model).get("weights") != a.weights.name):  # without its weights it is the rest of a cut-off import
        raise Refused(f"{a.weights if a.weights.exists() else model} exists: the final detector is trained and imported once")
    if Inference(**choice["inference"]) != Inference():
        raise Refused("the choice was made with other inference settings than this code has")
    a.weights.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            archive, name = inner(a.archive, "kd_final", Path(tmp) / "results")[0], f"{choice['winner']}_none_s0"
            m = unpack(archive, Path(tmp) / "final")
            if m.get("runs") != [name] or not same_choice(load_json(Path(tmp) / "final" / "selection.json"), choice):
                raise Refused(f"{archive.name} holds {m.get('runs', 'no final run')}, made after another choice than {a.selection}")
            folder = Path(tmp) / "final" / "runs" / name
            if wrong := problems_of(folder, choice["protocol_id"]):
                raise Refused("; ".join(wrong))
            rec, there = load_json(folder / "record.json"), load_json(folder / "predictions.json")
            clean_checkpoint(folder / "weights.pt", draft)
        found = inspect(draft, there, choice, a.device)
        # model.json first, the weights last: they get their name only when everything about them is written down
        save_atomic({"weights": a.weights.name, "sha256": sha256(draft), "bytes": draft.stat().st_size, "variant": rec["variant"], "trial": choice.get("trial"),
                     "selection": bound, **found, "archive": {"name": a.archive.name, "sha256": sha256(a.archive)},
                     "training": {k: rec[k] for k in ("run_id", "protocol_id", "environment", "train_seconds", "peak_memory", "fold", "initial_weights")}}, model)
        written = True
        os.replace(draft, a.weights)
    finally:
        draft.unlink(missing_ok=True)
        if written and not a.weights.exists():
            model.unlink(missing_ok=True)
    print(f"{a.weights}: {found['parameters']:,} parameters, sha256 {sha256(a.weights)}")


if __name__ == "__main__":
    try:
        main()
    except Refused as e:
        raise SystemExit(f"REFUSED: {e}") from None
