"""Short check of the distillation term on real training tiles, before the paid runs (avd/kdcheck.py). Nothing is trained or validated.

  scales   for every fold: detection loss and term, their gradients on the student at the start of a training and near its end, area shares
  signals  what the teacher still sees after the flips, turns and mosaics

  -> results/kd_check/scales.json, results/kd_check/signals.json
"""
import argparse
import os
import tempfile
from pathlib import Path

# As in train.py: beyond this share of memory macOS would start swapping instead of failing
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.6")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")

import numpy as np
import torch
from ultralytics import YOLO

from avd.common import CONFIGS, MODELS, RESULTS, ROOT, TRAIN_CLIPS, load_json, save_json
from avd.crossval import make_fold, run_name
from avd.distill import Distiller, KDConfig, load_teacher
from avd.kdcheck import choose_weight, gradient_scales, ready_trainer, teacher_signals, tiles_with_doubt
from avd.training import VARIANT, weights_digest

TILES, OUT = ROOT / "data" / "yolo_v2", RESULTS / "kd_check"
EARLIER = RESULTS / "colab" / "step3_results" / "weights"  # `all` of step 3, trained on the same three clips: stands for the late phase


def scales(a, work: Path):
    kd, file = KDConfig(weight=1.0, chunk=a.chunk), OUT / "scales.json"
    tiles_with_doubt(TILES, work / "tiles")
    out = load_json(file) if file.exists() else {}
    for c in a.held_out:
        fold = work / f"fold_{c}"
        make_fold(work / "tiles", fold, c)
        (fold / "data.yaml").write_text((work / "tiles" / "data.yaml").read_text().replace(str(work / "tiles"), str(fold)))
        t = ready_trainer(fold / "data.yaml", work, kd, a.teacher, a.batch, a.device)
        before = weights_digest(t.distiller.teacher)
        trained = YOLO(str(EARLIER / f"{run_name(c, 40, 0, VARIANT)}.pt")).model.float().state_dict()
        rows = {"start": gradient_scales(t, a.batches), "late": gradient_scales(t, a.batches, trained)}
        r = {k: round(float(np.median([x["ratio"] for x in v])), 4) for k, v in rows.items()}
        out[c] = {"batch": a.batch, "device": a.device, "kd": kd.as_dict(), "median_ratio": r, "teacher_unchanged": weights_digest(t.distiller.teacher) == before,
                  "all_finite": all(x["finite"] for v in rows.values() for x in v), "batches": rows}
        save_json(out, file)
        print(f"without {c}: gradient of the term / of the detection loss {r}, finite {out[c]['all_finite']}, "
              f"teacher unchanged {out[c]['teacher_unchanged']}", flush=True)
        for phase, v in rows.items():
            x = v[0]
            print(f"   {phase}: detection {x['detection_loss']}, term {x['kd_levels']}, cosine {x['cosine']}, "
                  f"{x['vehicles']} vehicles, {x['doubtful']} doubtful", flush=True)
            for k in ("vehicles", "doubtful", "background"):  # mean over the batches and the three levels
                area, share = (np.mean([lv[k][m] for y in v for lv in y["area_shares"]]) for m in ("area", "of_term"))
                print(f"      {k:10s} {area:.3f} of the area, {share:.3f} of the term", flush=True)
    if set(out) == set(TRAIN_CLIPS):
        choice = choose_weight({c: r["median_ratio"] for c, r in out.items()})
        save_json(choice, OUT / "weight.json")
        print("weight of the term:", choice)


def signals(a, work: Path):
    student = YOLO(str(CONFIGS / "wide.yaml")).model.to(a.device)
    d = Distiller(student, load_teacher(a.teacher, torch.device(a.device)), KDConfig(chunk=a.chunk))
    r = teacher_signals(d, TILES, a.per_clip)
    save_json(r, OUT / "signals.json")
    for k, v in r["transforms"].items():
        print(f"{k:14s} AUC by level {v['auc_by_level_4_8_16']}  boxed by the teacher {v['boxed_by_teacher']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["scales", "signals"])
    ap.add_argument("--held-out", nargs="+", choices=TRAIN_CLIPS, default=TRAIN_CLIPS)
    ap.add_argument("--teacher", default=str(MODELS / "yolo26x.pt"))
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--per-clip", type=int, default=2)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        {"scales": scales, "signals": signals}[a.what](a, Path(tmp))


if __name__ == "__main__":
    main()
