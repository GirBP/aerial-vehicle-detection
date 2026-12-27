"""Train the tiny detector from scratch on the tile dataset."""
import argparse
import os

# Hard limit for MPS memory: 0.5 of the recommended 11.8 GB = 5.9 GB. The default (1.7) is above the physical 16 GB, so
# instead of an out-of-memory error macOS starts swapping. Read by the allocator once, so it is set before torch is used.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.15")

from ultralytics import YOLO

from avd.common import ROOT, YOLO_DS
from avd.detector import TRAIN_ARGS, check_budget


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=str(ROOT / "configs" / "tiny.yaml"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--data", default=str(YOLO_DS / "data.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-val", action="store_true", help="skip validation during training (models are compared by eval_golden.py)")
    a = ap.parse_args()
    model = YOLO(a.cfg)
    n = check_budget(model.model)
    print(f"parameters: {n:,}")
    # Ultralytics forces workers=0 on MPS in BaseTrainer.__init__; the loaders are built after this callback
    model.add_callback("on_pretrain_routine_start", lambda tr: setattr(tr.args, "workers", a.workers))
    model.train(data=a.data, epochs=a.epochs, batch=a.batch, device=a.device, project=str(ROOT / "runs"), name=a.name, exist_ok=True,
                seed=a.seed, workers=a.workers, val=not a.no_val, **TRAIN_ARGS)
    used = model.trainer.batch_size
    if used != a.batch:  # Ultralytics halves the batch on out of memory in the first epoch
        print(f"WARNING: trained with batch={used} instead of {a.batch} (out of memory), not comparable with other runs")


if __name__ == "__main__":
    main()
