"""Run teachers on the neighbour frames (data/frames_nb) with the same tiling; results/workflow/nb_<model>.json."""
import sys

from avd.common import ROOT, load_json, save_json
from avd.images import read_image
from avd.teachers import build, label_frame

NB = ROOT / "data" / "frames_nb"


def main():
    for name in sys.argv[1:]:
        out = ROOT / "results" / "workflow" / f"nb_{name.replace('.pt', '')}.json"
        pred = load_json(out) if out.exists() else {}
        model = build(name)
        for key in load_json(NB / "index.json"):
            clip, fn = key.split("/")
            for tag in ("m", "p"):
                k = f"{key}:{tag}"
                f = NB / clip / f"{fn[:5]}_{tag}.jpg"
                if k not in pred and f.exists():
                    pred[k] = label_frame(model, read_image(f), 0.05, "mps")
            save_json(pred, out)
            print(name, key, flush=True)


if __name__ == "__main__":
    main()
