"""How many labelled boxes fall into each distance band, per clip (rule 4 check)."""
import argparse

import numpy as np

from avd.common import BAND_NAMES, LABELS, LABELS_RAW, load_json
from avd.distance import band_of, distances, view_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args()
    for clip in a.clips:
        labels = load_json((LABELS_RAW if a.raw else LABELS) / f"{clip}.json")
        d = np.concatenate([distances([b for b in v if not a.raw or b[4] >= a.conf], view_of(clip, n)) for n, v in labels.items()])
        if len(d) == 0:
            print(f"{clip}: no boxes")
            continue
        counts = [int(sum(band_of(x) == i for x in d)) for i in range(len(BAND_NAMES))]
        beyond = int(sum(band_of(x) is None for x in d))
        pct = np.percentile(d, [5, 25, 50, 75, 95]).round(0).astype(int).tolist()
        print(f"{clip}: n={len(d)} " + " ".join(f"{n}={c}" for n, c in zip(BAND_NAMES, counts)) +
              f" >400m={beyond} | distance percentiles 5/25/50/75/95 = {pct} m")


if __name__ == "__main__":
    main()
