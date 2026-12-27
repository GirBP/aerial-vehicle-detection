"""Check the runs of the paired series again and repeat the choice at home. avd/merging.py says what is refused, avd/selection.py holds the rule.

  merge_kd.py avd_kd_results_full-<protocol>.zip   the one file of kd_colab.ipynb
                                                   -> results/kd/selection.json, results/kd/summary.md, results/kd/runs/...
  merge_kd.py kd_part1_full-<protocol>.zip kd_part2_full-<protocol>.zip    a series that was split between two machines
  --without-kd                                     only the control was trained
  --allow-different-gpu                            the machines had different GPUs; the difference is written into the summary
  --out DIR                                        another folder than results/kd
  --trial                                          the runs were made with --smoke: a test of the machinery, never a result; needs --out
"""
import argparse
from pathlib import Path

from avd.archive import Refused
from avd.common import RESULTS
from avd.merging import join

OUT = RESULTS / "kd"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archives", nargs="+", type=Path)
    ap.add_argument("--without-kd", action="store_true")
    ap.add_argument("--allow-different-gpu", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--trial", action="store_true")
    a = ap.parse_args(argv)
    if a.trial and not a.out:
        raise Refused("a trial needs its own folder: --out DIR")
    out = a.out or OUT
    print(join(a.archives, out, not a.without_kd, a.allow_different_gpu, a.trial))
    print(f"-> {out / 'selection.json'}")


if __name__ == "__main__":
    try:
        main()
    except Refused as e:
        raise SystemExit(f"REFUSED: {e}") from None
