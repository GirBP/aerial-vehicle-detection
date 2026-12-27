"""Score the saved predictions of steps 2 and 3 again: corrected AP, today's human labels, the selection rule of avd/selection.py.

Nothing is trained or predicted. The trainings of those steps used the tiles from before the last correction (one box on A/00005), an L4 and
torch 2.14.1; they are history and are not a control for the paired comparison of kd and control.

  -> results/rescored_history.json and results/rescored_history.txt
"""
import statistics as st

from avd.common import BAND_NAMES, FRAMES, GOLDEN, LABELS, RESULTS, TRAIN_CLIPS, WORK_LONG, load_json, save_json
from avd.crossval import VARIANTS, run_name
from avd.distance import frame_size, view_of
from avd.metrics import ap_of, matched
from avd.selection import report, score

COLAB = RESULTS / "colab"


def frames_with_current_labels(saved: list, clip: str) -> list[dict]:
    """Saved predictions with the reference of today. The order of the saved frames is the order of the golden names."""
    names, labels, s = sorted(load_json(GOLDEN)[clip]), load_json(LABELS / f"{clip}.json"), WORK_LONG / max(frame_size(clip))
    if len(saved) != len(names):
        raise ValueError(f"{clip}: {len(saved)} saved frames, {len(names)} golden ones")
    return [{"gt": [[v * s for v in b[:4]] for b in labels[n]], "pred": f["pred"], "view": view_of(clip, n, s)} for n, f in zip(names, saved)]


def main():
    runs = {f"{v} (40 epochs)": (COLAB / "step3_results" / "predictions", v, 40) for v in VARIANTS}
    runs["base (100 epochs)"] = (COLAB / "step2_results" / "predictions", "base", 100)
    out = {}
    for title, (folder, variant, epochs) in runs.items():
        by_seed = {}
        for s in (0, 1, 2):
            files = {c: folder / f"{run_name(c, epochs, s, variant)}.json" for c in TRAIN_CLIPS}
            if all(f.exists() for f in files.values()):
                by_seed[s] = {c: frames_with_current_labels(load_json(f), c) for c, f in files.items()}
        best = score(by_seed)
        own = report(by_seed, best["conf"])
        aps = [ap_of(matched([f for c in TRAIN_CLIPS for f in d[c]])) for d in by_seed.values()]
        out[title] = {"seeds": best["seeds"], "conf": best["conf"], "mean_band_f1": best["mean_band_f1"], "ap50": aps, "report": own}
    save_json({"frames": {c: len(load_json(GOLDEN)[c]) for c in TRAIN_CLIPS}, "labels": {c: str((LABELS / f"{c}.json").relative_to(RESULTS.parent)) for c in TRAIN_CLIPS},
               "meta": {c: load_json(FRAMES / c / "meta.json") for c in TRAIN_CLIPS}, "runs": out}, RESULTS / "rescored_history.json")
    lines = ["Predictions of steps 2 and 3, scored again. Held-out clips, 24 golden frames, whole frame at 1920 px.",
             f"{'variant':24s} seeds  AP@0.5          mean band F1  conf   " + "  ".join(f"{b} rate/prec" for b in BAND_NAMES) + "   AP by held-out clip"]
    for title, r in sorted(out.items(), key=lambda kv: -kv[1]["mean_band_f1"]):
        ap = f"{st.mean(r['ap50']):.3f}" + (f" ± {st.stdev(r['ap50']):.3f}" if len(r["ap50"]) > 1 else "        ")
        b = "  ".join(f"{x['detection_rate']:6.2f} / {x['precision'] or 0:4.2f}   " for x in r["report"]["bands"].values())
        clips = "  ".join(f"{c} {st.mean(v['ap'].values()):.3f}" for c, v in r["report"]["clips"].items())
        lines.append(f"{title:24s} {len(r['seeds']):5d}  {ap}   {r['mean_band_f1']:.3f}         {r['conf']:.2f}   {b} {clips}")
    (RESULTS / "rescored_history.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
