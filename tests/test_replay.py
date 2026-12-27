# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy==2.4.6", "opencv-python-headless==4.11.0.86"]
# ///
"""Recompute the recorded experiment from saved predictions, without loading weights or training."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import evaluate as ev
import evaluate_ttfd as tm
import site_evidence
from avd import control, selection
from avd.common import EVAL_CLIPS, GOLDEN, RESULTS, ROOT, TRAIN_CLIPS, load_json, sha256
from final_table import table


def require(ok, message):
    if not ok:
        raise ValueError(f"Verification failed: {message}")


def check(a, b, path):
    if isinstance(a, dict):
        require(a.keys() == b.keys(), path)
        for key, value in a.items():
            check(value, b[key], f"{path}/{key}")
    elif isinstance(a, (tuple, list)):
        require(len(a) == len(b), path)
        for i, (left, right) in enumerate(zip(a, b, strict=True)):
            check(left, right, f"{path}/{i}")
    elif isinstance(a, float):
        require(math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-8), f"{path}: {a} vs {b}")
    else:
        require(a == b, f"{path}: {a} vs {b}")


def validation():
    golden = load_json(GOLDEN)
    saved = load_json(RESULTS / "validation.json")
    candidates = {}
    for variant in ("control", "kd", "m", "m_then_x", "x_then_m", "joint"):
        paired = variant in selection.CANDIDATES
        runs = RESULTS / ("kd/runs" if paired else "comparisons/lovo")
        folds = {}
        for clip in TRAIN_CLIPS:
            path = runs / f"{variant}_no{clip}_s0"
            r = load_json(path / "record.json")
            require(r["status"] == "done" and r["seed"] == 0 and r["held_out"] == clip and not r["seen_in_training"], path)
            require(set(r["fold"]["clips"]) == set(TRAIN_CLIPS) - {clip}, path)
            require(sha256(path / "predictions.json") == r["files"]["predictions.json"], path)
            pred = load_json(path / "predictions.json")
            require(list(pred) == [clip] and sorted(pred[clip]) == sorted(golden[clip]), path)
            folds[clip] = ev.frames_of(clip, dict(sorted(pred[clip].items())))
        data = {0: folds}
        score = selection.score(data)
        ap = selection.report(data, score["conf"])["ap"][0]
        ref = saved[variant]
        check([score["conf"], score["mean_band_f1"], ap], [ref["conf"], ref["F1"], ref["AP50"]], variant)
        print(f"A-D  {variant:10} conf {score['conf']:.2f}  F1 {score['mean_band_f1']:.4f}  AP {ap:.4f}")
        if paired:
            candidates[variant] = data
    result = selection.choose(candidates)
    saved = load_json(RESULTS / "kd/selection.json")
    check([result["winner"], result["conf"]], [saved["winner"], saved["conf"]], "selection")
    return result["winner"], result["conf"]


def forecasts(folder, kind, decision):
    key = sha256(folder / "decision.json")
    data = {}
    for clip in EVAL_CLIPS:
        path = folder / kind / f"{clip}.json"
        p = load_json(path)
        require(p["decision_sha256"] == key and p["inference"] == decision.inference.as_dict() and p["clip"] == clip, path)
        names = control.measured_names(clip) if kind == "predictions" else list(map(str, tm.stretch(clip)[1]))
        require(set(names) == set(p["frames"]), path)
        data[clip] = {n: p["frames"][n] for n in names}
    return data


def test_replay():
    winner, conf = validation()
    protocol = load_json(RESULTS / "protocol.json")
    require(winner == protocol["primary"] and conf == protocol["candidates"][winner]["conf"], "primary")
    require(set(protocol["candidates"]) == {"control", "kd", "m_then_x", "g1"}, "candidates")
    for name, spec in protocol["candidates"].items():
        folder = RESULTS / ("final" if name == winner else f"comparisons/{name}")
        decision = control.load_decision(folder / "decision.json")
        key = sha256(folder / "decision.json")
        require(decision.conf == spec["conf"] and sha256(ROOT / "weights" / spec["weight"]) == spec["sha256"] == decision.weights_sha256, name)
        for file, digest in decision.frozen.items():
            if Path(file).suffix not in (".mp4", ".jpg"):
                require(sha256(ROOT / file) == digest, file)
        saved = forecasts(folder, "predictions", decision)
        scores = ev.measure({c: ev.frames_of(c, p) for c, p in saved.items()}, decision.conf)
        metrics = {"decision_sha256": key, "conf": decision.conf, "clips": scores}
        check(metrics, load_json(folder / "metrics.json"), name)
        print(f"Test {name:10} AP " + "  ".join(f"{c} {s['ap50_both_bands']:.4f}" for c, s in scores.items()))
        if name != winner:
            continue
        dense = forecasts(folder, "predictions_dense", decision)
        timings = {c: tm.measure_clip(c, p, decision.conf) for c, p in dense.items()}
        timings["all"] = tm.pooled(timings)
        times = {"decision_sha256": key, "conf": decision.conf, "clips": timings}
        check(times, load_json(folder / "ttfd.json"), "TTFD")
        text = table(metrics, times)
        require(text == (folder / "table.md").read_text(encoding="utf-8") and text in (ROOT / "README.md").read_text(encoding="utf-8"), "README")
        print(text)
    generated = site_evidence.build()
    require(generated == (ROOT / "site/evidence.js").read_text(encoding="utf-8"), "interactive report")
    print("OK: 24 folds, 4 detectors, primary TTFD and README. No model inference or training.")


if __name__ == "__main__":
    test_replay()
