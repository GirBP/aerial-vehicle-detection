"""Read the finished final measurement: where the detector misses, what its false alarms are, and how firm the differences between models are.

  analyze_final.py     -> results/final/analysis.md, results/final/analysis.json

Everything comes from files that already exist: the saved boxes of results/final and results/comparisons, the reference boxes, and the
held-out predictions of results/kd/runs. No detector is run. This is a reading of the result after the control clips were opened, so
nothing in it may be used to choose a model, a threshold or a setting.
"""
import argparse

import numpy as np

from avd.common import BAND_NAMES, EVAL_CLIPS, LABELS, RESULTS, TRAIN_CLIPS, load_json, save_json
from avd.distance import view_of
from avd.errors import FALSE_KINDS, FOUND, MISS_KINDS, best_possible_iou, explain
from avd.metrics import Matched, ap_of, evaluate, matched
from avd.selection import f1_per_band

FINAL, OTHERS, RUNS = RESULTS / "final", RESULTS / "comparisons", RESULTS / "kd" / "runs"
NAMES = {"final": "з дистиляцією (основна)", "control": "без дистиляції", "m_then_x": "YOLO26m, потім YOLO26x",
         "g1": "G1, зовнішні фото"}
SIZES = [(0, 16), (16, 24), (24, 36), (36, 60), (60, 96), (96, None)]
BOX_LIMIT = 96  # px: the longest side the head of `wide` can draw, see results/size_limits.json
BAND_UA = dict(zip(BAND_NAMES, ("0–200 м", "200–400 м")))
KIND_UA = {"below threshold": "рамка є, упевненість нижча за поріг", "inexact box": "рамка неточна", "nothing": "рамки немає",
           "on a vehicle": "друга або неточна рамка на машині", "background": "фон"}
RESAMPLES, BLOCK = 2000, 5  # control frames are consecutive seconds, so they are resampled in blocks of 5


def frames_of(clip: str, predicted: dict) -> list[dict]:
    """The input of the metrics, as evaluate.frames_of builds it: scripts do not import each other, and the decision froze evaluate.py."""
    labels = load_json(LABELS / f"{clip}.json")
    return [{"gt": [[v * p["scale"] for v in b[:4]] for b in labels[n]], "pred": p["pred"], "view": view_of(clip, n, p["scale"])}
            for n, p in predicted.items()]


def share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def breakdown(frames: list[dict], conf: float) -> dict:
    vehicles, false = [], []
    for fr in frames:
        v, f = explain(fr, conf)
        vehicles += v
        false += f
    out = {"bands": {}, "sizes": []}
    for b, name in enumerate(BAND_NAMES):
        mine = [v for v in vehicles if v["band"] == b]
        out["bands"][name] = {"vehicles": len(mine), "found": sum(v["kind"] == FOUND for v in mine),
                              "misses": {k: sum(v["kind"] == k for v in mine) for k in MISS_KINDS},
                              "false_alarms": {k: sum(f["band"] == b and f["kind"] == k for f in false) for k in FALSE_KINDS}}
    for lo, hi in SIZES:
        mine = [v for v in vehicles if v["long_side"] >= lo and (hi is None or v["long_side"] < hi)]
        out["sizes"].append({"from_px": lo, "to_px": hi, "vehicles": len(mine), "found": sum(v["kind"] == FOUND for v in mine)})
    return out


def sizes_of(frames: list[dict]) -> dict:
    """How large the vehicles are on the input of the network, and how many of them a box of at most BOX_LIMIT px can match at all."""
    out = {}
    for b, name in enumerate(BAND_NAMES):
        mine = [v for fr in frames for v in explain(fr, 1.0)[0] if v["band"] == b]
        if mine:
            long = np.array([v["long_side"] for v in mine])
            out[name] = {"vehicles": len(mine), "longer_than_limit": int((long > BOX_LIMIT).sum()),
                         "long_side_px": {"p10": float(np.percentile(long, 10)), "median": float(np.median(long)), "p90": float(np.percentile(long, 90))},
                         "reachable_at_iou_0.5": sum(best_possible_iou(v["width"], v["height"], BOX_LIMIT) >= 0.5 for v in mine)}
    return out


def joined(parts: list[Matched]) -> Matched:
    return Matched(*(np.concatenate([getattr(p, k) for p in parts]) for k in ("score", "hit", "band")), sum(p.n_gt for p in parts))


def ap_difference(a: dict, b: dict, rng) -> dict:
    """AP of model a minus AP of model b on the control clips, when blocks of consecutive frames are drawn again with replacement."""
    per = {m: {c: [matched([fr]) for fr in frames] for c, frames in by_clip.items()} for m, by_clip in (("a", a), ("b", b))}
    score = lambda parts, pick: ap_of(joined([parts[c][i] for c in pick for i in pick[c]]))
    diffs = []
    for _ in range(RESAMPLES):
        pick = {c: np.concatenate([np.arange(s, s + BLOCK) for s in rng.integers(0, len(f) - BLOCK + 1, -(-len(f) // BLOCK))])[:len(f)]
                for c, f in per["a"].items()}
        diffs.append(score(per["a"], pick) - score(per["b"], pick))
    everything = {c: range(len(f)) for c, f in per["a"].items()}
    whole = score(per["a"], everything) - score(per["b"], everything)
    return {"difference": whole, "low": float(np.percentile(diffs, 2.5)), "high": float(np.percentile(diffs, 97.5)),
            "a_better_share": float(np.mean(np.array(diffs) > 0))}


def held_out_difference(rng) -> dict:
    """Mean band F1 of the distilled variant minus the control on the held-out golden frames of A-D, frames drawn again within every clip."""
    selection = load_json(RESULTS / "kd" / "selection.json")
    conf = {v: selection["scores"][v]["conf"] for v in ("kd", "control")}
    counts = {}
    for variant in conf:
        for c in TRAIN_CLIPS:
            for i, fr in enumerate(frames_of(c, load_json(RUNS / f"{variant}_no{c}_s0" / "predictions.json")[c])):
                r = evaluate([fr], None, conf[variant])
                counts[variant, c, i] = np.array([[r[b][k] for k in ("tp", "fp", "fn")] for b in BAND_NAMES])
    frames = sorted({(c, i) for _, c, i in counts})
    score = lambda variant, pick: float(np.mean(f1_per_band(*sum(counts[variant, c, i] for c, i in pick).T)))
    diffs = []
    for _ in range(RESAMPLES):
        pick = [(c, i) for c in TRAIN_CLIPS for i in rng.choice([i for k, i in frames if k == c], sum(k == c for k, _ in frames))]
        diffs.append(score("kd", pick) - score("control", pick))
    return {"frames": len(frames), "kd": score("kd", frames), "control": score("control", frames), "difference": score("kd", frames) - score("control", frames),
            "low": float(np.percentile(diffs, 2.5)), "high": float(np.percentile(diffs, 97.5)), "kd_better_share": float(np.mean(np.array(diffs) > 0)),
            "per_clip": {c: {v: score(v, [f for f in frames if f[0] == c]) for v in conf} for c in TRAIN_CLIPS}}


def num(v, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}".replace(".", ",")


def signed(v: float) -> str:
    return f"{v:+.3f}".replace(".", ",").replace("-", "−")


def pct(part: int, whole: int) -> str:
    return "—" if not whole else f"{100 * part / whole:.0f} % з {whole}"


INTRO = """# Розбір фінального вимірювання

Цей файл пише [analyze_final.py](../../src/analyze_final.py) зі збережених рамок: детектор він не запускає. Розбір я зробив після
відкриття контрольних записів, тому він нічого не вибирає: модель, поріг і налаштування лишаються такими, як їх зафіксував
[decision.json](decision.json).

## Розмір машин на вході мережі

Кадр стиснуто до 1920 пікселів по довгій стороні. Голова `wide` не малює рамку зі стороною понад {limit} пікселів.
"""
FIRM = """
## Наскільки певні різниці

Кожну різницю я перерахував {n} разів на кадрах, витягнутих заново з поверненням. Це показує розкид між кадрами. Розкиду між
навчаннями воно не показує: кожен варіант я навчав один раз, з одним seed.
"""


def row(*cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def text(a: dict) -> str:
    head = ("Запис", "Смуга", "Машин", "Довга сторона, px: 10 % / медіана / 90 %", f"Довші за {BOX_LIMIT} px", "Рамка з IoU ≥ 0,5 можлива")
    s = [INTRO.format(limit=BOX_LIMIT), row(*head), row(*["---"] * len(head))]
    for c in EVAL_CLIPS:
        for band, r in a["sizes"][c].items():
            q = r["long_side_px"]
            s.append(row(f"`{c}`", BAND_UA[band], r["vehicles"], f"{q['p10']:.0f} / {q['median']:.0f} / {q['p90']:.0f}", r["longer_than_limit"],
                         pct(r["reachable_at_iou_0.5"], r["vehicles"])))
    s += ["", "## Частка знайдених машин за розміром", "",
          "Довга сторона рамки еталона на вході мережі, обидві смуги разом. У клітинці: частка знайдених і кількість машин такого розміру.", ""]
    for c in EVAL_CLIPS:
        s += [f"**`{c}`**", "", row("Модель", *(f"{lo}–{hi} px" if hi else f"від {lo} px" for lo, hi in SIZES)), row(*["---"] * (len(SIZES) + 1))]
        s += [row(NAMES[m], *(pct(x["found"], x["vehicles"]) for x in a["models"][m][c]["sizes"])) for m in NAMES] + [""]
    s += ["## Чому модель пропускає і що вона обводить хибно", "",
          "Кожна пропущена машина й кожна хибна рамка має один вид; суми збігаються з TP, FN і FP таблиці показників.", "",
          row("Модель", "Запис", "Смуга", "Знайдено", *(f"Пропуск: {KIND_UA[k]}" for k in MISS_KINDS), *(f"Хибна: {KIND_UA[k]}" for k in FALSE_KINDS)),
          row(*["---"] * (4 + len(MISS_KINDS) + len(FALSE_KINDS)))]
    for m in NAMES:
        for c in EVAL_CLIPS:
            for band, r in a["models"][m][c]["bands"].items():
                s.append(row(NAMES[m], f"`{c}`", BAND_UA[band], pct(r["found"], r["vehicles"]), *(r["misses"][k] for k in MISS_KINDS),
                             *(r["false_alarms"][k] for k in FALSE_KINDS)))
    h = a["held_out"]
    per_clip = ", ".join(f"{c} {num(v['kd'])} / {num(v['control'])}" for c, v in h["per_clip"].items())
    s += [FIRM.format(n=a["resamples"]),
          f"- **A–D, відкладені записи, {h['frames']} золоті кадри, середній F1 двох смуг.** З дистиляцією {num(h['kd'])}, без неї {num(h['control'])}, "
          f"різниця {signed(h['difference'])}. У 95 % повторних вибірок різниця лежить між {signed(h['low'])} і {signed(h['high'])}; варіант з дистиляцією "
          f"кращий у {100 * h['kd_better_share']:.0f} % вибірок. За записами, з дистиляцією / без неї: {per_clip}."]
    pairs = (("final-control", "з дистиляцією мінус без дистиляції"), ("m_then_x-control", "два вчителі мінус без дистиляції"), ("g1-final", "G1 мінус основна"))
    for key, label in pairs:
        x = a["ap_differences"][key]
        s.append(f"- **`eval` і `eval2`, 59 кадрів, AP@0,5, {label}.** Різниця {signed(x['difference'])}; у 95 % вибірок блоками по {a['block_frames']} секунд "
                 f"вона лежить між {signed(x['low'])} і {signed(x['high'])}.")
    return "\n".join(s) + "\n"


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    folders = {"final": FINAL, **{m: OTHERS / m for m in NAMES if m != "final"}}
    frames, conf = {}, {}
    for m, folder in folders.items():
        conf[m] = load_json(folder / "decision.json")["conf"]
        frames[m] = {c: frames_of(c, load_json(folder / "predictions" / f"{c}.json")["frames"]) for c in EVAL_CLIPS}
    rng = np.random.default_rng(0)
    a = {"note": "a reading of the finished measurement; not to be used for any choice", "box_limit_px": BOX_LIMIT, "resamples": RESAMPLES, "block_frames": BLOCK,
         "sizes": {c: sizes_of(frames["final"][c]) for c in EVAL_CLIPS},
         "models": {m: {"conf": conf[m], **{c: breakdown(frames[m][c], conf[m]) for c in EVAL_CLIPS}} for m in folders},
         "held_out": held_out_difference(rng),
         "ap_differences": {f"{x}-{y}": ap_difference(frames[x], frames[y], rng) for x, y in (("final", "control"), ("m_then_x", "control"), ("g1", "final"))}}
    save_json(a, FINAL / "analysis.json")
    (FINAL / "analysis.md").write_text(text(a))
    print(text(a))


if __name__ == "__main__":
    main()
