"""Join the runs of the paired series, refuse anything incomplete or unequal, and choose the detector by the rule of avd/selection.py.

This happens twice with the same runs: in Colab, so that the final training knows its variant, and at home, where merge_kd.py must come to the
same choice.

Refused: damaged archives and files, missing and repeated runs, runs of another protocol (settings, code, tiles, labels), pairs that did not
start from the same weights or did not see the same batches, predictions of any clip but the held-out one, trials made with --smoke.
"""
from __future__ import annotations

import json
import math
import shutil
import statistics as st
import tempfile
from pathlib import Path

from avd.archive import Refused, inner, unpack
from avd.common import BAND_NAMES, GOLDEN, LABELS, TRAIN_CLIPS, digest, load_json, save_json, sha256
from avd.distance import view_of
from avd.kdrun import SMOKE, VARIANTS, Plan, problems_of, protocol, rule_code, run_id
from avd.selection import choose

PARAMETERS = 474_131


def collect(archives: list[Path], work: Path) -> dict[str, Path]:
    """{run id: folder} over all archives; a run may come only once."""
    out: dict[str, Path] = {}
    for i, a in enumerate(archives):
        unpack(a, work / str(i))
        for folder in sorted((work / str(i) / "runs").glob("*")):
            if folder.name in out:
                raise Refused(f"{folder.name} is in more than one archive")
            out[folder.name] = folder
    return out


def check_runs(runs: dict[str, Path], variants: list[str], different_gpu: bool = False, trial: bool = False) -> dict[str, dict]:
    """Records of the runs, after all comparisons."""
    wrong = [p for f in runs.values() for p in problems_of(f)]
    if wrong:
        raise Refused("; ".join(wrong))
    rec = {n: load_json(f / "record.json") for n, f in runs.items()}
    if any(r["protocol"]["smoke"] != trial for r in rec.values()):
        raise Refused("--trial joins only trials" if trial else "a trial made with --smoke cannot be used")
    seeds = sorted({r["seed"] for r in rec.values()})
    wanted = {run_id(v, c, s) for v in variants for c in TRAIN_CLIPS for s in seeds}
    if set(rec) != wanted:
        raise Refused(f"missing runs: {sorted(wanted - set(rec))}; unexpected runs: {sorted(set(rec) - wanted)}")
    ids = {r["protocol_id"] for r in rec.values()}
    if len(ids) != 1:
        raise Refused(f"the runs follow {len(ids)} different protocols")
    here = protocol(SMOKE if trial else Plan())
    there = next(iter(rec.values()))["protocol"]
    if digest(here) not in ids:
        differ = [k for k in here if here[k] != there.get(k)]
        inner = [f for f in here["code"] if here["code"][f] != there.get("code", {}).get(f)] if "code" in differ else []
        raise Refused(f"the archives were made under another protocol than this project has now: {differ} {inner}".strip())
    for n, r in rec.items():
        if r["parameters"] != PARAMETERS or len(r["batch_fingerprints"]) != there["settings"]["epochs"] or r["seen_in_training"]:
            raise Refused(f"{n}: unexpected size, number of epochs or training clips")
        if r["held_out"] in r["fold"]["clips"] or r["predicted_clips"] != [r["held_out"]]:
            raise Refused(f"{n}: the held-out clip was trained on, or another clip was predicted")
        check_predictions(n, r["held_out"], load_json(runs[n] / "predictions.json"), there["inference"]["min_score"])
    for c in TRAIN_CLIPS:
        for s in seeds:
            pair = [rec[run_id(v, c, s)] for v in variants]
            for key, what in (("initial_weights", "started from other weights"), ("batch_fingerprints", "saw other batches"), ("fold", "read other tiles"),
                              ("environment", "ran on other hardware or versions")):
                if any(r[key] != pair[0][key] for r in pair):
                    raise Refused(f"the pair without {c}, seed {s}: the variants {what}")
    machines = {json.dumps(r["environment"], sort_keys=True) for r in rec.values()}
    if len(machines) > 1 and not different_gpu:
        raise Refused("the notebooks had different GPUs or versions: " + " | ".join(sorted(machines)) + ". --allow-different-gpu accepts this and writes it down")
    return rec


def check_predictions(name: str, clip: str, predictions: dict, min_score: float):
    if set(predictions) != {clip} or sorted(predictions[clip]) != sorted(load_json(GOLDEN)[clip]):
        raise Refused(f"{name}: predictions of other frames than the golden ones of {clip}")
    for f in predictions[clip].values():
        for b in f["pred"]:
            if len(b) != 5 or not all(map(math.isfinite, b)) or b[2] <= b[0] or b[3] <= b[1] or not min_score <= b[4] <= 1:
                raise Refused(f"{name}: a broken box {b}")


def with_reference(clip: str, predicted: dict) -> list[dict]:
    labels = load_json(LABELS / f"{clip}.json")
    return [{"gt": [[v * p["scale"] for v in b[:4]] for b in labels[n]], "pred": p["pred"], "view": view_of(clip, n, p["scale"])} for n, p in sorted(predicted.items())]


def summary(s: dict, rec: dict) -> str:
    """Markdown for the README and the journal."""
    names = {"control": "без KD", "kd": "з KD"}
    num = lambda v: "N/A" if v is None else f"{v:.2f}"
    row = lambda r: " | ".join(f"{num(b['detection_rate'])} / {num(b['precision'])} / {b['f1']:.3f}" for b in r["bands"].values())
    lines = ["Перевірка на відкладених записах A–D, 24 золоті кадри. У клітинках смуг: знайдено / точність / F1.", "",
             f"| Варіант | Поріг | {' | '.join(BAND_NAMES)} | Середній F1 смуг | AP@0.5 | AP@0.5 на A / B / C / D |", "|---|---|" + "---|" * (len(BAND_NAMES) + 3)]
    for title, table in (("", s["at_own_threshold"]), (", поріг контролю", s["at_common_threshold"])):
        for v, r in table.items():
            if title and v == "control":
                continue
            clips = " / ".join(f"{st.mean(c['ap'].values()):.3f}" for c in r["clips"].values())
            lines.append(f"| {names[v]}{title} | {r['conf']:.2f} | {row(r)} | {r['mean_band_f1']:.3f} | {st.mean(r['ap'].values()):.3f} | {clips} |")
    if "kd" in s["scores"]:
        d = s["scores"]["kd"]["mean_band_f1"] - s["scores"]["control"]["mean_band_f1"]
        ap = st.mean(s["at_own_threshold"]["kd"]["ap"].values()) - st.mean(s["at_own_threshold"]["control"]["ap"].values())
        lines += ["", f"Різниця KD − контроль: середній F1 смуг {d:+.3f}, AP@0.5 {ap:+.3f}. Seed: {s['scores']['kd']['seeds']}."]
        if len(s["scores"]["kd"]["seeds"]) == 1:
            lines.append("Це один seed: розкиду між запусками я не міряв, тому різницю не називаю доведеною.")
    if s["scores"][s["winner"]]["mean_band_f1"] == 0:
        lines += ["", "**Жоден варіант не знайшов жодної машини за жодного порога: вибір нічого не означає.**"]
    if s["rule_changed_since_packing"]:
        lines += ["", f"Код показників змінився після збирання пакета: {', '.join(s['rule_changed_since_packing'])}. Обидва варіанти пораховано новим кодом."]
    minutes = sum(r["total_seconds"] for r in rec.values()) / 60
    gpus = sorted({r["environment"]["gpu"] for r in rec.values()})
    lines += ["", f"Обрано: **{names[s['winner']]}**, поріг {s['conf']:.2f}. {len(rec)} навчань, {minutes:.0f} хв на {', '.join(gpus)}."]
    return "\n".join(lines) + "\n"


def tidy(x):
    """Nine digits are enough for every number here. The last digits of a float depend on the processor, and the choice made in Colab must be
    equal to the one made at home."""
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tidy(v) for v in x]
    return round(x, 9) if isinstance(x, float) else x


def join(archives: list[Path], out: Path, with_kd: bool = True, different_gpu: bool = False, trial: bool = False) -> str:
    """Write the choice, its summary and the runs into `out`; returns the summary. `archives` may be the one file that the notebook gives back."""
    if (out / "selection.json").exists():
        raise Refused(f"{out / 'selection.json'} exists: the choice is made once. Move the folder away to repeat it")
    variants = VARIANTS if with_kd else VARIANTS[:1]
    with tempfile.TemporaryDirectory() as tmp:
        archives = [x for i, z in enumerate(archives) for x in inner(z, "kd_part", Path(tmp) / f"results{i}")]
        runs = collect(archives, Path(tmp))
        rec = check_runs(runs, variants, different_gpu, trial)
        candidates = {v: {} for v in variants}
        for n, r in rec.items():
            c = r["held_out"]
            candidates[r["variant"]].setdefault(r["seed"], {})[c] = with_reference(c, load_json(runs[n] / "predictions.json")[c])
        s = choose(candidates)
        any_ = next(iter(rec.values()))
        now = rule_code()
        changed = sorted({f for r in rec.values() for f in now if r["rule_code"].get(f) != now[f]})
        s |= {"trial": trial, "rule_changed_since_packing": changed, "protocol_id": any_["protocol_id"], "inference": any_["protocol"]["inference"],
              "archives": {p.name: sha256(p) for p in archives},
              "environments": sorted({json.dumps(r["environment"], sort_keys=True) for r in rec.values()})}
        shutil.rmtree(out / "runs", ignore_errors=True)
        for n, f in runs.items():
            shutil.copytree(f, out / "runs" / n)
    text = summary(s, rec)
    (out / "summary.md").write_text(text)
    save_json(tidy(s), out / "selection.json")
    return text
