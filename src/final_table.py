"""The table of the task from the files of the final measurement; no number is typed by hand.

  final_table.py --results results/final            -> results/final/table.md
  final_table.py --results results/final --readme   puts the table between the markers of README.md as well

An undefined value is N/A with its reason below the table: a rate without vehicles or without boxes is not zero.
"""
import argparse
from pathlib import Path

from avd.common import BAND_NAMES, EVAL_CLIPS, RESULTS, ROOT, load_json

START, END = "<!-- final table: start -->", "<!-- final table: end -->"
TITLES = {"all": "Разом"}
SHORT = {"0-200m": "0–200 м", "200-400m": "200–400 м"}


def num(v, digits: int = 2) -> str:
    return f"{v:.{digits}f}".replace(".", ",")


def column(metrics: dict, times: dict | None, band: str, where: str, reasons: dict[str, list[str]]) -> dict[str, str]:
    """One clip in one band. A reason is added for every N/A."""
    m, out = metrics[band], {}

    def na(name: str, why: str) -> str:
        reasons.setdefault(f"{name}: {why}", []).append(f"{where} {SHORT[band]}")
        return "N/A"
    out["Машин в еталоні (GT)"] = str(m["n_gt"])
    out["TP / FP / FN"] = f"{m['tp']} / {m['fp']} / {m['fn']}"
    out["**Detection rate**, TP / (TP + FN)"] = num(m["detection_rate"]) if m["detection_rate"] is not None else na("detection rate", "у смузі немає машин")
    out["**Precision**, TP / (TP + FP)"] = num(m["precision"]) if m["precision"] is not None else na("precision", "модель не дала в смузі жодної рамки")
    out["**False alarms / min**, FP × 60 / N_frames"] = num(m["false_alarms_task_formula"], 1)
    t, name = times["bands"][band] if times else None, "**Time to first detection**, середній, с"
    if t is None:
        out[name] = na("time to first detection", "час ще не виміряно")
    elif t["ttfd_mean_s"] is None:
        out[name] = na("time to first detection", "жодного треку не виявлено" if t["tracks"] else "немає треків на рамках еталона")
    else:
        out[name] = num(t["ttfd_mean_s"])
    if t is not None:
        out["Треків виявлено з усіх"] = f"{t['tracks'] - t['tracks_never_detected']} з {t['tracks']}"
        out["Рамок еталона з треком"] = f"{t['with_track']} з {t['reviewed_boxes']}"
    return out


def table(metrics: dict, ttfd: dict | None) -> str:
    """One table: both clips together, then each of them, two bands per clip; below it mAP and the reasons for N/A."""
    if ttfd and ttfd["decision_sha256"] != metrics["decision_sha256"]:
        raise ValueError("the counts and the times were measured with different decisions")
    clips, reasons = ["all", *(c for c in metrics["clips"] if c != "all")], {}
    title = {c: TITLES.get(c, f"`{c}`") for c in clips}
    columns = [(f"{title[c]}, {SHORT[b]}", column(metrics["clips"][c], ttfd["clips"][c] if ttfd else None, b, title[c], reasons)) for c in clips for b in BAND_NAMES]
    lines = ["| Показник | " + " | ".join(h for h, _ in columns) + " |", "|---|" + "---|" * len(columns)]
    lines += [f"| {k} | " + " | ".join(c[k] for _, c in columns) + " |" for k in columns[0][1]]
    ap = {c: metrics["clips"][c]["ap50_both_bands"] for c in clips}
    frames = {c: metrics["clips"][c]["_meta"]["n_frames"] for c in clips}
    lines += ["", f"Поріг {num(metrics['clips']['all']['_meta']['conf_thr'])}. Кадрів: " + ", ".join(f"{title[c]} {n}" for c, n in frames.items()) + ". "
              "mAP@0.5 за обома смугами: " + ", ".join(f"{title[c]} {num(v, 3) if v is not None else 'N/A'}" for c, v in ap.items()) + "."]
    if reasons:
        lines += ["", "N/A — " + "; ".join(f"{why} ({', '.join(where)})" for why, where in reasons.items()) + "."]
    return "\n".join(lines) + "\n"


def into_readme(text: str, readme: Path):
    s = readme.read_text()
    if s.count(START) != 1 or s.count(END) != 1:
        raise ValueError(f"{readme} needs the markers {START} and {END} once each")
    readme.write_text(s[:s.index(START) + len(START)] + "\n" + text + s[s.index(END):])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS / "final")
    ap.add_argument("--readme", action="store_true")
    a = ap.parse_args(argv)
    metrics, f = load_json(a.results / "metrics.json"), a.results / "ttfd.json"
    text = table(metrics, load_json(f) if f.exists() else None)
    (a.results / "table.md").write_text(text)
    print(text)
    if a.readme:
        if set(metrics["clips"]) != {*EVAL_CLIPS, "all"}:
            raise SystemExit("README takes only the measurement of the control clips")
        into_readme(text, ROOT / "README.md")


if __name__ == "__main__":
    main()
