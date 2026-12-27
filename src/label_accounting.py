"""From the output of the models to the reference: how many boxes the human kept, corrected, removed and added. Every box is counted once.

The editor's own counter works by box id, so a box that was deleted and drawn again on the same vehicle gave "1 removed" and "1 added".
Here the boxes the reviewer started from and the final ones are paired one to one:

  kept      the same box, moved by at most 1 px
  corrected the same vehicle, another outline: the box was moved, or replaced by one with IoU >= 0.3 or with its centre inside the old one
  removed   a starting box without a partner
  added     a final box without a partner; split by where it came from: a weak box of the teacher, a proposal of the ensemble, drawn by hand

Hence kept + corrected + removed = starting boxes, and kept + corrected + added = final boxes.

The start: YOLO-World boxes with confidence >= 0.3 on the golden frames of A-D; the boxes of the frozen labelling rule on eval; on eval2 the boxes
after the second look of the models and of the AI (src/recheck.py). What that look changed is a row of its own: it is not the work of a person.

  -> results/label_accounting.json, results/label_accounting.md
  --pictures: before and after for the golden frame of every clip with the most changes -> docs/img/labels_<clip>.jpg
"""
import argparse
from collections import Counter

import cv2
import numpy as np

from avd.boxes import iou_matrix
from avd.common import EVAL_CLIPS, FRAMES, GOLDEN, LABELS_AUTO, LABELS_RAW, RESULTS, REVIEW, ROOT, TRAIN_CLIPS, load_json, save_json
from avd.draw import add_legend, draw_boxes
from avd.images import read_image
from avd.review_boxes import upright

BASE_CONF, SAME_PX, SAME_VEHICLE = 0.3, 1.0, 0.3
KEYS = ["start", "kept", "corrected", "removed", "added", "final"]
ORIGINS = ["weak teacher box", "ensemble proposal", "drawn by hand"]
COLOURS = {"kept": (200, 200, 200), "corrected": (233, 180, 86), "removed": (0, 94, 213), "added": (115, 158, 0)}


def origin(box: dict) -> str:
    return ORIGINS[0] if box.get("o") is not None else ORIGINS[1] if box.get("s") == "llm" else ORIGINS[2]


def pair_up(start: list, final: list) -> list[tuple[int, int]]:
    """One-to-one pairs of the same vehicle, the best overlap first."""
    if not start or not final:
        return []
    a, b = np.array(start, float), np.array(final, float)
    score = iou_matrix(a, b)
    centre = lambda x: ((x[:, 0] + x[:, 2]) / 2, (x[:, 1] + x[:, 3]) / 2)
    (ax, ay), (bx, by) = centre(a), centre(b)
    inside = lambda x, y, box: (x >= box[:, 0]) & (x <= box[:, 2]) & (y >= box[:, 1]) & (y <= box[:, 3])
    same = (score >= SAME_VEHICLE) | (np.array([inside(bx[j], by[j], a) for j in range(len(b))]).T & (score > 0)) | \
           (np.array([inside(ax[i], ay[i], b) for i in range(len(a))]) & (score > 0))
    pairs, used_a, used_b = [], set(), set()
    for i, j in sorted(zip(*np.nonzero(same)), key=lambda ij: -score[ij]):
        if i not in used_a and j not in used_b:
            pairs.append((int(i), int(j)))
            used_a.add(i)
            used_b.add(j)
    return pairs


def account(start: list, boxes: list[dict], size: tuple[int, int]) -> dict:
    """start: [x1, y1, x2, y2]; boxes: the reviewed boxes of the editor. Lists of boxes per fate, and the origins of the added ones."""
    final = [upright(b, *size) for b in boxes]
    pairs = pair_up(start, final)
    out = {"kept": [], "corrected": [], "removed": [], "added": [], "origins": []}
    for i, j in pairs:
        same = not boxes[j].get("a") and max(abs(p - q) for p, q in zip(start[i], final[j])) <= SAME_PX
        out["kept" if same else "corrected"].append(final[j])
    left, right = {i for i, _ in pairs}, {j for _, j in pairs}
    out["removed"] = [b for i, b in enumerate(start) if i not in left]
    for j, b in enumerate(final):
        if j not in right:
            out["added"].append(b)
            out["origins"].append(origin(boxes[j]))
    return out


def second_look(clip: str) -> dict[str, list] | None:
    p = REVIEW / "recheck" / f"{clip}.json"
    return {n: [b["b"] for b in boxes] for n, boxes in load_json(p)["frames"].items()} if p.exists() else None


def account_ai(clip: str) -> dict | None:
    """What the second look made of the boxes of the labelling rule; None if there was none."""
    if (after := second_look(clip)) is None:
        return None
    start, meta = {n: f["labels"] for n, f in load_json(LABELS_AUTO / f"{clip}.json").items()}, load_json(FRAMES / clip / "meta.json")
    fates = [account(start[n], [{"b": b} for b in boxes], (meta["width"], meta["height"])) for n, boxes in after.items()]
    return {"frames": len(after), **{k: sum(len(f[k]) for f in fates) for k in KEYS[1:-1]}, "start": sum(len(start[n]) for n in after),
            "final": sum(map(len, after.values()))}


def starting_boxes(clip: str) -> dict[str, list]:
    if after := second_look(clip):
        return after
    if clip in EVAL_CLIPS:
        return {n: f["labels"] for n, f in load_json(LABELS_AUTO / f"{clip}.json").items()}
    return {n: [b[:4] for b in boxes if b[4] >= BASE_CONF] for n, boxes in load_json(LABELS_RAW / f"{clip}.json").items()}


def account_clip(clip: str) -> tuple[dict, dict]:
    state, start, meta = load_json(REVIEW / f"{clip}.json"), starting_boxes(clip), load_json(FRAMES / clip / "meta.json")
    names = load_json(GOLDEN)[clip] if clip in TRAIN_CLIPS else sorted(start)
    done = [n for n in names if state.get(n, {}).get("reviewed")]
    frames = {n: account(start[n], state[n]["boxes"], (meta["width"], meta["height"])) for n in done}
    row = {k: sum(len(f[k]) for f in frames.values()) for k in KEYS[1:-1]}
    row["start"], row["final"] = sum(len(start[n]) for n in done), sum(len(state[n]["boxes"]) for n in done)
    if row["kept"] + row["corrected"] + row["removed"] != row["start"] or row["kept"] + row["corrected"] + row["added"] != row["final"]:
        raise AssertionError(f"{clip}: a box was counted twice or not at all: {row}")
    origins = Counter(o for f in frames.values() for o in f["origins"])
    return {"frames": len(names), "reviewed": len(done), **row, "added_from": {o: origins[o] for o in ORIGINS}}, frames


def picture(clip: str, frames: dict, width: int = 900):
    """The golden frame with the most changes, cut to the densest window: on the left the start, on the right the reference."""
    name = max(sorted(frames), key=lambda n: sum(len(frames[n][k]) for k in ("corrected", "removed", "added")))
    f, img, start = frames[name], read_image(FRAMES / clip / name), starting_boxes(clip)[name]
    changed = np.array(f["corrected"] + f["removed"] + f["added"], float)
    w, h = min(img.shape[1], img.shape[1] * 2 // 5), min(img.shape[0], img.shape[0] * 2 // 5)
    cx, cy = (changed[:, 0] + changed[:, 2]) / 2, (changed[:, 1] + changed[:, 3]) / 2
    best = max(((int(np.clip(x - w / 2, 0, img.shape[1] - w)), int(np.clip(y - h / 2, 0, img.shape[0] - h))) for x, y in zip(cx, cy)),
               key=lambda o: int(((cx >= o[0]) & (cx < o[0] + w) & (cy >= o[1]) & (cy < o[1] + h)).sum()))
    s = width / w
    cut = cv2.resize(img[best[1]:best[1] + h, best[0]:best[0] + w], None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)

    def draw(groups):
        rows = [([(v - best[k % 2]) * s for k, v in enumerate(b)], c) for boxes, c in groups for b in boxes]
        rows = [(b, c) for b, c in rows if b[2] > 0 and b[3] > 0 and b[0] < cut.shape[1] and b[1] < cut.shape[0]]
        return draw_boxes(cut, [b for b, _ in rows], [c for _, c in rows], 2)
    title = f"{clip}/{name[:5]} model output: {len(start)} boxes in the frame"
    before = add_legend(draw([(start, COLOURS["kept"])]), [(title, COLOURS["kept"])])
    after = add_legend(draw([(f[k], COLOURS[k]) for k in COLOURS]), [(f"{k} {len(f[k])}", COLOURS[k]) for k in COLOURS])
    out = ROOT / "docs" / "img" / f"labels_{clip}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack([before, np.full((before.shape[0], 8, 3), 255, np.uint8), after]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pictures", action="store_true")
    a = ap.parse_args()
    rows, details = {}, {}
    for c in TRAIN_CLIPS + EVAL_CLIPS:
        rows[c], details[c] = account_clip(c)
    auto = load_json(RESULTS / "labels_auto.json")["counts"]
    rule = {"frames": auto["frames"], "candidates": auto["label"] + auto["ignore"] + auto["drop"], "accepted": auto["label"], "doubtful": auto["ignore"],
            "dropped": auto["drop"]}
    ai = {c: r for c in EVAL_CLIPS if (r := account_ai(c))}
    save_json({"clips": rows, "second_look_of_the_ai": ai, "rule_on_the_other_training_frames": rule}, RESULTS / "label_accounting.json")
    lines = ["| Запис | Кадрів перевірено | Рамок моделі | Залишено | Виправлено | Вилучено | Додано | Разом в еталоні |", "|" + "---|" * 8]
    for title, clips in (*((c, [c]) for c in rows), ("A–D", TRAIN_CLIPS), ("eval + eval2", EVAL_CLIPS)):
        t = Counter()
        for c in clips:
            t.update({k: v for k, v in rows[c].items() if isinstance(v, int)})
        lines.append(f"| {title} | {t['reviewed']} з {t['frames']} | " + " | ".join(str(t[k]) for k in KEYS) + " |")
    lines += [f"| {c}, повторна перевірка ШІ | {r['frames']} з {r['frames']} | " + " | ".join(str(r[k]) for k in KEYS) + " |" for c, r in ai.items()]
    sources = {c: ", ".join(f"{k} {v}" for k, v in r["added_from"].items()) for c, r in rows.items() if r["reviewed"]}
    lines += ["", "Звідки додані рамки: " + "; ".join(f"{c}: {v}" for c, v in sources.items()) + ".",
              "", f"Решту навчальних кадрів ({rule['frames']}) людина не перевіряла. Правило з {rule['candidates']} кандидатів прийняло {rule['accepted']}, "
              f"назвало сумнівними {rule['doubtful']} і відкинуло {rule['dropped']}."]
    (RESULTS / "label_accounting.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if a.pictures:
        for c in TRAIN_CLIPS:
            print(picture(c, details[c]))


if __name__ == "__main__":
    main()
