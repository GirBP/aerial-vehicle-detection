"""Put the second look at a control clip into the review editor. Nothing becomes confirmed: a person still goes through every frame.

  recheck.py --clip eval2

data/review/recheck/<clip>.json is the outcome of that look (docs/labels.md tells how it was made): the boxes of every frame, each one either an
accepted box of before (its number) or a new one, and the questions that only a person can answer, one per vehicle.
A later look may follow the answers of the person: a vehicle they have accepted stays, although its card may correct the outline; what they have
refused does not come back. Frames they have confirmed ("confirmed" in the look) are not touched, except those they have allowed to be checked once
more ("reopened"): such a frame leaves the reference until they confirm it again.

Writes  data/review/<clip>.json            the new boxes, reviewed = false; boxes added by a person stay, other work of a person is never overwritten
        data/review/decide_<clip>/         the questions with their pictures, page http://127.0.0.1:8890/decide/<clip>
        results/llm_<clip>_<frame>.json    what the editor offers: the accepted boxes and the questions, nothing else
        data/review/history/<clip>.jsonl   one line per frame, by "AI"
        data/labels, data/labels_obb       only when frames are reopened: the same files without those frames
The files of before go to data/review/backup.
"""
import argparse
import json
import shutil
import time

import numpy as np

from avd.archive import Refused
from avd.boxes import iou_matrix
from avd.common import EVAL_CLIPS, LABELS, RESULTS, REVIEW, load_json
from avd.control import save_atomic
from avd.review_boxes import give_ids, source

HISTORY = REVIEW / "history"


def answered(clip: str) -> tuple[list[dict], dict]:
    """The questions of the look before and what the person has answered to them."""
    d = REVIEW / f"decide_{clip}"
    return (load_json(d / "items.json")["items"] if (d / "items.json").exists() else [],
            load_json(d / "decisions.json") if (d / "decisions.json").exists() else {})


def withdraw(clip: str, frames: set, stamp: str):
    """An open frame is not a reference, just as when a person takes the mark off in the editor. The editor writes it back when they confirm it."""
    for p in (LABELS / f"{clip}.json", LABELS.with_name(f"{LABELS.name}_obb") / f"{clip}.json"):
        if p.exists():
            shutil.copy2(p, REVIEW / "backup" / f"{clip}.{stamp}.before_recheck.{p.parent.name}.json")
            save_atomic({n: b for n, b in load_json(p).items() if n not in frames}, p)


def apply(clip: str) -> dict:
    look, path = load_json(REVIEW / "recheck" / f"{clip}.json"), REVIEW / f"{clip}.json"
    state, frames, asked = load_json(path), look["frames"], look["questions"]
    cards, answers = answered(clip)
    on_cards = {(f, tuple(b)) for q in cards for f, b in q["boxes"]}
    accepted = [(f, b) for q in asked if answers.get(str(q["n"])) == "yes" for f, b in q["boxes"]]
    explained, own = set(), {}  # frames changed by the AI or by an answer on a card; what else a person has done to a frame
    if (HISTORY / f"{clip}.jsonl").exists():
        for e in map(json.loads, (HISTORY / f"{clip}.jsonl").read_text().splitlines()):
            if e.get("by") == "AI" or (e["frame"], tuple(e.get("b", ()))) in on_cards:
                explained.add(e["frame"])
            else:
                own.setdefault(e["frame"], set()).add(e["ev"])
    done, again = set(look.get("confirmed", [])), set(look.get("reopened", []))
    if wrong := sorted(n for n in done if not state.get(n, {}).get("reviewed")):
        raise Refused(f"the look says that a person has confirmed {', '.join(wrong)}, and they have not")
    # boxes that a person has only added are kept beside the new ones; anything else would be overwritten
    if touched := [n for n, f in state.items() if n not in done and ((f.get("reviewed") and n not in again)
                   or own.get(n, set()) - {"add"} - ({"reviewed", "unreviewed"} if n in again else set())
                   or (f.get("rev", 0) > 0 and n not in explained and n not in own))]:
        raise Refused(f"a person has worked on {', '.join(touched)}: the second look would overwrite it")
    same = {(q["n"], q["note"], tuple(f for f, _ in q["boxes"])) for q in asked}  # the question and its frames; only an outline may differ
    if lost := [str(q["n"]) for q in cards if answers.get(str(q["n"])) and (q["n"], q["note"], tuple(f for f, _ in q["boxes"])) not in same]:
        raise Refused(f"the answer to card {', '.join(lost)} would lose its question")
    if set(frames) != set(state):
        raise Refused(f"the second look covers other frames than {path.name}")
    open_frames = {n: b for n, b in frames.items() if n not in done}
    for n, boxes in open_frames.items():
        if any(b["acc"] is not None and (b["acc"] >= len(state[n]["boxes"]) or state[n]["boxes"][b["acc"]]["b"] != b["b"]) for b in boxes):
            raise Refused(f"{n}: the second look was made for other boxes than those in {path.name}")
        if boxes and state[n].get("no") and iou_matrix(np.array([b["b"] for b in boxes]), np.array(state[n]["no"])).max() >= 0.5:
            raise Refused(f"{n}: the second look brings back a box refused by the person")

    stamp, proposals = time.strftime("%Y%m%d-%H%M%S"), {n: RESULTS / f"llm_{clip}_{n[:5]}.json" for n in open_frames}
    backup = REVIEW / "backup"
    while (backup / f"{clip}.{stamp}.before_recheck_proposals").exists():  # an older copy is never written over
        stamp += "+"
    (backup / f"{clip}.{stamp}.before_recheck_proposals").mkdir(parents=True)
    shutil.copy2(path, backup / f"{clip}.{stamp}.before_recheck.json")
    for p in proposals.values():
        if p.exists():
            shutil.copy2(p, backup / f"{clip}.{stamp}.before_recheck_proposals" / p.name)

    new, log, total = {n: state[n] for n in done}, [], {"frames": len(open_frames), "kept": 0, "added": 0, "taken out": 0, "questions": len(asked)}
    for n, boxes in sorted(open_frames.items()):
        old = state[n]["boxes"]
        mine = [old[b["acc"]] if b["acc"] is not None else {"b": b["b"], "o": None, "a": 0.0, "s": "llm", "r": b["b"]} for b in boxes]
        mine += [b for b in old if source(b) == "human" and b not in mine]
        for b in [b for f, b in accepted if f == n and b not in [m["b"] for m in mine]]:
            mine.append(next((o for o in old if o["b"] == b), {"b": b, "o": None, "a": 0.0, "s": "llm", "r": b}))
        kept = sum(b in old for b in mine)
        count = {"kept": kept, "added": len(mine) - kept, "taken out": len(old) - kept}
        give_ids(mine)
        total = {k: v + count.get(k, 0) for k, v in total.items()}
        log.append({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "frame": n, "ev": "recheck", "by": "AI", **count, **({"reopened": True} if n in again else {})})
        new[n] = {"boxes": mine, "reviewed": False, "rev": state[n].get("rev", 0) + 1, **({"no": state[n]["no"]} if state[n].get("no") else {})}
        offered = [b["b"] for b in boxes] + [b for q in asked for f, b in q["boxes"] if f == n]
        save_atomic({"verify": {"boxes": offered}, "source": "second look, src/recheck.py"}, proposals[n])
    if again:
        withdraw(clip, again, stamp)
    save_atomic({"items": asked}, REVIEW / f"decide_{clip}" / "items.json")
    save_atomic(dict(sorted(new.items())), path)
    HISTORY.mkdir(parents=True, exist_ok=True)
    with open(HISTORY / f"{clip}.jsonl", "a") as f:
        f.writelines(json.dumps(e) + "\n" for e in log)
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", choices=EVAL_CLIPS, required=True)
    print(apply(ap.parse_args().clip))


if __name__ == "__main__":
    try:
        main()
    except Refused as e:
        raise SystemExit(f"REFUSED: {e}") from None
