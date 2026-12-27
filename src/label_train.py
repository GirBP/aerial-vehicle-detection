"""Label every training frame with the workflow measured in workflow.py.

  teachers  YOLO26x and OWLv2 on the frames that are not in the golden set   -> results/workflow/train_<teacher>.json
  haiku     Haiku search and check on the same frames                        -> results/llm_train/<clip>_<frame>.json
  merge     clusters, Haiku check of teacher-only candidates, decision       -> data/labels_auto/<clip>.json

Golden frames keep their hand-checked labels and get no ignore zones. Every stage resumes from what is on disk.
Rule (picked on the tuning half of the golden set): a label needs 3 of 3 Haiku votes, all three sources or teacher
confidence >= 0.4, and a box not much smaller than the vehicles around it; a split vote becomes an ignore zone.
"""
import os
import sys
from collections import Counter

from avd.common import EVAL_CLIPS, FRAMES, LABELS, LABELS_AUTO, LABELS_RAW, ROOT, TRAIN_CLIPS, load_json, save_json
from avd.ensemble import TEACHERS, W, clusters_of, decide, key_file, relative_size
from avd.images import read_image

RULE = dict(yes=3, src=3, conf=0.4, temp=0, need_temp=False, rel=0.35)
# LABEL_SET=eval labels the clip kept for the final measurement with the same frozen rule: nothing is tuned on it,
# the boxes only save the reviewer's time and every one of them is checked by hand afterwards.
SET = os.environ.get("LABEL_SET", "train")
CLIPS = EVAL_CLIPS if SET == "eval" else TRAIN_CLIPS
LLM = ROOT / "results" / f"llm_{SET}"


def frames(shard: int = 0, of: int = 1):
    """Frames outside the golden set; with shards, every `of`-th one, so that several processes can share the work."""
    g = load_json(ROOT / "data" / "golden.json")
    return [f"{c}/{n}" for c in CLIPS for n in sorted(load_json(LABELS_RAW / f"{c}.json")) if n not in g.get(c, [])][shard::of]


def teacher_pred(t: str) -> dict:
    """All parts written by the teacher processes, merged."""
    pred = {}
    for f in sorted(W.glob(f"{SET}_{t}*.json")):
        pred.update(load_json(f))
    return pred


def teachers(only: str = "", shard: int = 0, of: int = 1):
    from avd.teachers import build, label_frame
    for t in [x for x in TEACHERS if not only or x == only]:
        f = W / f"{SET}_{t}.{shard}of{of}.json"
        pred = load_json(f) if f.exists() else {}
        done = teacher_pred(t)
        todo = [k for k in frames(shard, of) if k not in done]
        if not todo:
            continue
        model = build(t if "owl" in t else t + ".pt")
        for i, key in enumerate(todo):
            pred[key] = label_frame(model, read_image(FRAMES / key), 0.05, "mps")
            save_json(pred, f)
            print(t, key, len(pred[key]), f"{i + 1}/{len(todo)}", flush=True)


def haiku(shard: int = 0, of: int = 1):
    from avd.llm import MODEL, VOTES, Caller, check, decide_votes, load_env, search
    load_env()
    for key in frames(shard, of):
        f = LLM / key_file(key)
        if f.exists():
            continue
        img = read_image(FRAMES / key)
        s_call, c_call = Caller("medium"), Caller("medium")
        boxes = search(s_call, img)
        votes = check(c_call, img, boxes)
        save_json({"model": MODEL, "votes_per_box": VOTES, "long_side": max(img.shape[:2]),
                   "candidates": [{"b": [round(v, 1) for v in b], "votes": v, "decision": decide_votes(v)} for b, v in zip(boxes, votes)],
                   "search": {"usage": s_call.usage, "cost_usd": round(s_call.cost(), 5)},
                   "check": {"usage": c_call.usage, "cost_usd": round(c_call.cost(), 5)}}, f)
        print(key, len(boxes), f"${s_call.cost() + c_call.cost():.4f}", flush=True)


def clusters(shard: int = 0, of: int = 1):
    """Merge the three sources of a frame and let Haiku vote on the candidates only the teachers found."""
    from avd.llm import Caller, check, load_env
    load_env()
    teacher = {t: teacher_pred(t) for t in TEACHERS}
    for key in frames(shard, of):
        f = W / f"{SET}_clusters" / key_file(key)
        if f.exists():
            continue
        cl = clusters_of(key, teacher, load_json(LLM / key_file(key)))
        todo = [c for c in cl if c["votes"] is None]
        call = Caller("medium")
        for c, votes in zip(todo, check(call, read_image(FRAMES / key), [c["b"] for c in todo])):
            c["votes"] = votes
        save_json({"clusters": cl, "check_cost_usd": round(call.cost(), 5), "check_calls": call.usage["calls"]}, f)
        print(key, len(cl), len(todo), flush=True)


def merge():
    clusters()
    out, stats, cost = {c: {} for c in CLIPS}, Counter(), Counter()
    for key in frames():
        h = load_json(LLM / key_file(key))
        v = load_json(W / f"{SET}_clusters" / key_file(key))
        for c in v["clusters"]:
            c.update(temp=0, motion=0.0, moto=0.0)
        relative_size({key: v})
        dec = [decide(c, RULE) for c in v["clusters"]]
        clip, name = key.split("/")
        out[clip][name] = {"source": "workflow", "labels": [c["b"] for c, d in zip(v["clusters"], dec) if d == "label"],
                           "ignore": [c["b"] for c, d in zip(v["clusters"], dec) if d == "ignore"]}
        stats.update(dec)
        stats["frames"] += 1
        cost.update(search=h["search"]["cost_usd"], check=h["check"]["cost_usd"], check_teacher_only=v["check_cost_usd"])
        print(key, dict(Counter(dec)), flush=True)
    for clip in CLIPS:  # golden frames: the hand-checked labels as they are
        for name, boxes in (load_json(LABELS / f"{clip}.json").items() if SET == "train" else ()):
            out[clip][name] = {"source": "golden", "labels": [[round(v, 1) for v in b[:4]] for b in boxes], "ignore": []}
            stats["golden_frames"] += 1
            stats["golden_labels"] += len(boxes)
        save_json(dict(sorted(out[clip].items())), LABELS_AUTO / f"{clip}.json")
    summary = {"rule": RULE, "counts": dict(stats), "cost_usd": {k: round(v, 3) for k, v in cost.items()}, "cost_usd_total": round(sum(cost.values()), 3),
               "per_clip": {c: {"frames": len(out[c]), "labels": sum(len(x["labels"]) for x in out[c].values()),
                                "ignore": sum(len(x["ignore"]) for x in out[c].values())} for c in CLIPS}}
    save_json(summary, ROOT / "results" / ("labels_auto.json" if SET == "train" else f"labels_auto_{SET}.json"))
    print(summary)


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "teachers":  # teachers <name> <shard> <of>
        teachers(a[0] if a else "", *(int(x) for x in a[1:3]))
    elif sys.argv[1] == "haiku":   # haiku <shard> <of>
        haiku(*(int(x) for x in a[:2]))
    elif sys.argv[1] == "clusters":  # clusters <shard> <of>
        clusters(*(int(x) for x in a[:2]))
    else:
        merge()
