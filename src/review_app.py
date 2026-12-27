"""Local web app for reviewing teacher boxes frame by frame.

Run:  double click "Редактор рамок.app" (made by src/build_editor_app.sh), or src/start_editor.sh, or
      .venv/bin/python src/review_app.py      then open http://127.0.0.1:8890
      http://127.0.0.1:8890/?scope=eval       the control clips, at the first frame that is not confirmed yet
      http://127.0.0.1:8890/decide/eval2      disputed vehicles, one answer for all frames of a vehicle (the list is made by src/recheck.py)
      .venv/bin/python src/review_app.py --status   how many frames are confirmed and which one is next; nothing is started or written

Reads   data/frames/<clip>/*.jpg and data/labels_raw/<clip>.json (teacher output, never modified).
Writes  data/review/<clip>.json      - full review state (boxes with angle and teacher origin, reviewed flag);
        data/labels/<clip>.json      - reviewed frames only, upright boxes that enclose the rotated ones,
                                       in the format build_dataset.py / evaluate.py read;
        data/labels_obb/<clip>.json  - the same frames as rotated boxes [cx, cy, w, h, angle_deg];
        data/review/history/<clip>.jsonl - one line per change of a box (who it came from, what changed, when).

Every box has a stable id: T<n> is teacher box n of the frame, L... a box proposed by a language model,
H... a box drawn by hand. The id survives moving, rotating and saving, so runs can be compared box by box.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import threading
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from avd.boxes import iou
from avd.common import BANDS, EVAL_CLIPS, FRAMES, GOLDEN, LABELS, LABELS_RAW, RESULTS, REVIEW, ROOT, TRAIN_CLIPS, load_json
from avd.distance import HFOV_DEG, MIN_VIEW_DEG, VEHICLE_M, distances, tilt_of, view_of
from avd.review_boxes import give_ids, source, upright

LABELS_OBB = ROOT / "data" / "labels_obb"
HTML = Path(__file__).with_name("review_app.html")
BASE_CONF = 0.3  # teacher boxes at or above this are pre-accepted; lower ones are shown as candidates
SAME_PX = 1.0  # a box moved by no more than this on every side counts as unchanged
FAR_M = 450.0  # on the control clips a model proposal at this distance or beyond is not offered: the metrics end at 400 m
CLIPS = TRAIN_CLIPS + EVAL_CLIPS
NAME_RE = re.compile(r"^\d{5}\.jpg$")
HISTORY = REVIEW / "history"
AUDIT = REVIEW / "audit"  # items.json (what to ask), <n>.jpg crops, decisions.json (the answers)
DECIDE = Path(__file__).with_name("decide.html")
LOCK = threading.Lock()
SNAP_LOCK = threading.Lock()


@lru_cache(maxsize=2)
def frame_image(clip: str, name: str):
    import cv2  # imported lazily: the editor itself works without OpenCV
    return cv2.imread(str(FRAMES / clip / name))


def write_json(obj, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, p)


def raw(clip: str) -> dict:
    return load_json(LABELS_RAW / f"{clip}.json")


def state(clip: str) -> dict:
    p = REVIEW / f"{clip}.json"
    return load_json(p) if p.exists() else {}


def migrate():
    """Give ids to boxes saved before ids existed. The file is copied to data/review/backup first."""
    for clip in CLIPS:
        p = REVIEW / f"{clip}.json"
        if not p.exists():
            continue
        st = load_json(p)
        if any([give_ids(fs["boxes"]) for fs in st.values()]):
            bak = REVIEW / "backup" / f"{clip}.{time.strftime('%Y%m%d-%H%M%S')}.json"
            bak.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, bak)
            write_json(st, p)


def log_changes(clip: str, name: str, old: list, new: list, was_reviewed: bool, reviewed: bool, old_no=(), new_no=()):
    """Append what changed between two saves of a frame to the history file."""
    a, b = {x["id"]: x for x in old}, {x["id"]: x for x in new}
    ev = []
    for i, x in b.items():
        if i not in a:
            ev.append({"ev": "add", "id": i, "src": source(x), "b": x["b"], "a": x.get("a", 0.0),
                       **({"proposed": x["r"]} if x.get("r") else {})})
        elif a[i]["b"] != x["b"] or a[i].get("a", 0.0) != x.get("a", 0.0):
            ev.append({"ev": "edit", "id": i, "src": source(x), "b": x["b"], "a": x.get("a", 0.0),
                       "was_b": a[i]["b"], "was_a": a[i].get("a", 0.0)})
    ev += [{"ev": "remove", "id": i, "src": source(x), "b": x["b"], "a": x.get("a", 0.0)} for i, x in a.items() if i not in b]
    # a proposal of the language model that the reviewer refused (or took back by undo)
    ev += [{"ev": "reject", "src": "llm", "b": r} for r in new_no if r not in old_no]
    ev += [{"ev": "unreject", "src": "llm", "b": r} for r in old_no if r not in new_no]
    if was_reviewed != reviewed:
        ev.append({"ev": "reviewed" if reviewed else "unreviewed"})
    if ev:
        HISTORY.mkdir(parents=True, exist_ok=True)
        t = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(HISTORY / f"{clip}.jsonl", "a") as f:
            f.writelines(json.dumps({"t": t, "frame": name, **e}) + "\n" for e in ev)


def decide_folder(clip: str) -> Path | None:
    """items.json (the disputed vehicles), <n>.jpg, decisions.json ({n: "yes" or "no"}); None if nothing is disputed on this clip."""
    d = REVIEW / f"decide_{clip}"
    return d if clip in CLIPS and (d / "items.json").is_file() else None


def decisions(folder: Path) -> dict:
    p = folder / "decisions.json"
    return load_json(p) if p.exists() else {}


def settle(clip: str, answers: dict[str, str | None], items: list[dict]):
    """One answer holds for every frame of a vehicle that is not confirmed yet: "yes" adds its boxes, "no" refuses them, None leaves them open again."""
    st, changed = state(clip), False
    for item in items:
        if str(item["n"]) not in answers:
            continue
        answer = answers[str(item["n"])]
        for name, b in item["boxes"]:
            fs = st.get(name)
            if not fs or fs.get("reviewed"):
                continue
            old, old_no = fs["boxes"], fs.get("no", [])
            boxes, no = [x for x in old if x.get("r") != b and x["b"] != b], [r for r in old_no if r != b]
            if answer == "yes":
                boxes = old if len(boxes) < len(old) else [*old, {"b": b, "o": None, "a": 0.0, "s": "llm", "r": b}]
            elif answer == "no":
                no.append(b)
            if boxes == old and no == old_no:
                continue
            give_ids(boxes)
            log_changes(clip, name, old, boxes, False, False, old_no, no)
            st[name] = {**{k: v for k, v in fs.items() if k != "no"}, "boxes": boxes, "rev": fs.get("rev", 0) + 1, **({"no": no} if no else {})}
            changed = True
    if changed:
        write_json(st, REVIEW / f"{clip}.json")


def golden() -> dict:
    return load_json(GOLDEN) if GOLDEN.exists() else {}


def llm_boxes(clip: str, name: str) -> list:
    """Boxes a language model proposed for this frame (llm_label.py), best available stage first."""
    p = RESULTS / f"llm_{clip}_{name[:5]}.json"
    if not p.exists():
        return []
    rep = load_json(p)
    for stage in ("verify", "tiles", "full"):
        if stage in rep:
            return [b[:4] for b in rep[stage]["boxes"]]
    return []


def ensemble_votes(clip: str, name: str) -> list:
    """What each model of the labelling ensemble said about every candidate of the frame (saved by workflow.py / label_train.py):
    box, YOLO26x and OWLv2 confidence (null = below 0.1 or not found), found by the Haiku search, the answers of the Haiku check."""
    for d in ("clusters", "train_clusters", "eval_clusters"):
        p = RESULTS / "workflow" / d / f"{clip}_{name[:5]}.json"
        if p.exists():
            return [{"b": c["b"], "yolo": c["conf"].get("yolo26x"), "owl": c["conf"].get("owlv2-base"), "found": c["haiku"],
                     "said": c["votes"] or []}
                    for c in load_json(p)["clusters"]]
    return []


def frame_stats(teacher: list, boxes: list) -> dict:
    """Compare reviewed boxes with the teacher boxes they came from."""
    s = {"kept": 0, "fixed": 0, "removed": 0, "added": 0, "accepted": 0, "llm": 0}
    used = set()
    for b in boxes:
        o = b.get("o")
        if o is None or not (0 <= o < len(teacher)):
            s["llm" if b.get("s") == "llm" else "added"] += 1  # proposed by a language model, or drawn by hand
            continue
        used.add(o)
        t = teacher[o]
        moved = bool(b.get("a")) or max(abs(b["b"][i] - t[i]) for i in range(4)) > SAME_PX
        if t[4] < BASE_CONF:
            s["accepted"] += 1  # low-confidence candidate the reviewer switched on
        elif moved:
            s["fixed"] += 1
        else:
            s["kept"] += 1
    s["removed"] = sum(1 for i, t in enumerate(teacher) if t[4] >= BASE_CONF and i not in used)
    return s


def all_stats() -> dict:
    g = golden()
    out = {}
    for clip in CLIPS:
        r, st = raw(clip), state(clip)
        tot = {"frames": len(r), "reviewed": 0, "golden": len(g.get(clip, [])), "golden_reviewed": 0,
               "kept": 0, "fixed": 0, "removed": 0, "added": 0, "accepted": 0, "llm": 0}
        for name, fs in st.items():
            if not fs.get("reviewed") or name not in r:
                continue
            tot["reviewed"] += 1
            tot["golden_reviewed"] += name in g.get(clip, [])
            for k, v in frame_stats(r[name], fs["boxes"]).items():
                tot[k] += v
        out[clip] = tot
    return out


def default_boxes(clip: str, name: str) -> list:
    """What the editor shows for a frame that was never saved: the confident teacher boxes."""
    return [{"b": [round(v, 2) for v in t[:4]], "o": i, "a": 0.0, "id": f"T{i}"} for i, t in enumerate(raw(clip)[name]) if t[4] >= BASE_CONF]


def open_proposals(clip: str, name: str, fs: dict | None) -> int:
    """How many ensemble proposals of the frame are neither accepted nor refused."""
    def near(l, b):  # the same test as in the page: such a proposal is the vehicle of an accepted box
        return iou(l, b) >= 0.3 or (b[0] <= (l[0] + l[2]) / 2 <= b[2] and b[1] <= (l[1] + l[3]) / 2 <= b[3])
    on = [upright(b) for b in (fs["boxes"] if fs else default_boxes(clip, name))]
    no = fs.get("no", []) if fs else []
    offered = llm_boxes(clip, name)
    if offered and clip in EVAL_CLIPS:
        offered = [l for l, d in zip(offered, distances(offered, view_of(clip, name))) if d < FAR_M]
    return sum(not any(max(abs(p - q) for p, q in zip(l, r)) < 0.5 for r in no) and not any(near(l, b) for b in on) for l in offered)


def review_status() -> list[str]:
    """Lines for the terminal: confirmed frames per clip, the next one, and how many boxes and proposals wait there."""
    out = []
    for clip in EVAL_CLIPS:
        r, st = raw(clip), state(clip)
        todo = [n for n in sorted(r) if not st.get(n, {}).get("reviewed")]
        line = f"{clip}: перевірено {len(r) - len(todo)} з {len(r)} кадрів"
        if todo:
            boxes = sum(len(st[n]["boxes"]) if n in st else len(default_boxes(clip, n)) for n in todo)
            line += (f"; наступний кадр {int(todo[0][:5])}; лишилося переглянути {boxes} рамок і "
                     f"{sum(open_proposals(clip, n, st.get(n)) for n in todo)} невирішених пропозицій")
        out.append(line)
    return out


def finish(frames: list, dry: bool) -> dict:
    """Mark the given frames reviewed as they are (dry: only count). The state is copied to data/review/backup first."""
    todo, undecided, saved = 0, 0, []
    for clip in dict.fromkeys(c for c, _ in frames):
        r, st = raw(clip), state(clip)
        names = [n for c, n in frames if c == clip and n in r and not st.get(n, {}).get("reviewed")]
        todo += len(names)
        undecided += sum(open_proposals(clip, n, st.get(n)) for n in names)
        if dry or not names:
            continue
        p = REVIEW / f"{clip}.json"
        if p.exists():
            (REVIEW / "backup").mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, REVIEW / "backup" / f"{clip}.{time.strftime('%Y%m%d-%H%M%S')}.before_finish.json")
        for n in names:
            old = st.get(n)
            boxes, no = (old["boxes"], old.get("no", [])) if old else (default_boxes(clip, n), [])
            log_changes(clip, n, boxes, boxes, False, True, no, no)
            st[n] = {**(old or {"boxes": boxes}), "reviewed": True, "rev": (old.get("rev", 0) if old else 0) + 1}
        write_json(st, p)
        export_labels(clip, st)
        saved.append(f"data/labels/{clip}.json")
    return {"ok": True, "todo": todo, "undecided": undecided, "saved": saved}


def export_labels(clip: str, st: dict):
    """Reviewed frames only. Upright rows are [x1, y1, x2, y2, 1.0, 0.0] like the teacher output."""
    meta = load_json(FRAMES / clip / "meta.json")
    done = {n: fs["boxes"] for n, fs in sorted(st.items()) if fs.get("reviewed")}
    write_json({n: [[*[round(v, 2) for v in upright(b, meta["width"], meta["height"])], 1.0, 0.0] for b in bs]
                for n, bs in done.items()}, LABELS / f"{clip}.json")
    write_json({n: [[round((b["b"][0] + b["b"][2]) / 2, 2), round((b["b"][1] + b["b"][3]) / 2, 2),
                     round(b["b"][2] - b["b"][0], 2), round(b["b"][3] - b["b"][1], 2), b.get("a", 0.0)] for b in bs]
                for n, bs in done.items()}, LABELS_OBB / f"{clip}.json")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype.startswith(("application/json", "text/html")) else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, code=200):
        self.send(code, json.dumps(obj).encode(), "application/json")

    def parts(self):
        return [p for p in self.path.split("?")[0].split("/") if p]

    def clip_frame(self, p):
        if len(p) == 2 and p[0] in CLIPS and NAME_RE.match(p[1]):
            return p[0], p[1]
        return None

    def do_GET(self):
        p = self.parts()
        if not p:
            return self.send(200, HTML.read_bytes(), "text/html; charset=utf-8")
        if p == ["api", "ping"]:
            return self.json({"ok": True})
        if p == ["api", "frames"]:
            g = golden()
            frames = []
            for clip in CLIPS:
                r, st, meta = raw(clip), state(clip), load_json(FRAMES / clip / "meta.json")
                for name in sorted(r):
                    fs = st.get(name)
                    frames.append({"clip": clip, "name": name, "w": meta["width"], "h": meta["height"],
                                   "golden": name in g.get(clip, []), "eval": clip in EVAL_CLIPS, "tilt": tilt_of(clip, int(name[:-4])),
                                   "reviewed": bool(fs and fs.get("reviewed")),
                                   "n": len(fs["boxes"]) if fs else sum(1 for b in r[name] if b[4] >= BASE_CONF)})
            return self.json({"frames": frames, "base_conf": BASE_CONF, "bands": BANDS,
                              "hfov": HFOV_DEG, "vehicle": VEHICLE_M, "min_view": MIN_VIEW_DEG, "far_m": FAR_M})
        if p == ["api", "stats"]:
            return self.json(all_stats())
        if p == ["audit"]:  # the list of questionable labels with a decision per item
            return self.send(200, (HTML.parent / "audit.html").read_bytes(), "text/html; charset=utf-8")
        if p == ["api", "audit"]:
            d = load_json(AUDIT / "items.json") if (AUDIT / "items.json").exists() else {"items": []}
            dec = AUDIT / "decisions.json"
            return self.json({**d, "decisions": load_json(dec) if dec.exists() else {}})
        if len(p) == 3 and p[:2] == ["audit", "img"] and re.fullmatch(r"\d+\.jpg", p[2]) and (AUDIT / p[2]).exists():
            return self.send(200, (AUDIT / p[2]).read_bytes(), "image/jpeg")
        if len(p) == 2 and p[0] == "decide" and decide_folder(p[1]):
            return self.send(200, DECIDE.read_bytes(), "text/html; charset=utf-8")
        if len(p) == 3 and p[:2] == ["api", "decide"] and (d := decide_folder(p[2])):
            return self.json({**load_json(d / "items.json"), "decisions": decisions(d)})
        if len(p) == 3 and p[0] == "decide" and (d := decide_folder(p[1])) and re.fullmatch(r"\d+\.jpg", p[2]) and (d / p[2]).exists():
            return self.send(200, (d / p[2]).read_bytes(), "image/jpeg")
        if len(p) == 3 and p[0] == "img" and (cf := self.clip_frame(p[1:])):
            f = FRAMES / cf[0] / cf[1]
            return self.send(200, f.read_bytes(), "image/jpeg") if f.exists() else self.json({"error": "no image"}, 404)
        if len(p) == 4 and p[:2] == ["api", "labels"] and (cf := self.clip_frame(p[2:])):
            clip, name = cf
            teacher = raw(clip).get(name)
            if teacher is None:
                return self.json({"error": "no frame"}, 404)
            fs = state(clip).get(name)
            return self.json({"teacher": [[*b[:5]] for b in teacher], "llm": llm_boxes(clip, name),
                              "votes": ensemble_votes(clip, name),
                              "boxes": fs["boxes"] if fs else None, "rev": fs.get("rev", 0) if fs else 0,
                              "no": fs.get("no", []) if fs else [],
                              "reviewed": bool(fs and fs.get("reviewed"))})
        self.json({"error": "not found"}, 404)

    def do_POST(self):
        p = self.parts()
        if p == ["api", "audit"]:
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                return self.json({"error": "foreign origin"}, 403)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                dec = {str(k): {"do": str(v["do"])[:20] if v.get("do") else None, "note": str(v.get("note") or "")[:500]}
                       for k, v in body.items() if isinstance(v, dict)}
            except (ValueError, KeyError, TypeError, AttributeError):
                return self.json({"error": "bad request"}, 400)
            with LOCK:
                write_json(dec, AUDIT / "decisions.json")
            return self.json({"ok": True})
        if len(p) == 3 and p[:2] == ["api", "decide"] and (d := decide_folder(p[2])):
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                return self.json({"error": "foreign origin"}, 403)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                items = load_json(d / "items.json")["items"]
                known = {str(i["n"]) for i in items}
                if not isinstance(body, dict) or not all(k in known and v in ("yes", "no", None) for k, v in body.items()):
                    raise ValueError("an unknown vehicle or answer")
            except (ValueError, KeyError, TypeError) as e:
                return self.json({"error": str(e)}, 400)
            with LOCK:
                now = {k: v for k, v in (decisions(d) | body).items() if v}
                write_json(now, d / "decisions.json")
                settle(p[2], body, items)
            return self.json({"ok": True, "decided": len(now)})
        if p == ["api", "finish"]:  # the button "all boxes checked"
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                return self.json({"error": "foreign origin"}, 403)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                frames = [cf for f in body["frames"] if (cf := self.clip_frame(list(f)))]
            except (ValueError, KeyError, TypeError):
                return self.json({"error": "bad request"}, 400)
            with LOCK:
                return self.json(finish(frames, body.get("dry") is not False))
        if not (len(p) == 4 and p[0] == "api" and p[1] in ("labels", "snap") and (cf := self.clip_frame(p[2:]))):
            return self.json({"error": "not found"}, 404)
        if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
            return self.json({"error": "foreign origin"}, 403)
        clip, name = cf
        if p[1] == "snap":
            return self.snap(clip, name)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            boxes = []
            for b in body["boxes"]:
                x1, y1, x2, y2 = (float(v) for v in b["b"])
                o = b.get("o")
                if o is not None and not isinstance(o, int):
                    raise ValueError("bad origin")
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                    raise ValueError("bad box")
                a = float(b.get("a", 0.0))
                if not math.isfinite(a) or abs(a) > 180:
                    raise ValueError("bad angle")
                box = {"b": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)], "o": o, "a": round(a, 1)}
                if o is None and b.get("s") == "llm":
                    box["s"] = "llm"
                    r = b.get("r")  # where the model put the box before the reviewer touched it
                    if isinstance(r, list) and len(r) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in r):
                        box["r"] = [round(float(v), 2) for v in r]
                if isinstance(b.get("id"), str):
                    box["id"] = b["id"]
                boxes.append(box)
            give_ids(boxes)
            reviewed = bool(body.get("reviewed"))
            no = body.get("no")  # refused model proposals; absent in pages loaded before this existed
            if no is not None:
                if not all(isinstance(r, list) and len(r) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in r) for r in no):
                    raise ValueError("bad rejected box")
                no = [[round(float(v), 2) for v in r] for r in no]
            base = body.get("rev")  # version of the frame the page edited; absent in pages loaded before versions existed
            if base is not None and not isinstance(base, int):
                raise ValueError("bad rev")
        except (KeyError, TypeError, ValueError) as e:
            return self.json({"error": str(e)}, 400)
        with LOCK:
            if name not in raw(clip):
                return self.json({"error": "no frame"}, 404)
            st = state(clip)
            old = st.get(name)
            rev = old.get("rev", 0) if old else 0
            old_no = old.get("no", []) if old else []
            if no is None:
                no = old_no
            if base is not None and base != rev:
                if old and old["boxes"] == boxes and bool(old.get("reviewed")) == reviewed and old_no == no:
                    return self.json({"ok": True, "n": len(boxes), "rev": rev})  # the same save sent twice (its answer was lost)
                return self.json({"error": "frame was changed elsewhere", "rev": rev}, 409)
            # before the first save the frame is what the editor showed: confident teacher boxes
            before = old["boxes"] if old else default_boxes(clip, name)
            log_changes(clip, name, before, boxes, bool(old and old.get("reviewed")), reviewed, old_no, no)
            st[name] = {"boxes": boxes, "reviewed": reviewed, "rev": rev + 1, **({"no": no} if no else {})}
            write_json(st, REVIEW / f"{clip}.json")
            export_labels(clip, st)
        self.json({"ok": True, "n": len(boxes), "rev": rev + 1})


    def snap(self, clip: str, name: str):
        """Fit each posted box to the object under it; boxes that cannot be fitted come back unchanged."""
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            boxes = [([float(v) for v in b["b"]], float(b.get("a", 0.0))) for b in body["boxes"]]
            if len(boxes) > 500 or any(len(b) != 4 or not all(math.isfinite(v) for v in (*b, a)) for b, a in boxes):
                raise ValueError("bad boxes")
            oriented = bool(body.get("oriented"))
            tight = bool(body.get("tight"))  # shrink teacher boxes to the vehicle body without its shadow
            click = body.get("click")  # [x, y, expected size]: build one box around the clicked object instead
            if click is not None and not (isinstance(click, list) and len(click) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in click)):
                raise ValueError("bad click")
        except (KeyError, TypeError, ValueError) as e:
            return self.json({"error": str(e)}, 400)
        try:
            from snap import click_box, snap_box, tighten_boxes
        except ImportError:
            return self.json({"error": "OpenCV is not installed"}, 501)
        with SNAP_LOCK:
            img = frame_image(clip, name)
            if img is None:
                return self.json({"error": "no image"}, 404)
            if click is not None:
                nb, na, ok = click_box(img, float(click[0]), float(click[1]), float(click[2]), oriented)
                return self.json({"box": {"b": nb, "a": na, "ok": ok}})
            if tight:
                up = [b for b, a in boxes if a == 0]
                try:
                    res = iter(tighten_boxes(img, up))
                except Exception as e:  # model failed to load
                    return self.json({"error": str(e)}, 501)
                out = [dict(zip(("b", "ok"), next(res)), a=0) if a == 0 else {"b": b, "a": a, "ok": False}
                       for b, a in boxes]
                return self.json({"boxes": out})
            out = []
            for b, a in boxes:
                nb, na, ok = snap_box(img, b, a, oriented)
                out.append({"b": nb, "a": na, "ok": ok})
        self.json({"boxes": out})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--status", action="store_true", help="print how far the check of the control clips is and exit; writes nothing")
    a = ap.parse_args()
    if a.status:
        raise SystemExit(print("\n".join(review_status())))
    migrate()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"Редактор рамок: http://127.0.0.1:{a.port}   (зупинити: Ctrl+C)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
