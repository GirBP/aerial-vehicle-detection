"""Label-preparation workflow, measured on the golden set.

  1. candidates   two teachers (OWLv2, YOLO26x) and the Haiku search, merged into clusters
  2. check        Haiku classifies every cluster in its own crop, VOTES times (results cached on disk)
  3. time         a cluster is supported when a teacher also sees an object at that place 0.1 s earlier / later
  4. decision     label / ignore zone / drop, by rules tuned on half of the golden frames and reported on the other half

build: makes results/workflow/clusters.json (pays for the missing Haiku checks)
score: tunes the rules and writes results/workflow.json
"""
import argparse
import itertools

import cv2
import numpy as np

from avd.boxes import iou_matrix
from avd.common import BAND_NAMES, FRAMES, LABELS, ROOT, load_json, save_json
from avd.distance import bands_of, view_of
from avd.ensemble import MOTO, TEACHERS, W, clusters_of, decide, key_file, relative_size
from avd.images import read_image


def build(a):
    from avd.llm import Caller, check, load_env
    load_env()
    gold = [f"{clip}/{n}" for clip in "ABCD" for n in load_json(LABELS / f"{clip}.json")]
    teacher = {t: load_json(ROOT / "results" / "teachers" / f"{t}.json")["pred"] for t in TEACHERS}
    allc, cost, calls = {}, 0.0, 0
    for key in gold:
        f = W / "clusters" / key_file(key)
        if f.exists():
            allc[key] = load_json(f)
        else:
            cl = clusters_of(key, teacher, load_json(ROOT / "results" / "llm_golden" / key_file(key)))
            todo = [c for c in cl if c["votes"] is None]
            if a.dry:
                allc[key] = {"clusters": cl, "check_cost_usd": 0, "check_calls": 0}
                print(key, len(cl), "clusters,", len(todo), "need a check", flush=True)
                continue
            call = Caller("medium")
            for c, v in zip(todo, check(call, read_image(FRAMES / key), [c["b"] for c in todo])):
                c["votes"] = v
            allc[key] = {"clusters": cl, "check_cost_usd": round(call.cost(), 5), "check_calls": call.usage["calls"]}
            save_json(allc[key], f)
            print(key, len(cl), "clusters,", len(todo), f"checked ${call.cost():.4f}", flush=True)
        cost += allc[key]["check_cost_usd"]
        calls += allc[key]["check_calls"]
    n = sum(len(v["clusters"]) for v in allc.values())
    need = sum(c["votes"] is None for v in allc.values() for c in v["clusters"])
    print(f"{n} clusters, {need} without votes, extra checks: {calls} calls ${cost:.3f}")


def homography(src: np.ndarray, dst: np.ndarray):
    """Maps points of src into dst (camera motion between two frames 0.1 s apart); identity if it cannot be found."""
    s = 960 / max(src.shape[:2])
    a, b = (cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s) for x in (src, dst))
    orb = cv2.ORB_create(3000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None:
        return np.eye(3)
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 30:
        return np.eye(3)
    H, _ = cv2.findHomography(np.float32([ka[x.queryIdx].pt for x in m]) / s, np.float32([kb[x.trainIdx].pt for x in m]) / s, cv2.RANSAC, 3.0)
    return H if H is not None else np.eye(3)


def temporal(allc: dict):
    """Adds c["temp"] = in how many of the two neighbour frames a teacher sees an object of similar size at that place."""
    f = W / "temporal.json"
    cache = load_json(f) if f.exists() else {}
    nb = {t: load_json(W / f"nb_{t}.json") for t in TEACHERS}
    for key, v in allc.items():
        if key not in cache:
            clip, fn = key.split("/")
            img = read_image(FRAMES / key)
            sup = np.zeros(len(v["clusters"]), int)
            for tag in ("m", "p"):
                p = ROOT / "data" / "frames_nb" / clip / f"{fn[:5]}_{tag}.jpg"
                if not p.exists():
                    continue
                H = homography(read_image(p), img)
                det = np.array([b[:4] for t in TEACHERS for b in nb[t].get(f"{key}:{tag}", []) if int(b[5]) != MOTO], np.float32).reshape(-1, 4)
                if not len(det):
                    continue
                ctr = cv2.perspectiveTransform(((det[:, :2] + det[:, 2:]) / 2)[None], H)[0]
                size = np.maximum(det[:, 2] - det[:, 0], det[:, 3] - det[:, 1])
                for i, c in enumerate(v["clusters"]):
                    b = c["b"]
                    s = max(b[2] - b[0], b[3] - b[1])
                    d = np.hypot(ctr[:, 0] - (b[0] + b[2]) / 2, ctr[:, 1] - (b[1] + b[3]) / 2)
                    sup[i] += bool(((d <= max(0.8 * s, 10)) & (size > 0.5 * s) & (size < 2 * s)).any())
            cache[key] = sup.tolist()
            save_json(cache, f)
        for c, t in zip(v["clusters"], cache[key]):
            c["temp"] = t


def motion_and_moto(allc: dict):
    """Adds c["motion"] (share of the box that changed between the frames 0.1 s before and after, camera motion removed)
    and c["moto"] (highest confidence with which a teacher calls this place a motorcycle)."""
    f = W / "motion.json"
    cache = load_json(f) if f.exists() else {}
    teacher = {t: load_json(ROOT / "results" / "teachers" / f"{t}.json")["pred"] for t in TEACHERS}
    for key, v in allc.items():
        if key not in cache:
            clip, fn = key.split("/")
            img = read_image(FRAMES / key)
            Hh, Ww = img.shape[:2]
            warped = []
            for tag in ("m", "p"):
                p = ROOT / "data" / "frames_nb" / clip / f"{fn[:5]}_{tag}.jpg"
                if p.exists():
                    nbi = read_image(p)
                    g = cv2.warpPerspective(cv2.cvtColor(nbi, cv2.COLOR_BGR2GRAY), homography(nbi, img), (Ww, Hh), borderValue=0)
                    warped.append(cv2.GaussianBlur(g, (5, 5), 0).astype(np.int16))
            out = [0.0] * len(v["clusters"])
            if len(warped) == 2:
                d = np.abs(warped[0] - warped[1])
                d[(warped[0] == 0) | (warped[1] == 0)] = 0  # outside one of the frames
                thr = max(14.0, 4.0 * float(np.median(d)))
                for i, c in enumerate(v["clusters"]):
                    x1, y1, x2, y2 = (int(round(t)) for t in c["b"])
                    box = d[max(0, y1):y2, max(0, x1):x2]
                    out[i] = round(float((box > thr).mean()), 3) if box.size else 0.0
            cache[key] = out
            save_json(cache, f)
        motos = [b for t in TEACHERS for b in teacher[t][key] if int(b[5]) == MOTO]
        for c, m in zip(v["clusters"], cache[key]):
            c["motion"] = m
            b = c["b"]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            c["moto"] = max((q[4] for q in motos if q[0] <= cx <= q[2] and q[1] <= cy <= q[3]
                             and (q[2] - q[0]) * (q[3] - q[1]) < 3 * (b[2] - b[0]) * (b[3] - b[1])), default=0.0)


def measure(allc: dict, gold: dict, keys: list, r: dict, thr: float = 0.5) -> dict:
    tp = fp = n = ign_gold = n_ign = 0
    ious, bands, hits, clip_stat, fps = [], [], [], {}, []
    for key in keys:
        g = np.array([b[:4] for b in gold[key]], np.float32).reshape(-1, 4)
        dec = [decide(c, r) for c in allc[key]["clusters"]]
        lab = [c for c, d in zip(allc[key]["clusters"], dec) if d == "label"]
        ign = np.array([c["b"] for c, d in zip(allc[key]["clusters"], dec) if d == "ignore"], np.float32).reshape(-1, 4)
        p = np.array([c["b"] for c in lab], np.float32).reshape(-1, 4)
        m = iou_matrix(p, g) if len(p) and len(g) else np.zeros((len(p), len(g)))
        taken, used = np.zeros(len(g), bool), np.zeros(len(p), bool)
        for i in (np.argsort(-m.max(1)) if m.size else []):
            j = int(np.argmax(np.where(taken, -1, m[i])))
            if not taken[j] and m[i, j] >= thr:
                taken[j], used[i] = True, True
                ious.append(float(m[i, j]))
        if len(ign) and len(g):
            ign_gold += int(((iou_matrix(ign, g) >= 0.3).any(0) & ~taken).sum())
        n_ign += len(ign)
        t = int(taken.sum())
        tp, fp, n = tp + t, fp + len(p) - t, n + len(g)
        s = clip_stat.setdefault(key[0], [0, 0, 0])
        s[0], s[1], s[2] = s[0] + t, s[1] + len(g), s[2] + len(p) - t
        fps += [(key, lab[i]) for i in np.nonzero(~used)[0]]
        for k, hit in zip(bands_of(g, view_of(*key.split("/"))), taken):
            bands.append(2 if k is None else k)
            hits.append(hit)
    bands, hits = np.array(bands), np.array(hits)
    pr, rc = tp / max(tp + fp, 1), tp / max(n, 1)
    return {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(2 * pr * rc / max(pr + rc, 1e-9), 3), "tp": tp, "fp": fp, "fn": n - tp,
            "mean_iou": round(float(np.mean(ious)), 3) if ious else 0.0, "ignore_zones": n_ign, "missed_gold_inside_ignore": ign_gold,
            "recall_by_band": {nm: [int(hits[bands == b].sum()), int((bands == b).sum())] for b, nm in enumerate([*BAND_NAMES, ">400m"])},
            "tp_gold_fp_by_clip": clip_stat, "_fps": fps}


def load_all():
    gold = {f"{clip}/{n}": b for clip in "ABCD" for n, b in load_json(LABELS / f"{clip}.json").items()}
    allc = {k: load_json(W / "clusters" / key_file(k)) for k in gold}
    temporal(allc)
    motion_and_moto(allc)
    relative_size(allc)
    return gold, allc


def score(a):
    gold, allc = load_all()
    by_clip = {c: sorted(k for k in gold if k[0] == c) for c in "ABCD"}
    tune = [k for ks in by_clip.values() for k in ks[0::2]]
    test = [k for ks in by_clip.values() for k in ks[1::2]]
    grid = [dict(yes=y, src=s, conf=c, temp=0, need_temp=nt, motion=mo, moto=mt) for y, s, c, nt, mo, mt in
            itertools.product((2, 3), (2, 3, 9), (0.2, 0.3, 0.4, 0.5, 9), (False, True), (0, 0.15, 0.3, 0.5), (0, 0.1, 0.25))
            if not (s == 9 and c == 9 and mo == 0)]
    rows = [(r, measure(allc, gold, tune, r)) for r in grid]
    picks = {}
    for name, floor in (("balanced", 0.0), ("precise", a.precision)):
        ok = [x for x in rows if x[1]["precision"] >= floor] or rows
        picks[name] = max(ok, key=lambda x: (x[1]["f1"] if floor == 0 else x[1]["recall"], x[1]["precision"]))[0]
    base = {"no_time_no_rules": dict(yes=3, src=0, conf=0, temp=0, need_temp=False),
            "previous_rule": dict(yes=2, src=3, conf=0.4, temp=0, need_temp=True)}
    out = {"tune_frames": tune, "test_frames": test, "precision_target_for_precise": a.precision, "variants": {}}
    for name, r in {**base, **picks}.items():
        res = {part: measure(allc, gold, ks, r) for part, ks in (("tune", tune), ("test", test), ("all", list(gold)))}
        fps = res["test"].pop("_fps")
        for v in res.values():
            v.pop("_fps", None)
        out["variants"][name] = {"rule": r, **res}
        t = res["test"]
        print(f"{name}: {r}\n   tune P {res['tune']['precision']} R {res['tune']['recall']} | TEST P {t['precision']} R {t['recall']} F1 {t['f1']} "
              f"tp/fp/fn {t['tp']}/{t['fp']}/{t['fn']} iou {t['mean_iou']} ignore {t['ignore_zones']} (gold inside {t['missed_gold_inside_ignore']}) "
              f"{t['recall_by_band']} {t['tp_gold_fp_by_clip']}", flush=True)
        if name == "precise":
            save_json([[k, c] for k, c in fps], W / "test_false_positives.json")
    n_frames = len(gold)
    search = sum(load_json(ROOT / "results" / "llm_golden" / key_file(k))["search"]["cost_usd"] for k in gold)
    chk1 = sum(load_json(ROOT / "results" / "llm_golden" / key_file(k))["check"]["cost_usd"] for k in gold)
    chk2 = sum(v["check_cost_usd"] for v in allc.values())
    out["cost_usd_per_frame"] = {"haiku_search": round(search / n_frames, 4), "haiku_check_of_haiku_candidates": round(chk1 / n_frames, 4),
                                 "haiku_check_of_teacher_only_candidates": round(chk2 / n_frames, 4), "total": round((search + chk1 + chk2) / n_frames, 4)}
    out["cost_usd_golden_24_frames"] = round(search + chk1 + chk2, 3)
    out["cost_usd_91_training_frames_estimate"] = round((search + chk1 + chk2) / n_frames * 91, 2)
    save_json(out, ROOT / "results" / "workflow.json")
    print(out["cost_usd_per_frame"], out["cost_usd_golden_24_frames"], out["cost_usd_91_training_frames_estimate"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "score"])
    ap.add_argument("--dry", action="store_true", help="build: only count what would be checked")
    ap.add_argument("--precision", type=float, default=0.93, help="score: precision the 'precise' rule must reach on the tuning half")
    a = ap.parse_args()
    {"build": build, "score": score}[a.step](a)
