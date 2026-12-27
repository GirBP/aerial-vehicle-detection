"""The third look as src/recheck.py reads it. Frames the person has confirmed and boxes they have accepted are not touched."""
import json, random, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "neon")]
from fix3 import *
from sheets import crop, sheet
UNSURE = [(3, [3218, 129, 3247, 147]), (12, [564, 437, 603, 452]), (17, [375, 730, 409, 767]), (14, [3284, 205, 3313, 228]), (25, [1695, 488, 1725, 503]), (19, [1164, 727, 1197, 740]), (2, [3675, 457, 3705, 467]), (23, [3614, 940, 3646, 950]), (6, [718, 1662, 768, 1689])]
def build(no=()):
    st = review(); a = load_json(ROOT / "data/review/decide_eval2/decisions.json"); q = load_json(ROOT / "data/review/decide_eval2/items.json")["items"]; mine = {(f, tuple(b)) for i in q if a.get(str(i["n"])) == "yes" for f, b in i["boxes"]}; still = json.load(open(HERE / "still.json"))
    out, log = apply(st, still); F = json.load(open(HERE / "follow.json")); n_ = 0
    o26 = next(b for f, b, _ in F["orange bus"] if f == "00026.jpg"); out["00025.jpg"].append({"b": [346., 699., 395., 723.], "old": False, "how": "hand"}); out["00026.jpg"].append({"b": [round(o26[0] + 2, 1), o26[1], round(o26[0] + 33, 1), round(o26[1] + 23, 1)], "old": False, "how": "hand"})
    for f, b in mine:      # what the person has accepted is brought by the cards, whatever the readers say
        if not any(max(abs(p - r) for p, r in zip(o["b"], b)) < .06 for o in out[f]): log["not found"].append(("accepted box touched", f, b))
        out[f] = [o for o in out[f] if max(abs(p - r) for p, r in zip(o["b"], b)) >= .06 and (o["old"] or iou(o["b"], b) < .4)]
    for k, b in no: out[f_(k)] = [o for o in out[f_(k)] if iou(o["b"], b) < .5]
    log["tractor"] = n_; return st, out, log, q, mine
if __name__ == "__main__":
    st, out, log, q, mine = build(); print(log, sum(map(len, out.values())))
    if sys.argv[1:] == ["judge"]:
        from run_eval2 import one
        new = [(f, o["b"]) for f, L in out.items() for o in L if not o["old"]]; random.seed(8); L = [(f_(k), b) for k, b in UNSURE] + random.sample(new, 21); (HERE / "sheets").mkdir(exist_ok=True); files = []
        for j in range(0, 30, 10): p = HERE / f"sheets/un_{j}.jpg"; sheet([(j + i + 1, [x]) for i, x in enumerate(L[j:j + 10])], p, 5 * 340 + 4, 1, 330); files.append(p)
        r = one(("judge_third", files, list(range(1, 31)), "gemini-4-neon", "low")); A = {a["n"]: a["what"] for a in r["answer"]["answers"]} if "answer" in r else {}; print(r.get("error") or r["seconds"], "| unsure:", [(L[i][0][3:5], [round(v) for v in L[i][1]], A.get(i + 1)) for i in range(9)], "| added:", {w: sum(A.get(i + 1) == w for i in range(9, 30)) for w in set(A.values())}, [(i + 1, L[i][0][3:5], A.get(i + 1)) for i in range(9, 30) if A.get(i + 1) != "one"])
    if sys.argv[1:] == ["write"]:
        new = [(f, o["b"]) for f, L in out.items() for o in L if not o["old"]]; BAD = json.load(open(HERE / "bad_two.json")); st, out, log, q, mine = build([(int(f[:5]), b) for f, b in BAD])
        P = ROOT / "data/review/recheck/eval2.json"; before = load_json(P); known = {(f, tuple(b["b"])): b for f, L in before["frames"].items() for b in L}; frames = {"00001.jpg": before["frames"]["00001.jpg"]}
        for f, L in out.items():
            if f == "00001.jpg": continue
            now = {tuple(b["b"]): i for i, b in enumerate(st[f]["boxes"])}; frames[f] = []
            for o in L:
                b = [round(float(max(0, min(v, m))), 1) for v, m in zip(o["b"], (3840, 2160, 3840, 2160))] if not o["old"] else o["b"]; k = known.get((f, tuple(b)), {}); frames[f].append({"b": b, "acc": now.get(tuple(b)), "how": k.get("how") or o.get("how", "seen"), "voices": k.get("voices", [])})
        bus = []; B = json.load(open(HERE / "bus.json")); F = json.load(open(HERE / "follow.json"))
        for f in FR[1:23]:      # the third bus: its roof over the canopy and its front beside it, always at one place from the first bus
            first = next((o["b"] for o in out[f] if B.get(f) and abs(o["b"][0] - (B[f][0] - 35)) < 4 and abs(o["b"][1] - (B[f][1] + 12)) < 4), None) or {"00015.jpg": [2346, 1639, 2496, 1715], "00021.jpg": [2135, 1960, 2284, 2036]}.get(f)
            if first: bus.append([f, [round(float(v), 1) for v in (first[0] - 38, first[1] + 38, first[2] - 28, min(2160, first[3] + 34))]])
        for f, b in bus: frames[f] = [x for x in frames[f] if iou(x["b"], b) < .45]      # asked about, so not in the labelling yet
        asked = [*q, {"n": 41, "note": "Третій чорний автобус: дах із білим люком видно над навісом, а його перед — праворуч від навісу", "advice": None, "boxes": bus}, {"n": 42, "note": "Щось із чорними колесами біля заправки: тягач чи ряд мотоциклів", "advice": None, "boxes": [[f, b] for f, b, v in F["tractor"] if f != "00001.jpg"]}]
        H = 300; sep = np.zeros((H, 5, 3), np.uint8); area = lambda x: (x[1][2] - x[1][0]) * (x[1][3] - x[1][1])
        for i in asked[-2:]:
            bs = i["boxes"]; b1 = max(bs, key=area); far = max(bs, key=lambda x: abs(int(x[0][:5]) - int(b1[0][:5]))); cv2.imwrite(str(ROOT / f"data/review/decide_eval2/{i['n']}.jpg"), np.hstack([crop(b1[0], b1[1], H, 5.0, 190), sep, crop(b1[0], b1[1], H, 1.7, 44), sep, np.vstack([crop(far[0], far[1], 150, 1.7, 44), crop(far[0], far[1], 150, 4.0, 120)])]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        json.dump({"frames": dict(sorted(frames.items())), "questions": asked, "confirmed": ["00001.jpg"]}, open(HERE / "look3.json", "w"), ensure_ascii=False); print("frames", len(frames), "boxes", sum(map(len, frames.values())), "new", sum(b["acc"] is None for f, L in frames.items() if f != "00001.jpg" for b in L), "cards", [(i["n"], len(i["boxes"])) for i in asked[-2:]])
