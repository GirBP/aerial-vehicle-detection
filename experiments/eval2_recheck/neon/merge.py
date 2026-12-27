"""In the windows Neon has seen, its boxes and the boxes of the editor become one set. What the two agree on stays; a box over two of Neon's vehicles goes;
what only one side has is accepted, dropped or put aside for the eyes, by the number of model families behind it."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from jam import area, boxes
EV = {"rtdetr-x": ("ev_rtdetr-x_pt_1_640.json", .15), "owlv2": ("ev_owlv2-base_1_5_960.json", .15), "yolo26x": ("ev_yolo26x_pt_1_5_1280.json", .10)}
def ios(a, b): return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) / max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))      # share of b inside a
def iou(a, b): return float(iou_matrix(np.array([a[:4]], float), np.array([b[:4]], float))[0, 0])
def asked():
    """Every window with an answer: [(window, Neon boxes in pixels)]."""
    out = []; r = HERE / "answers/jam_neon_medium.json"
    if r.exists(): out += list(zip(load_json(HERE / "jam_w.json"), [p["vehicles"] for p in json.loads(r.read_text())["answer"]["pictures"]]))
    for k, g in enumerate(load_json(HERE / "jam_groups.json")):
        p = HERE / f"answers/jam_{k:02d}.json"
        if p.exists():
            a = json.loads(p.read_text())["answer"]["pictures"]; a = {int("".join(c for c in q["file"] if c.isdigit()) or i + 1): q["vehicles"] for i, q in enumerate(a)}
            out += [(o, a[i + 1]) for i, o in enumerate(g) if i + 1 in a]
    return [(o, boxes(o, v)) for o, v in out]
def existing():
    """Boxes of the editor now, with their voices and with what Neon said about them on the sheets."""
    R = load_json(ROOT / "data/review/recheck/eval2.json"); st = review(); said = {}
    for f, a in (("list_eval2.json", "ev_??.json"), ("list_strong.json", "st_?.json")):
        L = {o["n"]: o for o in load_json(HERE / f)}
        for p in (HERE / "answers").glob(a):
            for q in json.loads(p.read_text())["answer"]["answers"]: said[(L[q["n"]]["frame"], tuple(round(v, 1) for v in L[q["n"]]["b"]))] = q["what"]
    out = {}
    for n in FR:
        now = {tuple(round(v, 1) for v in b["b"]) for b in st[n]["boxes"]}; known = {tuple(round(v, 1) for v in b["b"]): b for b in R["frames"][n]}
        out[n] = [{"b": list(k), "voices": known.get(k, {}).get("voices", []), "how": known.get(k, {}).get("how", "person"), "acc": known.get(k, {}).get("acc"), "said": said.get((n, k))} for k in sorted(now)]
    return out
def support(n, b, E, least=.5):
    return sorted(s for s, (f, c) in EV.items() if any(x[4] >= c and iou(x, b) >= least for x in E[s][f"eval2/{n}"] if abs(x[0] - b[0]) < 60 and abs(x[1] - b[1]) < 60))
def refused():
    """What the person has said no to on the cards, by frame."""
    return {n: f.get("no", []) for n, f in review().items()}
def merge(n, old, W, E, no=()):
    """Returns (final boxes, dropped, for the eyes) for one frame. What the person has accepted stays as it is, what they have refused does not come back."""
    cover = [o["core"] for o, _ in W]; inside = lambda b: any(c[0] <= (b[0] + b[2]) / 2 < c[2] and c[1] <= (b[1] + b[3]) / 2 < c[3] for c in cover); N = []
    for _, V in W:      # overlapping windows show a vehicle twice
        for b in V:
            if any(iou(b, r) >= .4 or ios(r, b) >= .7 for r in no) or any(iou(b, a["b"]) >= .4 or ios(a["b"], b) >= .7 for a in old if a["how"] == "person"): continue
            if not any(iou(b, x["b"]) >= .45 or max(ios(b, x["b"]), ios(x["b"], b)) >= .8 for x in N): N.append({"b": b, "sup": support(n, b, E)})
    stay = lambda o: o["how"] == "person" or not inside(o["b"]); out, drop, eyes = [o for o in old if stay(o)], [], []; e = [o for o in old if not stay(o)]; pairs = sorted(((iou(a["b"], b["b"]), i, j) for i, a in enumerate(e) for j, b in enumerate(N) if abs(a["b"][0] - b["b"][0]) < 150), reverse=True); me, mn = {}, {}
    for v, i, j in pairs:
        if v >= .5 and i not in me and j not in mn: me[i], mn[j] = j, i
    beat = {}      # Neon boxes that lose to a better supported box of the editor
    for i, a in enumerate(e):
        if i in me:
            b = N[me[i]]; good = len(a["voices"]) >= 3 and a["said"] in (None, "one"); out.append({**a, "b": a["b"] if good else b["b"], "voices": sorted(set(a["voices"]) | set(b["sup"]) | {"neon"}), "why": "both" if good else "both, geometry of Neon", "was": a["b"]}); continue
        k = len(a["voices"]); C = [j for j, b in enumerate(N) if iou(a["b"], b["b"]) >= .2 or ios(a["b"], b["b"]) >= .6 or ios(b["b"], a["b"]) >= .6]
        if sum(ios(a["b"], N[j]["b"]) >= .6 for j in C) >= 2: drop.append({**a, "why": "over several"}); continue
        if a["said"] in ("several", "misfit", "none"): drop.append({**a, "why": a["said"]}); continue
        if C:
            j = max(C, key=lambda j: max(iou(a["b"], N[j]["b"]), ios(N[j]["b"], a["b"]))); b = N[j]; twins = [q for q in e if ios(b["b"], q["b"]) >= .6 and q["said"] in (None, "one") and len(q["voices"]) >= 2]
            if len(twins) >= 2 and a in twins: eyes.append({**a, "why": "Neon sees one here", "rival": b["b"]}); continue
            sa, sb = len(support(n, a["b"], E, .6)), len(support(n, b["b"], E, .6))
            if j in mn: drop.append({**a, "why": "second box on a vehicle"})
            elif sa > sb and k >= 2: out.append({**a, "why": "better supported than Neon"}); beat[j] = 1
            else: drop.append({**a, "why": "Neon better"})
        elif k >= 3 or (k == 2 and a["said"] != "unsure"): out.append({**a, "why": "Neon silent"})
        else: eyes.append({**a, "why": "weak, Neon silent"})
    for j, b in enumerate(N):
        if j not in mn and j not in beat: out.append({"b": b["b"], "voices": sorted(set(b["sup"]) | {"neon"}), "how": "neon", "acc": None, "said": None, "why": "new" if b["sup"] else "Neon alone"})
    return out, drop, eyes
if __name__ == "__main__":
    import collections
    E = {s: load_json(HERE.parent / f) for s, (f, _) in EV.items()}; W = asked(); old, no = existing(), refused(); T = collections.Counter(); res = {}
    for n in FR:
        w = [x for x in W if x[0]["frame"] == n]; o, d, y = merge(n, old[n], w, E, no[n]); res[n] = {"out": o, "drop": d, "eyes": y}
        T.update(("out", x.get("why", "outside the windows")) for x in o); T.update(("drop", x["why"].split(" 0")[0]) for x in d); T.update(("eyes", x["why"].split(" 0")[0]) for x in y)
    json.dump(res, open(HERE / "merged.json", "w")); print("windows with an answer", len(W), "boxes before", sum(map(len, old.values())), "after", sum(len(r["out"]) for r in res.values())); [print("  ", k, v) for k, v in sorted(T.items())]
