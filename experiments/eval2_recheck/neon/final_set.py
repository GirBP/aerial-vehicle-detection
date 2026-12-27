"""The final boxes of eval2: the merge with Neon, my decisions from the sheets, boxes measured by ruler. Also the new questions for the person."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from finish import clean
from merge import iou, ios, refused
from my_verdicts import V
f_ = lambda n: f"{n:05d}.jpg"
# vehicles measured by hand: frame -> boxes that replace whatever lies in them
HAND = {(72): (3, [[3806, 296, 3840, 317]]), 87: None, 76: None, 83: (4, [[2067, 120, 2086, 135]], "add"), 85: None, 98: (5, [[2605, 316, 2630, 334]]), 146: None, 156: "n", 187: (12, [[2888, 103, 2908, 120]], "add"), 189: "n", 203: (13, [[2949, 127, 2973, 147]]), 206: (13, [[3096, 257, 3119, 276]]),
        211: (13, [[3748, 127, 3778, 142]]), 225: None, 240: None, 253: "n", 269: (18, [[23, 293, 53, 307]]), 282: "Q7", 302: "n", 303: (20, [[3591, 609, 3609, 628]]), 306: "n", 319: None, 322: (22, [[2092, 722, 2114, 737], [2096, 735, 2114, 747]]), 336: "n", 346: (23, [[2640, 473, 2661, 494]]), 351: "n",
        357: (24, [[2089, 446, 2111, 458], [2106, 442, 2124, 456]]), 358: "n", 366: (25, [[2957, 660, 2979, 679]]), 369: None, 373: (26, [[3126, 724, 3138, 737], [3131, 729, 3146, 743]]), 378: (26, [[3306, 1020, 3329, 1034], [3307, 1033, 3331, 1047]]), 381: "n", 388: "n", 399: "n", 404: "n", 88: "n", 89: "n", 92: "n", 107: "n", 120: "n"}
lorry = load_json(HERE / "lorry.json"); BIG = {}
def big(n, *b): BIG.setdefault(n, []).append([[float(v) for v in x] for x in b])
for k in range(1, 29): b = lorry[f"A{k:02d}"]; b = [b[0], 324, b[2], b[3]] if k == 14 else [b[0], b[1], b[2], 796] if k == 22 else b; big(k, b)
for k, b in {17: [2428, 597, 2459, 642], 18: [2405, 651, 2434, 695], 19: [2383, 703, 2413, 747], 20: [2378, 756, 2408, 799], 21: [2395, 810, 2428, 855], 22: [2430, 861, 2463, 906], 23: [2468, 908, 2500, 958], 24: [2505, 958, 2536, 1009], 25: [2542, 1012, 2576, 1062], 26: [2581, 1067, 2615, 1118], 27: [2625, 1125, 2654, 1176], 28: [2672, 1185, 2703, 1235]}.items(): big(k, b)
for k, b in {23: [2939, 989, 2996, 1044], 24: [2977, 1040, 3024, 1096], 25: [3006, 1094, 3062, 1149], 26: [3045, 1146, 3099, 1205], 27: [3078, 1199, 3142, 1261], 28: [3137, 1262, 3190, 1317]}.items(): big(k, b)      # white tank lorry
for k, b in {4: [2880, 1725, 3019, 1808], 5: [2791, 1733, 2940, 1809], 10: [2437, 1733, 2583, 1806], 14: [2212, 1742, 2372, 1812], 16: [2127, 1838, 2280, 1896], 19: [1985, 1998, 2136, 2058], 20: [1940, 2043, 2092, 2105]}.items(): big(k, b)      # the shuttle van that drives behind the awning
P = {2: (3730, 1985, 3840, 3840), 3: (3716, 1981, 3840, 3840), 4: (3696, 1985, 3840, 3840), 5: (3671, 1987, 3840, 3840), 6: (3641, 1989, 3840, 3840), 7: (3607, 1989, 3840, 3840), 8: (3573, 1990, 3820, 3840), 9: (3535, 1986, 3782, 3817), 10: (3497, 1983, 3744, 3779), 11: (3452, 1980, 3699, 3734), 12: (3405, 1975, 3653, 3688), 13: (3355, 1972, 3601, 3636), 14: (3304, 1979, 3550, 3585), 15: (3255, 2031, 3501, 3535), 16: (3210, 2086, 3452, 3483)}
for k, (x, y, r1, r2) in P.items(): big(k, [x, y, r1, min(2160, y + 87)], [x + 30, y + 33, r2, min(2160, y + 119)])      # two parked vans
big(17, [3196, 2144, 3403, 2160]); big(24, [2172, 1531, 2214, 1560], [2193, 1535, 2253, 1573]); big(13, [2221, 1075, 2273, 1105]); big(14, [2216, 1085, 2274, 1129])      # the red pickup is one vehicle: a bright tailgate and a darker roof
TWO = [34, 36, 38, 39, 40, 41, 43, 45, 47, 51, 55, 57, 59, 61, 62, 66, 69, 70, 71, 72, 73, 74, 75]; ONE_OF = {68: "p"}      # numbers of doubles.json
QUESTIONS = {"Q1": ("Темний предмет біля краю білого навісу: авто чи темний отвір навісу", None), "Q3": ("Білий предмет із гострим носом біля жовтого будинку: пікап чи човен на причепі", None), "Q4": ("Яскраво-зелений предмет між деревами", None),
             "Q5": ("Довга смуга біля жовтого будинку: світлий верх, темний бік. Схоже на бетонний заїзд", "no"), "Q6": ("Така сама смуга біля сусіднього будинку. Схоже на бетонний заїзд", "no"), "Q7": ("Сіра будка біля дороги", "no")}
def split(b, code, s=.56):
    x1, y1, x2, y2 = b; w, h = x2 - x1, y2 - y1
    return {"h": [[x1, y1, x2, y1 + s * h], [x1, y2 - s * h, x2, y2]], "v": [[x1, y1, x1 + s * w, y2], [x2 - s * w, y1, x2, y2]], "L": [[x1, y1, x1 + .6 * w, y2]], "R": [[x2 - .6 * w, y1, x2, y2]]}[code]
def mirror(b, c): return [b[0] + b[2] - c[2], b[1] + b[3] - c[3], b[0] + b[2] - c[0], b[1] + b[3] - c[1]]
def build():
    out, _, _ = clean(load_json(HERE / "merged.json")); eyes = json.load(open(HERE / "eyes.json")); dbl = json.load(open(HERE / "doubles.json")); no = refused(); ask = {q: [] for q in QUESTIONS}
    new = lambda b, how="hand": {"b": [round(float(v), 1) for v in b], "voices": [], "how": how, "acc": None, "said": None, "why": "eyes"}
    def drop(n, b): out[n] = [o for o in out[n] if o["how"] == "person" or max(abs(p - q) for p, q in zip(o["b"], b)) > .06]
    def add(n, b, how="hand"):
        if not any(iou(b, o["b"]) >= .45 for o in out[n]) and not any(iou(b, r) >= .4 for r in no[n]): out[n].append(new(b, how))
    for i, e in enumerate(eyes):
        n, c, S_ = e["frame"], V[i], [b for b, _ in e["show"]]; hand = HAND.get(i) if c == "z" else None
        if c == "z": c = "y" if hand is None else hand if isinstance(hand, str) else "hand"
        if e["kind"] == "nested":
            small, bigb = S_[0], S_[1]
            if c in ("s", "M"): drop(n, bigb)
            if c == "b": drop(n, small)
            if c == "M": add(n, mirror(bigb, small), "split")
            continue
        y, alt = S_[0], S_[1:]; pair = e["kind"] == "one or two"
        if c.startswith("Q") and c != "Q2": ask[c].append((n, y)); drop(n, y); continue
        if pair: [drop(n, b) for b in alt]
        keep = []
        if c == "hand":
            if len(hand) == 3: keep = [y, *hand[1]] if i == 83 else hand[1]
            else: keep = hand[1]
        elif c in ("h", "v", "L", "R"): keep = split(y, c)
        elif c == "w": keep = [alt[0], mirror(y, alt[0])]
        elif c not in ("n", "U", "Q2"):
            if "y" in c: keep.append(y)
            if "L" in c: keep += split(y, "L")
            if "c" in c and alt: keep.append(alt[0])
            if "m" in c and len(alt) > 1: keep.append(alt[1])
            if not keep: keep.append(y)
        if keep == [y]:
            if not any(max(abs(p - q) for p, q in zip(o["b"], y)) <= .06 for o in out[n]) and not any(iou(y, o["b"]) >= .55 for o in out[n]): out[n].append({**new(y, "seen"), "voices": e.get("voices") or ["neon"]})
        else: drop(n, y); [add(n, b, "split" if c in ("h", "v", "w", "L", "R") else "hand") for b in keep]
    for i in TWO: e = dbl[i]; drop(e["frame"], e["b"]); add(e["frame"], e["p"], "split"); add(e["frame"], e["q"], "split")
    for i in ONE_OF: e = dbl[i]; drop(e["frame"], e["b"]); add(e["frame"], min(e["p"], e["q"]), "split")
    for k, groups in BIG.items():
        n = f_(k)
        for g in groups: out[n] = [o for o in out[n] if o["how"] == "person" or not any(ios(b, o["b"]) >= .62 or iou(b, o["b"]) >= .4 for b in g)]
        for g in groups: out[n] += [new(b) for b in g]
    return out, ask
if __name__ == "__main__":
    import collections
    out, ask = build(); T = collections.Counter(); print({q: len(a) for q, a in ask.items()})
    for n in FR:
        for b, z in zip(out[n], distances([b["b"] for b in out[n]], view_of("eval2", n))): T["0-200" if z < 200 else "200-400" if z < 400 else ">400"] += 1; T[b["how"]] += 1
    pairs = [(n, a["b"], b["b"], round(iou(a["b"], b["b"]), 2)) for n in FR for i, a in enumerate(out[n]) for b in out[n][i + 1:] if abs(a["b"][0] - b["b"][0]) < 200 and iou(a["b"], b["b"]) >= .5]
    print(sum(map(len, out.values())), dict(T)); print("pairs above IoU 0.5:", len(pairs), pairs[:6]); json.dump({"out": out, "ask": ask}, open(HERE / "final_set.json", "w"))
