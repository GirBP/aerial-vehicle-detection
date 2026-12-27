"""My corrections of frames 17, 21 and 26 after the last reading. DROP: a box that goes, with what stands there instead; ADD: a vehicle that had no box.
edits.py show - contact sheet of everything new; edits.py write - look.json for src/recheck.py."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent / "opus"), str(HERE.parent), str(HERE.parent / "neon")]
from common2 import *
from merge import iou, ios
HERE = Path(__file__).parent; f_ = lambda k: f"{k:05d}.jpg"
DROP = {17: [([2956, 331, 2996, 345], [[2974, 331, 2997, 345]]), ([2892, 300, 2927, 328], [[2902, 299, 2925, 313], [2892, 310, 2915, 326]]), ([2839, 818, 2864, 848], [[2839, 818, 2879, 848]]), ([3014, 368, 3055, 408], [[3014, 372, 3047, 404], [3026, 367, 3055, 382]])],
        21: [([2981, 576, 3003, 602], []), ([2999, 581, 3025, 606], [[2988, 577, 3026, 608]]), ([3361, 470, 3379, 482], [])],
        26: [([2570, 865, 2606, 883], [[2571, 853, 2594, 876]]), ([2570, 882, 2604, 897], [[2570, 877, 2593, 897]]), ([2571, 895, 2602, 914], [[2571, 897, 2594, 914]]), ([2573, 912, 2605, 933], [[2574, 913, 2597, 934]]), ([2571, 934, 2605, 954], [[2573, 935, 2595, 954]]),
             ([1266, 465, 1296, 481], [[1262, 469, 1281, 483], [1278, 464, 1297, 481]]), ([3222, 762, 3263, 783], [[3231, 762, 3262, 779], [3221, 769, 3246, 785]]), ([3154, 832, 3188, 856], [[3165, 839, 3190, 856], [3153, 828, 3175, 845]]), ([914, 1128, 936, 1145], [[861, 1106, 938, 1146]])]}
ADD = {17: [[1149, 374, 1178, 395], [1761, 58, 1791, 76], [1792, 61, 1831, 79], [2292, 325, 2317, 342], [2566, 158, 2595, 175], [2861, 293, 2883, 308], [2883, 239, 2908, 254], [2911, 262, 2939, 275], [3014, 287, 3041, 299], [3085, 311, 3109, 325], [3674, 289, 3708, 304], [1446, 300, 1482, 314], [1449, 38, 1482, 53], [1650, 49, 1681, 64], [2280, 132, 2311, 149], [3655, 450, 3684, 477], [3049, 583, 3070, 593], [3454, 283, 3467, 297]],
       21: [[1143, 225, 1166, 236], [1160, 219, 1183, 232], [1241, 226, 1264, 238], [1463, 243, 1491, 257], [1709, 264, 1730, 277], [1726, 271, 1748, 286], [1783, 276, 1811, 290], [1811, 275, 1843, 292], [1848, 276, 1870, 292], [2710, 435, 2733, 448], [2846, 903, 2871, 925], [2911, 572, 2930, 582], [2942, 572, 2963, 586], [2959, 541, 2979, 554], [2962, 565, 2984, 582], [2982, 668, 3003, 683], [3170, 558, 3194, 573], [3763, 835, 3793, 844]],
       26: [[696, 471, 717, 482], [860, 485, 878, 498], [1165, 468, 1186, 480], [1178, 463, 1197, 476], [1214, 462, 1228, 472], [1227, 464, 1246, 477], [1550, 966, 1578, 979], [2551, 607, 2581, 625], [2689, 628, 2714, 646], [2697, 612, 2719, 628], [2739, 634, 2763, 651], [3160, 793, 3184, 807]]}
def build():
    look = load_json(ROOT / "data/review/recheck/eval2.json"); st = review(); new, gone, T = {}, {}, {}
    cards = {(f, tuple(b)) for q in look["questions"] for f, b in q["boxes"]}
    for k in (17, 21, 26):
        n = f_(k); now = {tuple(b["b"]): i for i, b in enumerate(st[n]["boxes"])}; L = [dict(b) for b in look["frames"][n]]; lost = [b["b"] for b in L if tuple(b["b"]) not in now]; extra = [b for b in now if b not in {tuple(x["b"]) for x in L}]
        assert not lost, lost
        assert all((n, b) in cards for b in extra), [b for b in extra if (n, b) not in cards]
        new[n], gone[n] = [], []
        for d, _ in DROP[k]:
            o = max(L, key=lambda x: iou(x["b"], d)); assert iou(o["b"], d) >= .85, (k, d, o["b"], iou(o["b"], d)); L.remove(o); gone[n].append(o["b"])
        for b in [b for _, r in DROP[k] for b in r] + ADD[k]:
            b = [round(float(v), 1) for v in b]; c = max([x["b"] for x in L] + [list(e) for e in extra], key=lambda x: iou(x, b)); s = max([x["b"] for x in L], key=lambda x: ios(x, b))
            if iou(c, b) >= .4: print("  overlaps", k, b, [round(v) for v in c], round(iou(c, b), 2))
            L.append({"b": b, "acc": None, "how": "hand", "voices": []}); new[n].append(b)
        for b in L: b["acc"] = now.get(tuple(b["b"]))
        look["frames"][n] = L; z = distances(new[n], view_of("eval2", n)); y = distances(gone[n], view_of("eval2", n)); T[n] = {"taken out": len(gone[n]), "of them <400 m": int((y < 400).sum()), "put in": len(new[n]), "of them <400 m ": int((z < 400).sum()), "only added": len(ADD[k]), "only added <400 m": int((distances(ADD[k], view_of("eval2", n)) < 400).sum())}
    look["confirmed"] = [n for n in FR if n not in new]; look["reopened"] = list(new); return look, new, gone, T
if __name__ == "__main__":
    look, new, gone, T = build(); print(json.dumps(T))
    if "write" in sys.argv: json.dump(look, open(HERE / "look.json", "w"), ensure_ascii=False); print("written")
    if "show" in sys.argv:
        import carried
        carried.st = {n: {"boxes": [{"b": b["b"]} for b in look["frames"][n]]} for n in new}; P = [carried.tile(n, b, f"{n[3:5]}.{i + 1} {distances([b], view_of('eval2', n))[0]:.0f}m") for n in new for i, b in enumerate(new[n])]; P += [np.zeros_like(P[0])] * (-len(P) % 10); cv2.imwrite(str(carried.OUT / "edits.jpg"), np.vstack([np.hstack(P[r:r + 10]) for r in range(0, len(P), 10)]), [cv2.IMWRITE_JPEG_QUALITY, 90]); print("tiles", len(P))
