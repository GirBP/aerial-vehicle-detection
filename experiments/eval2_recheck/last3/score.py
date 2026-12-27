"""My reading against the planted errors, then what is left: doubts about real boxes and places without a box."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent / "opus"), str(HERE.parent), str(HERE.parent / "neon")]
from common2 import *
from merge import iou, ios
HERE = Path(__file__).parent; key = json.load(open(HERE / "key.json")); A = json.load(open(HERE / "answers.json")); st = review(); found = 0
for n, a in A.items():
    k = key[n]; planted = {str(e["n"]): e for e in k["planted"] if e["n"]}
    for e in k["planted"]:
        hit = str(e["n"]) in a["wrong"] if e["n"] else any(iou(m, e["at"]) >= .15 or ios(m, e["at"]) >= .5 for m in a["missing"]); found += hit
        print(n[3:5], e["kind"], "found" if hit else "NOT FOUND", e["n"] or "", [round(v) for v in e.get("at") or e["box"]], "true", [round(v) for v in e["true"]] if "true" in e else "")
    print("   real boxes doubted:", {i: (w, [round(v) for v in k["boxes"][i]]) for i, w in a["wrong"].items() if i not in planted})
    B = [b["b"] for b in st[n]["boxes"]]; gaps = [m for m in a["missing"] if not any(e["kind"] == "missing" and (iou(m, e["at"]) >= .15 or ios(m, e["at"]) >= .5) for e in k["planted"])]
    for m in gaps: d = distances([m], view_of("eval2", n))[0]; o = max(B, key=lambda b: max(iou(b, m), ios(m, b))); print("   gap", m, f"{d:.0f} m", "| nearest real box", [round(v) for v in o], f"iou {iou(o, m):.2f} covered {ios(m, o):.2f}")
print("planted found", found, "of", sum(len(key[n]["planted"]) for n in A))
