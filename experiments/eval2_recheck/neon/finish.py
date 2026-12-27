"""After the merge: boxes inside one another, and what is left for the eyes."""
import collections, json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from merge import iou, ios
def rank(b): return (b["how"] == "person", len(set(b["voices"]) - {"neon"}) + 2 * ("neon" in b["voices"]), b.get("said") == "one")
def clean(res):
    """One vehicle, one box. Returns {frame: boxes}, the number of repeats taken out, and nested pairs that need a look."""
    out, gone, nested = {}, 0, []
    for n, r in res.items():
        B = sorted(r["out"], key=rank, reverse=True); keep = []
        for b in B:
            near = [k for k in keep if abs(k["b"][0] - b["b"][0]) < 260 and abs(k["b"][1] - b["b"][1]) < 200]
            if any(iou(b["b"], k["b"]) >= .55 for k in near) and b["how"] != "person": gone += 1; continue
            for k in near:
                x, y = (b, k) if ios(k["b"], b["b"]) >= ios(b["b"], k["b"]) else (k, b)      # x lies in y
                if ios(y["b"], x["b"]) >= .8: nested.append({"frame": n, "small": x, "big": y})
            keep.append(b)
        out[n] = keep
    return out, gone, nested
if __name__ == "__main__":
    res = load_json(HERE / "merged.json"); out, gone, nested = clean(res); ask = collections.Counter()
    print("boxes", sum(map(len, out.values())), "repeats out", gone, "nested pairs", len(nested), "inside 400 m:", end=" "); near = 0
    for p in nested: near += min(distances([p["small"]["b"], p["big"]["b"]], view_of("eval2", p["frame"]))) < 400
    print(near); T = collections.Counter()
    for n in FR:
        d = distances([b["b"] for b in out[n]], view_of("eval2", n))
        for b, z in zip(out[n], d):
            band = "0-200" if z < 200 else "200-400" if z < 400 else ">400"; T[band] += 1; k = len(b["voices"]); bad = b.get("said") not in (None, "one")
            if z < 400 and b["how"] != "person" and "neon" not in b["voices"] and (bad or k <= 2): ask[(b.get("why", "outside"), f"{k} voices", b.get("said"))] += 1
        e = res[n]["eyes"]; 
        for b, z in zip(e, distances([b["b"] for b in e], view_of("eval2", n)) if e else []): ask[("eyes " + b["why"], "near" if z < 400 else "far", b.get("said"))] += 1
    print(dict(T)); [print("  ", k, v) for k, v in sorted(ask.items(), key=str)]
