"""What the readers have said: how many planted errors they found, and which real boxes they doubt."""
import collections, json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "neon")]
from common2 import *
from merge import iou, ios
OUT = Path("scratch/opus_look")
READ = set()
def reached(key, g, f, b):
    """Has any window with the middle of this box been read?"""
    x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return any(k in READ and v["core"][0] <= x < v["core"][2] and v["core"][1] <= y < v["core"][3] for k, v in key.items() if k.startswith(f"{g}/w") and v["frame"] == f)
def load():
    key = json.load(open(HERE / "key.json")); said, miss, seen, bad = collections.defaultdict(lambda: collections.defaultdict(list)), collections.defaultdict(list), collections.Counter(), []
    for g in range(1, 10):
        p = OUT / f"reader_{g}/answer.json"
        if not p.exists(): continue
        try: A = json.loads(p.read_text())
        except Exception as e: bad.append((g, str(e)[:60])); continue
        for f, a in A.items():
            k = key.get(f"{g}/{f}")
            if not k or "geo" not in k: bad.append((g, f)); continue
            READ.add(f"{g}/{f}"); seen[g] += 1; X, Y, s = k["geo"]
            for w in a.get("wrong", []): said[k["frame"]][str(w["n"])].append(w.get("why"))
            for m in a.get("missing", []):
                if len(m) == 4: miss[k["frame"]].append([round(m[0] / s + X, 1), round(m[1] / s + Y, 1), round(m[2] / s + X, 1), round(m[3] / s + Y, 1)])
    return key, said, miss, seen, bad
def merged(B):
    """One entry per place: neighbouring windows show a vehicle twice."""
    out = []
    for b in B:
        for o in out:
            if iou(o["b"], b) >= .25 or max(ios(o["b"], b), ios(b, o["b"])) >= .6: o["times"] += 1; break
        else: out.append({"b": b, "times": 1})
    return out
def analyse():
    key, said, miss, seen, bad = load(); T = collections.Counter(); real, gaps = [], []
    for g in range(1, 10):
        for f in [k.split("/")[1] for k in key if k.startswith(f"{g}/0")]:
            k = key[f"{g}/{f}"]; M = merged(miss[f]); used, pn = set(), {str(p["n"]) for p in k["planted"] if p["n"]}
            if not seen[g]: continue
            for p in k["planted"]:
                if not reached(key, g, f, p.get("box") or p["at"]): continue
                hit = bool(p["n"] and str(p["n"]) in said[f]); where = [p["at"]] if p["kind"] == "missing" else [p["true"]] if p["kind"] == "shifted" else []
                for i, m in enumerate(M):
                    if any(iou(w, m["b"]) >= .15 or ios(w, m["b"]) >= .5 or ios(m["b"], w) >= .5 for w in where): used.add(i); hit = True
                    if p["kind"] == "several" and ios(p["box"], m["b"]) >= .6: used.add(i)
                T[(p["kind"], hit)] += 1
            real += [{"frame": f, "n": n, "b": k["boxes"][n], "why": w} for n, w in said[f].items() if n not in pn and n in k["boxes"]]; gaps += [{"frame": f, **m} for i, m in enumerate(M) if i not in used]
    return key, T, real, gaps, seen, bad
if __name__ == "__main__":
    key, T, real, gaps, seen, bad = analyse(); pics = collections.Counter(k.split("/")[0] for k, v in key.items() if "geo" in v); print("pictures read", {g: f"{seen[g]}/{pics[str(g)]}" for g in range(1, 10)}, "bad entries", bad[:5])
    for kind in ("missing", "several", "shifted", "empty"): a, b = T[(kind, True)], T[(kind, False)]; print(f"  planted {kind}: found {a} of {a + b}")
    a = sum(v for (k, h), v in T.items() if h); print("planted in all: found", a, "of", sum(T.values())); print("real boxes doubted", len(real), collections.Counter(w for r in real for w in set(r["why"]))); print("places without a box", len(gaps)); json.dump({"real": real, "gaps": gaps, "planted": {f"{k}/{h}": v for (k, h), v in T.items()}}, open(HERE / "said.json", "w"))
