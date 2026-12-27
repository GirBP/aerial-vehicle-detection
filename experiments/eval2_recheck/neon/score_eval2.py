import collections, json, sys
from pathlib import Path
HERE = Path(__file__).parent
L = {o["n"]: o for o in json.loads((HERE / "list_eval2.json").read_text())}; A, S = {}, []
for p in sorted((HERE / "answers").glob("ev_[0-9][0-9].json")):
    r = json.loads(p.read_text()); S.append((p.stem, r["seconds"], r["usage"]["total_tokens"], len(r["answer"]["answers"]))); A |= {a["n"]: a["what"] for a in r["answer"]["answers"]}
print("answered", len(A), "of", len(L), "missing", [n for n in L if n not in A][:10], "extra", [n for n in A if n not in L])
print("== the 34 cards: Neon against the person"); T = collections.Counter()
for n, o in sorted(L.items(), key=lambda x: x[1].get("card", 0)):
    if o["kind"] == "card" and n in A:
        T[(o["person"], A[n])] += 1
        if (A[n] == "one") != (o["person"] == "yes"): print(f"   card {o['card']}: person {o['person']}, Neon {A[n]} - {o['note']}")
print(T)
print("== weak boxes"); T = collections.Counter((o["how"], len(o["voices"]), A[n]) for n, o in L.items() if o["kind"] == "weak" and n in A)
for h in sorted({k[:2] for k in T}): print("  ", h, {w: T[(*h, w)] for w in ("one", "several", "misfit", "none", "unsure") if T[(*h, w)]})
json.dump({n: A[n] for n in A}, open(HERE / "neon_eval2.json", "w"))
