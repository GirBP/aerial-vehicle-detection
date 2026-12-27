"""Candidates, tracks and what speaks for each of them -> tracks.pkl. Classes: strong (skim), weak (look closely), none (nobody saw it)."""
from fuse import *
from motion import fields, relative
import pickle, collections, time

def facts(t, C):
    m = [C[FR[k - 1]][i] for k, i in t]; n = [nfam(o["v"]) for o in m]; h = [fams(o["v"])["haiku"] for o in m]
    mv = [o["mv"] for o in m if o["mv"] is not None]
    good = [a >= 3 or (a == 2 and b > .9) for a, b in zip(n, h)]
    kind = "strong" if np.mean(good) >= .5 else "weak" if max(n) >= 1 or max(h) > .9 or any(o["acc"] is not None for o in m) else "none"
    return {"kind": kind, "len": len(t), "fam": round(float(np.mean(n)), 2), "haiku": round(float(np.mean(h)), 2), "mv": round(float(np.median(mv)), 2) if mv else None,
            "acc": sum(o["acc"] is not None for o in m), "d": round(float(np.median([o["d"] for o in m])))}

if __name__ == "__main__":
    t0 = time.time(); new = {k: json.loads((S / f).read_text()) for k, f in FILES.items() if (S / f).exists()}; print("voices:", {k: len(v) for k, v in new.items()})
    C = {n: candidates(n, new) for n in FR}; T = tracks(C); relative(C, fields())
    T = [t for t in T]; A = [facts(t, C) for t in T]
    pickle.dump((C, T, A), open(S / "tracks.pkl", "wb"))
    k = collections.Counter(a["kind"] for a in A); print("candidates", sum(map(len, C.values())), "tracks", len(T), dict(k), round(time.time() - t0), "s")
    for kind in ("strong", "weak", "none"):
        s = [a for a in A if a["kind"] == kind]; print(f"{kind:7} tracks {len(s):5}, boxes {sum(a['len'] for a in s):6}, accepted now {sum(a['acc'] for a in s):5}, of one frame {sum(a['len'] == 1 for a in s):5}, moving {sum((a['mv'] or 0) > .6 for a in s):4}")
