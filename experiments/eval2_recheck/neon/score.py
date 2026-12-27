"""How each configuration did on clip A, against the boxes the person has confirmed."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from avd.common import LABELS
pick = json.loads((HERE.parent / "blind_truth.json").read_text()); good = {i + 1: p[2] >= .5 for i, p in enumerate(pick)}
def load(p): return json.loads((HERE / "answers" / f"{p}.json").read_text()) if (HERE / "answers" / f"{p}.json").exists() else None
T = {"neon high, small cells": [f"cal_a_{k}_neon_high" for k in range(3)]} | {f"{m} {e}, big cells": [f"big_a_{k}_{m}_{e}" for k in range(3)] for m, e in (("neon", "medium"), ("neon", "low"), ("helium", "high"), ("neon", "high"))}
ALL = {}
for t, names in T.items():
    R = [load(n) for n in names]
    if None in R: print(t, "- not complete"); continue
    A = {a["n"]: a["what"] for r in R for a in r["answer"]["answers"]}; ALL[t] = A; miss = [i for i in good if i not in A]
    ok = [i for i in A if (A[i] == "one") == good[i]]; yes = [i for i in A if A[i] == "one"]; no = [i for i in A if A[i] in ("none", "misfit", "several")]
    print(f"{t}: agree {len(ok)}/90 (missing {miss}); 'one' is right {sum(good[i] for i in yes)}/{len(yes)}; 'not one' is right {sum(not good[i] for i in no)}/{len(no)}; unsure {[i for i in A if A[i] == 'unsure']}; seconds {[r['seconds'] for r in R]}; tokens {[r['usage']['total_tokens'] for r in R]}; tools {sorted({x for r in R for x in r.get('tools', r.get('steps'))})}")
    print("    wrong 'one':", [i for i in yes if not good[i]], " wrong refusals:", [(i, A[i]) for i in no if good[i]])
gt = load_json(LABELS / "A.json"); S_ = np.zeros(4, int); I = []
for i, (n, x0, y0, c) in enumerate(json.loads((HERE / "windows_a.json").read_text()) if (HERE / "windows_a.json").exists() else []):
    r = load(f"win_a_{i}_neon_medium")
    if not r: continue
    P = np.array([[b[1] * .64 + x0, b[0] * .4 + y0, b[3] * .64 + x0, b[2] * .4 + y0] for b in (v["box_2d"] for v in r["answer"]["vehicles"])], float).reshape(-1, 4)
    G = np.array([g[:4] for g in gt[n]], float); G = G[((G[:, 0] + G[:, 2]) / 2 >= x0) & ((G[:, 0] + G[:, 2]) / 2 < x0 + 640) & ((G[:, 1] + G[:, 3]) / 2 >= y0) & ((G[:, 1] + G[:, 3]) / 2 < y0 + 400)]
    M = iou_matrix(P, G); hit = []; used = set()
    for a in np.argsort(-M.max(1)) if len(P) else []:
        j = int(np.argmax(M[a])); 
        if M[a, j] >= .5 and j not in used: used.add(j); hit.append(M[a, j])
    I += hit; S_ += [len(G), len(P), len(hit), int((M.max(0) >= .2).sum()) if len(P) else 0]; print(f"window {i} {n}: person {len(G)}, model {len(P)}, matched {len(hit)} at IoU 0.5; {r['seconds']} s, {r['usage']['total_tokens']} tokens")
if S_[0]: print("placing boxes: recall %.2f, precision %.2f, median IoU of the matched %.2f; person's boxes touched at IoU 0.2: %d of %d" % (S_[2] / S_[0], S_[2] / max(1, S_[1]), np.median(I), S_[3], S_[0]))
