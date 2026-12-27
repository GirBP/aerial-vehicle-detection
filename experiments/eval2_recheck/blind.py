"""90 candidates of clip A with at least one voice, in a random order; the truth goes to a file that is opened only after I have answered."""
import random
import cal_rule as R
from common2 import *
from sheets import sheet
from avd.common import LABELS
gt = load_json(LABELS / "A.json"); new = R.new; out = []
import fuse
for n in gt:
    r = [(s, b[:4], b[4]) for s, D in new.items() for b in D[f"A/{n}"]]
    for q in load_json(ROOT / f"results/workflow/clusters/A_{n[:5]}.json")["clusters"]:
        for s, c in q["conf"].items(): r.append(("yolo1" if s == "yolo26x" else "owl1", q["b"], c))
    C = []
    for s, b, c in sorted(r, key=lambda x: (fuse.PRIOR.index(x[0]), -x[2])):
        j = -1
        if C:
            m = iou_matrix(np.array([b], float), np.array([o["b"] for o in C], float))[0]
            for k in np.argsort(-m)[:4]:
                if fuse.same(b, C[k]["b"], m[k]): j = int(k); break
        if j < 0: C.append({"b": b, "v": {}}); j = len(C) - 1
        C[j]["v"][s] = max(C[j]["v"].get(s, 0), c)
    G = np.array([g[:4] for g in gt[n]], float); d = distances([o["b"] for o in C], view_of("A", n))
    for o, x in zip(C, d):
        if x < 420 and R.D(R.fams(o["v"])) >= 1: out.append((f"A/{n}", o["b"], float(iou_matrix(np.array([o["b"]], float), G).max())))
random.seed(7); pick = random.sample(out, 90); print("from", len(out))
sheet([(i + 1, [(n, b)]) for i, (n, b, _) in enumerate(pick)], S / "blind.jpg", 1548, 1, 148); json.dump(pick, open(S / "blind_truth.json", "w"))
