"""What Neon is asked about on eval2: every unconfirmed box nearer than 400 m that at most one model family of the ensemble has seen, and, mixed in as a
hidden check, one picture of each object of the 34 cards the person has answered."""
import json, random, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
R = load_json(ROOT / "data/review/recheck/eval2.json"); ans = load_json(ROOT / "data/review/decide_eval2/decisions.json"); st = review(); out = []
for n, bs in R["frames"].items():
    now = {tuple(round(v, 1) for v in b["b"]) for b in st[n]["boxes"]}
    for b, z in zip(bs, distances([x["b"] for x in bs], view_of("eval2", n))):
        if z < 400 and len(b["voices"]) <= 1 and tuple(round(v, 1) for v in b["b"]) in now: out.append({"kind": "weak", "frame": n, "b": b["b"], "d": round(float(z), 1), "how": b["how"], "voices": b["voices"]})
area = lambda x: (x[1][2] - x[1][0]) * (x[1][3] - x[1][1]); weak = len(out)
for q in R["questions"]:
    f, b = sorted(q["boxes"], key=area)[len(q["boxes"]) // 2]
    if b[2] - b[0] < 1500: out.append({"kind": "card", "frame": f, "b": b, "card": q["n"], "person": ans[str(q["n"])], "note": q["note"]})
random.seed(11); random.shuffle(out)
for i, o in enumerate(out): o["n"] = i + 1
json.dump(out, open(HERE / "list_eval2.json", "w"), ensure_ascii=False)
if __name__ == "__main__": print("weak", weak, "cards", len(out) - weak, "answers", {v: list(ans.values()).count(v) for v in set(ans.values())}, "frames", len({o["frame"] for o in out}))
