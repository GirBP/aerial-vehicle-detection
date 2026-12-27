import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from run_eval2 import FIND, MANY, one
from trial import quota
M = 40; W = json.loads((HERE / "windows_eval2.json").read_text()); calls, group, n = [], [], 0
for i, o in enumerate(W):
    x0, y0, x1, y1 = [int(v) for v in o["core"]]; x0, y0, x1, y1 = max(0, x0 - M), max(0, y0 - M), min(3840, x1 + M), min(2160, y1 + M); k = min(3.5, 1920 / (x1 - x0)); o |= {"i": i, "area": [x0, y0, x1, y1]}
    f = HERE / f"sheets/we_{i:03d}.jpg"; cv2.imwrite(str(f), cv2.resize(img(o["frame"])[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 93])
    if group and (n + o["known"] > 95 or len(group) == 6): calls.append(group); group, n = [], 0
    group.append(o); n += o["known"]
calls.append(group); json.dump([[o["i"] for o in g] for g in calls], open(HERE / "groups_eval2.json", "w")); json.dump(W, open(HERE / "windows_eval2.json", "w"))
if __name__ == "__main__":
    print("windows", len(W), "calls", len(calls), [sum(o["known"] for o in g) for g in calls]); only = [int(x) for x in sys.argv[1:]] or range(len(calls))
    q = quota(); t = time.time()
    with ThreadPoolExecutor(10) as ex: R = list(ex.map(lambda k: one((f"we_{k:02d}", [HERE / f"sheets/we_{o['i']:03d}.jpg" for o in calls[k]], None, "gemini-4-neon", "medium", FIND, MANY)), only))
    print("seconds", round(time.time() - t), "quota", q, "->", quota()); [print(r["name"], r.get("error") or (r["seconds"], r["usage"]["total_tokens"], [len(p["vehicles"]) for p in r["answer"]["pictures"]])) for r in R]
