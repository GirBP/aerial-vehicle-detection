import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from ask import AGY, ask
from common2 import *
from sheets import sheet
from avd.common import LABELS
def quota(): return [round(b["remaining_fraction"], 4) for g in json.loads(subprocess.run([str(AGY), "usage", "--json"], capture_output=True, text=True, timeout=40).stdout)["command"]["data"]["groups"] for b in g["buckets"]][:2]
pick = json.loads((HERE.parent / "blind_truth.json").read_text()); (HERE / "sheets").mkdir(exist_ok=True); calls = []
for k in range(3):
    ids = list(range(30 * k, 30 * k + 30)); files = []
    for j in range(3):
        f = HERE / f"sheets/big_a_{k}_{j}.jpg"; sheet([(i + 1, [(pick[i][0], pick[i][1])]) for i in ids[10 * j:10 * j + 10]], f, 5 * 340 + 4, 1, 330); files.append(f)
    for m, e in (("gemini-4-neon", "medium"), ("gemini-4-neon", "low"), ("gemini-helium", "high")): calls.append((f"big_a_{k}_{m.split('-')[-1]}_{e}", files, [i + 1 for i in ids], m, e))
# four windows of 640x400 with the most boxes of the person, enlarged three times: can the model place boxes itself?
gt = load_json(LABELS / "A.json"); W = []
for n, g in gt.items():
    B = np.array([x[:4] for x in g], float); d = distances(B.tolist(), view_of("A", n)); best = max(((int(sum(x0 <= (b[0] + b[2]) / 2 < x0 + 640 and y0 <= (b[1] + b[3]) / 2 < y0 + 400 and z < 400 for b, z in zip(B, d))), x0, y0) for x0 in range(0, 1281, 80) for y0 in range(0, 681, 40))); W.append((best, n))
W = sorted(W, reverse=True)[:4]; json.dump([(n, x0, y0, c) for (c, x0, y0), n in W], open(HERE / "windows_a.json", "w"))
BOX = {"type": "object", "properties": {"vehicles": {"type": "array", "items": {"type": "object", "properties": {"box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}}, "required": ["box_2d"]}}}, "required": ["vehicles"]}
FIND = """Open the image {files} in this folder with your file viewing tool. It is an enlarged part of a drone video frame; do not crop or process it, just look.
Detect every motor vehicle (car, van, truck, bus, trailer), including small, distant, dark, partly hidden ones and those cut by the picture edge. A truck with its trailer is one vehicle. Skip motorcycles, bicycles, signs and shadows.
For each vehicle give a tight box around its visible part as box_2d = [ymin, xmin, ymax, xmax], integers normalised to 0-1000 of the picture height and width. One box per vehicle."""
for i, ((c, x0, y0), n) in enumerate(W):
    f = HERE / f"sheets/win_a_{i}.jpg"; cv2.imwrite(str(f), cv2.resize(img("A/" + n)[y0:y0 + 400, x0:x0 + 640], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 95])
    calls.append((f"win_a_{i}_neon_medium", [f], None, "gemini-4-neon", "medium", FIND, BOX))
def one(c):
    try: return ask(*c)
    except Exception as e: return {"name": c[0], "error": str(e)[:300]}
if __name__ == "__main__":
    print("windows", [(n, c) for (c, _, _), n in W]); q = quota(); t = time.time()
    with ThreadPoolExecutor(13) as ex: R = list(ex.map(one, calls))
    print("seconds", round(time.time() - t), "quota", q, "->", quota()); [print("failed", r["name"], r["error"]) for r in R if "error" in r]
